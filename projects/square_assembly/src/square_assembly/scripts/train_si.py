r"""SI-EFM Stage-2(Algorithm 1) — DDPO-SF로 square task 디퓨전 정책을 자기개선한다.

이 스크립트는 phase 4(GraspCarry2D, JAX)의 `train_carry_si.py`를 이 서브프로젝트의
스택(PyTorch, robomimic square)으로 이식한 것이다. 설계 원리는 원본과 동일하다:

  1. Stage-1 체크포인트를 하나 복사해 얼린다(`DstgReward` — 보상/성공 판정 전용).
  2. 현재 정책으로 on-policy 롤아웃을 모은다.
  3. r = d(o_before,g) - d(o_after,g)  (식 2)
  4. R_i = sum_{j>=i} gamma^(j-i) r_j
  5. REINFORCE: loss = -reinforce_scale * mean(R * log p(a|o,g))
  6. 그 배치는 한 번 쓰고 버린다(off-policy·부트스트래핑을 피하는 설계).

GraspCarry2D와의 핵심 차이는 "결정"의 단위다 — square task 정책은 receding-horizon
청크 실행(pred_horizon=16, action_horizon=8)이라, 이 스크립트의 "결정" 하나는 물리
스텝 하나가 아니라 "청크 예측 1회"(=역확산 100단계 체인 하나)다. 청크가 실행하는
최대 action_horizon 스텝 동안 벌어진 일의 보상을 그 결정이 통째로 받는다
(`phases/5-mani-sim-ddpo/step3.md` 참고).

`log p(a|o,g)`는 연속 디퓨전이라 닫힌 형태가 없다 — `policies/diffusion/ddpo.py`(step 0)가
역확산 단계 각각을 가우시안 전이로 보고 단계별 로그확률의 합으로 대체한다(DDPO,
Black et al. 2023). 데이터 재사용이 없는 DDPO-SF(score function, 바닐라 REINFORCE)를
쓰는 이유도 원본과 동일 — 논문의 on-policy 설계와 정확히 맞기 때문이다.

샘플러는 수집기와 같은 DDIM `ddim_steps`(기본 10, eta=1)다 — 롤아웃과 로그확률이 같은 전이를
쓰도록 `_bind_sampler`로 묶는다. `algo=dppo`는 여기에 DPPO(Ren et al. 2024)의 크리틱·PPO 클립·
노이즈 하한·디노이징 할인을 얹는다(`policies/diffusion/dppo.py`).

보상/성공 판정은 `policies/diffusion/dstg_reward.py`(step 2)가 감싼 얼려진
관측-only STG 예측기(step 1)에서 나온다. 환경의 `is_success()`/`done`은 진단
로그(env_succ_rate)와 `--termination env` 모드의 종료 판정에만 쓰이고, 보상
계산에는 절대 들어가지 않는다(`compute_decision_reward`의 시그니처 자체가 그 경계다).

실행:
    /opt/venvs/torch/bin/python -m square_assembly.scripts.train_si \
        policy_ckpt=/home/moai/hymm_ws/square_ckpt/policy_epoch1060.pt \
        dstg_ckpt=outputs/dstg/square_demo50_succ/predictor.pt \
        iterations=1 episodes_per_iter=2 \
        out=outputs/si_smoke/predictor.pt
"""

import copy
import json
import logging
import os
import shutil
import time
from collections import deque
from functools import partial
from types import SimpleNamespace

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Subset

from square_assembly.datasets.normalization import MinMaxNormalizer, load_stats
from square_assembly.datasets.robomimic_dataset import RobomimicSequenceDataset
from square_assembly.factory import registry
from square_assembly.policies.diffusion import ddpo as ddpo_module
from square_assembly.policies.diffusion.dstg_reward import DstgReward, calibrate_threshold
from square_assembly.policies.diffusion.vip_stg_reward import load_stg_reward
from square_assembly.runners.diffusion_trainer import DiffusionTrainer
from square_assembly.runners.intervention_rollout import relative_to_world_chunk
from square_assembly.runners.rollout import _build_obs_batch, maybe_speed_up_inference
from square_assembly.policies.diffusion import dppo as dppo_module
from square_assembly.utils.checkpoints import load_epoch_checkpoint, load_run_config, save_run_config
from square_assembly.utils.task_utils import is_image_task, make_eval_env, task_obs_keys

logger = logging.getLogger(__name__)

DRIFT_SEED = 12345          # 드리프트 진단용 고정 노이즈 x 시드
DRIFT_N_OBS = 16            # 드리프트 진단용 고정 관측 배치 크기(held-out demo 프레임)


# ---------------------------------------------------------------- 순수 함수부
# (테스트가 env/정책 없이 직접 부르는 부분)

def compute_decision_reward(d_before: float, d_after: float) -> float:
    """식(2)의 청크 버전: r = d(o_before,g) - d(o_after,g).

    인자로 받는 것은 d 값 둘뿐이다 — 환경의 그 어떤 ground-truth 신호도 여기 들어오지
    않는다. 논문의 핵심 주장("외부 감독 없는 자기개선")이 이 경계에 걸려 있으므로,
    이 함수의 시그니처 자체가 그 경계다.
    """
    return float(d_before) - float(d_after)


def add_terminal_reward(rewards: np.ndarray, env_success: bool, bonus: float, penalty: float = 0.0,
                        zero_failure_dense: bool = False, dense: bool = True) -> np.ndarray:
    """에피소드 마지막 결정 보상에 희소 보상을 더한다 — 성공이면 +bonus, 실패면 −penalty(2026-10-06 사용자 결정).

    zero_failure_dense: 실패 에피소드의 밀집(STG) 보상을 0으로 버리고 종료 벌점만 남긴다(2026-10-07 사용자 결정) —
    처음 보는 실패 장면에서 예측기가 흔들려 결정별 보상이 ±90씩 오르내리고(성공은 결정당 ~7), 정규화된 어드밴티지를
    그 잡음이 지배한다(2026-10-07_si-dppo-r0v11.md).
    dense=False: 성공·실패 모두 밀집 보상을 버리고 종료 보상만 — DPPO 원본처럼 희소 성공 보상만으로 학습되는지 보는 점검용
    (2026-10-07 사용자 결정, 그 전엔 한 번도 안 돌려 봤다).

    compute_decision_reward의 "정답 신호 없음" 경계를 에피소드 단위에서 의도적으로 넘는다 —
    d만으로는 빈손으로 기둥 위에 머무는 실패가 성공과 같은 보상을 받았다(2026-10-06_si-dppo-r0v10.md).
    둘 다 0(기본)이면 원래 동작 그대로.
    """
    rewards = np.array(rewards, dtype=np.float32)
    if not dense or (zero_failure_dense and not env_success):
        rewards[:] = 0.0
    if len(rewards):
        rewards[-1] += bonus if env_success else -penalty
    return rewards


def is_hack_failure(rewards, env_success: bool, failure_penalty: float, threshold) -> bool:
    """실패했는데 STG 보상 합(종료 벌점 제외)이 threshold보다 큰 에피소드 — 정책·크리틱 업데이트에서 뺀다(사용자 결정 2026-10-07).

    10/6 기록의 "해킹형 실패"(실패 중 STG 보상 합 > 100)와 같은 정의다. rewards엔 add_terminal_reward가 넣은 −penalty가
    들어 있어 되돌린다. threshold가 None이면 아무것도 빼지 않는다(원래 동작).
    """
    if threshold is None or env_success:
        return False
    return float(np.sum(rewards)) + failure_penalty > threshold


def compute_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """R_i = sum_{j>=i} gamma^(j-i) * r_j, 역순 누적으로 계산.

    From: phases/4-diffusion-si/step3.md의 train_carry_si.py::compute_returns —
    같은 공식을 그대로 재사용(새로 유도하지 않음). rewards: (T,) -> (T,).
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    t_len = rewards.shape[0]
    returns = np.zeros(t_len, dtype=np.float64)
    acc = 0.0
    for t in range(t_len - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        returns[t] = acc
    return returns.astype(np.float32)


def _tile_pair_indices(n_decisions: int, n_pairs_per_decision: int):
    """decision-major(j) x pair-index(p) 전체 나열: xs[j, p] --(timesteps_all[p])--> xs[j, p+1].

    `ddpo.chain_logp`의 규칙과 정확히 같다(step 0): xs[i]에서 timesteps_all[i]를 적용하면
    xs[i+1]이 나온다. timesteps_all은 `scheduler.timesteps[:-1]`(t=0 제외, 결정론적이라
    로그확률이 없다) — 길이가 n_steps-1이라 한 결정당 n_steps-1개의 쌍이 나온다.
    """
    j_idx = np.repeat(np.arange(n_decisions), n_pairs_per_decision)
    p_idx = np.tile(np.arange(n_pairs_per_decision), n_decisions)
    return j_idx, p_idx


def _episode_split(dataset, val_fraction, seed):
    """무작위 에피소드(데모) 단위 분할.

    From: square_assembly/src/square_assembly/policies/diffusion/dstg_reward.py의 _episode_split —
    같은 알고리즘을 그대로 다시 쓴다(그 파일 자체가 scripts/train_dstg.py에서 같은
    이유로 복제한 것 — hydra 진입점을 끌고 오지 않기 위해, ADR-005). dstg_reward.py는
    수정하지 않는다.
    """
    demo_ids = [dataset._seq_dataset._index_to_demo_id[i] for i in range(len(dataset))]
    unique_demos = sorted(set(demo_ids))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(unique_demos))
    n_val = max(1, int(round(len(unique_demos) * val_fraction)))
    val_demos = {unique_demos[i] for i in perm[:n_val]}
    train_idx = [i for i, d in enumerate(demo_ids) if d not in val_demos]
    val_idx = [i for i, d in enumerate(demo_ids) if d in val_demos]
    return train_idx, val_idx, len(unique_demos) - len(val_demos), len(val_demos)


# --------------------------------------------------------------------- 롤아웃

def skip_episode(stg_rewards, env_success, hacky, hack_filter_threshold, drop_hacky):
    """업데이트에서 뺄 에피소드 — 해킹형 실패(is_hack_failure) 또는 drop_hacky일 때 야매 성공.

    밀집 보상만 쓰면(보너스 0) 야매도 예측기가 끝을 성공으로 읽어 진짜 성공만큼 리턴을 받는다. 그래서 학습에서 뺀다
    (2026-11-22 사용자 결정 ③ — 억제도 강화도 하지 않음)."""
    return bool(is_hack_failure(stg_rewards, env_success, 0.0, hack_filter_threshold) or (drop_hacky and hacky))


def judge_success(env_success, grasp_parts, hacky_as_failure):
    """(성공, 야매). 야매 = 환경 성공인데 성공 전 마지막 파지가 손잡이가 아님(branch_rollout.is_hacky와 같은 규칙).

    사람 시연·개입·정책 단독 성공은 모두 손잡이를 쥐고 끝났고, 몸통 파지는 정책이 꼬인 상태를 혼자 수습할 때만
    나왔다(2026-11-22 확인). hacky_as_failure면 실패로 친다(성공 보상 없음, 성공률에서도 빠짐) — 사용자 결정."""
    from square_assembly.scripts.branch_rollout import is_hacky

    hacky = is_hacky(env_success, grasp_parts)
    return bool(env_success and not (hacky and hacky_as_failure)), hacky


def _compact_obs(obs_batch, rgb_keys):
    """결정 하나의 정책 입력(배치 1) -> CPU 저장본. 이미지는 uint8 — env 이미지는 k/255라 손실이 없다(인코더 미세조정 때 다시 펼친다)."""
    return {k: ((v.clamp(0, 1) * 255).round().to(torch.uint8) if k in rgb_keys else v).cpu() for k, v in obs_batch.items()}


def _stack_obs(stored, rgb_keys, device):
    """_compact_obs 저장본 여러 개 -> 정책 입력 배치(이미지는 다시 0~1 float)."""
    return {k: torch.cat([s[k] for s in stored]).to(device).float().div(255 if k in rgb_keys else 1) for k in stored[0]}


def collect_episode_si(env, policy, ddpo_fns, dstg_reward, normalizer, obs_keys, rgb_keys,
                        obs_horizon, action_horizon, pred_horizon, action_dim, max_steps,
                        device, gamma, generator, termination, success_bonus=0.0, failure_penalty=0.0,
                        zero_failure_dense=False, dense=True, hacky_as_failure=False, state_log=None, obs_log=None):
    """한 에피소드를 실제로 굴리고, 결정(청크)별 (global_cond, xs, R) 리스트를 반환한다.

    "결정" = predict_action_chunk 1회에 대응하는 `ddpo_fns.sample_with_trace` 1회 호출
    (체인 하나). 매 결정 직전 obs로 d_before를 재고, 그 청크가 실행한 만큼(최대
    action_horizon 스텝, ground-truth 성공/max_steps로 조기 종료 가능 — rollout.py의
    청크 실행 참조 구현과 동일 조건)의 마지막 obs로 d_after를 재서
    `compute_decision_reward`로 보상을 만든다.

    env.is_success()["task"](ground truth)는 두 곳에서만 쓰인다: (a) 청크 실행 도중의
    조기 종료(물리 스텝을 아낄 뿐 보상 계산에는 안 들어간다 — reward는 항상 실제
    최종 obs의 d_after로 계산됨), (b) termination=="env"일 때의 에피소드 종료 판정.
    termination=="learned"일 때는 `dstg_reward.success(obs_after)`가 종료를 판정하고,
    ground truth는 진단용 `env_success` 반환값으로만 쓰인다(학습 신호 아님).
    """
    obs_raw = env.reset()
    obs_history = deque([obs_raw] * obs_horizon, maxlen=obs_horizon)
    if hasattr(dstg_reward, "observe"):   # 긴 이력을 직접 들고 있는 보상(RvStgReward)에 매 프레임을 알린다
        dstg_reward.reset()
        if hasattr(dstg_reward, "bind_env"):   # sim 상태를 읽는 보상(StateStgReward) — 첫 observe 전에 묶어 리셋 직후 상태를 읽게 한다
            dstg_reward.bind_env(env)
        dstg_reward.observe(obs_raw)

    global_conds, xs_list, rewards = [], [], []
    n_env_steps = 0
    env_success = False  # 진단 전용(ground truth) — 학습 신호로 쓰지 않는다.
    from square_assembly.scripts.branch_rollout import grasp_part, nut_state
    track_grasp = hasattr(env.env, "nuts")   # NutAssembly만 손잡이/몸통이 있다
    grasp_parts, nut_states = [], []

    while n_env_steps < max_steps:
        obs_batch = _build_obs_batch(obs_history, obs_keys, rgb_keys, normalizer, device, extra_obs_fn=None)
        if obs_log is not None:
            obs_log.append(_compact_obs(obs_batch, rgb_keys))
        with torch.no_grad():
            global_cond = policy.get_global_cond(obs_batch)  # (1, cond_dim)
            d_before = dstg_reward.d(obs_batch).item()

        policy.inference_scheduler.set_timesteps(policy.num_inference_steps, device=device)
        shape = (1, pred_horizon, action_dim)
        x_final, xs = ddpo_fns.sample_with_trace(
            policy.unet, policy.inference_scheduler, global_cond, shape, device, generator=generator
        )
        action_chunk = normalizer.unnormalize_action(x_final[0].detach().cpu())  # (Tp, Da)
        # 상대 궤적 정책이면 청크 시작 직전 관측(obs_history[-1])의 손끝 자세 기준 월드 목표로 바꾼다(아니면 그대로)
        action_chunk = torch.as_tensor(relative_to_world_chunk(policy, action_chunk.numpy(), obs_history[-1]))

        for t in range(action_horizon):
            action = action_chunk[t].numpy()
            obs_raw, _reward, done, _info = env.step(action)
            obs_history.append(obs_raw)
            if hasattr(dstg_reward, "observe"):
                dstg_reward.observe(obs_raw)
            n_env_steps += 1
            if track_grasp:
                grasp_parts.append(grasp_part(env.env))
                nut_states.append(nut_state(env.env))
            if env.is_success()["task"]:
                env_success = True
            if env_success or done or n_env_steps >= max_steps:
                break

        obs_batch_after = _build_obs_batch(obs_history, obs_keys, rgb_keys, normalizer, device, extra_obs_fn=None)
        with torch.no_grad():
            d_after = dstg_reward.d(obs_batch_after).item()
        r = compute_decision_reward(d_before, d_after)

        global_conds.append(global_cond[0].detach().cpu())
        xs_list.append(xs[:, 0].detach().cpu())  # (n_steps+1, Tp, Da), 배치축(=1) 제거
        rewards.append(r)

        if termination == "learned":
            with torch.no_grad():
                stop = bool(dstg_reward.success(obs_batch_after)[0]) or n_env_steps >= max_steps
        else:  # "env"
            stop = env_success or n_env_steps >= max_steps
        if stop:
            break

    env_success, hacky = judge_success(env_success, grasp_parts, hacky_as_failure)
    if state_log is not None and nut_states:   # 실패 에피소드의 STG 진전이 실제 진전인지 보려는 끝 상태(진단 전용)
        z = np.array([s[0] for s in nut_states])
        state_log.append({"lift_max_cm": 100 * float(z.max() - z[0]), "peg_xy_end_cm": 100 * nut_states[-1][1],
                          "eef_handle_end_cm": 100 * nut_states[-1][2], "grasp_end": grasp_parts[-1] or "none",
                          "handle_ever": "handle" in grasp_parts})
    stg_rewards = np.asarray(rewards, dtype=np.float32)   # 종료 보상·0 처리 전 STG 보상(필터·출렁임 기록용)
    rewards = add_terminal_reward(rewards, env_success, success_bonus, failure_penalty, zero_failure_dense, dense)
    returns = compute_returns(rewards, gamma)
    decisions = list(zip(global_conds, xs_list, returns, rewards))
    return decisions, env_success, n_env_steps, stg_rewards, hacky


# --------------------------------------------------------------------- 진단

def _load_drift_batch(calib_dataset, val_idx, device):
    idx = list(val_idx[: min(DRIFT_N_OBS, len(val_idx))])
    loader = DataLoader(Subset(calib_dataset, idx), batch_size=len(idx), shuffle=False)
    batch = next(iter(loader))
    return {k: v.to(device) for k, v in batch["obs"].items()}


def _drift_metric(base_unet, cur_unet, global_cond, x_fixed, t_fixed):
    """원본(고정) unet과 현재 unet이 같은 (x, t, global_cond)에서 내는 노이즈 예측의 L2 거리
    평균 — 진단용일 뿐 손실에 넣지 않는다(reward hacking으로 정책이 무너지는 걸 조기에 보기
    위함, phase 4 step 3과 동일 목적). 전체 역확산 체인을 다시 샘플하지 않고 unet 출력만
    비교해 매 iteration 비용을 낮춘다."""
    with torch.no_grad():
        eps_base = base_unet(x_fixed, t_fixed, global_cond)
        eps_cur = cur_unet(x_fixed, t_fixed, global_cond)
    return (eps_cur - eps_base).flatten(1).norm(dim=-1).mean().item()


def _assert_encoders_frozen(before, after):
    for k, v in before.items():
        if not torch.equal(v, after[k]):
            raise RuntimeError(
                f"비전 인코더 파라미터 {k}가 DDPO 업데이트로 바뀌었다 — step_logp의 그래디언트가 "
                "policy.encoders로 새고 있다는 뜻이다. optimizer가 policy.unet.parameters()만 "
                "받는지, global_cond가 no_grad로 계산·detach됐는지 확인할 것. 즉시 중단."
            )


def _save_checkpoint(policy, cfg, out_path, epoch, task_cfg, policy_cfg, policy_name, stats_path):
    """cfg.out(최종)과 best-so-far 경로 둘 다 이 함수로 저장한다(payload 형식 통일)."""
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "model": policy.state_dict(),
        "epoch": epoch,
        "si_dstg_ckpt": cfg.dstg_ckpt,
        "si_statistic": cfg.statistic,
        "si_gamma": cfg.gamma,
        "si_reinforce_scale": cfg.reinforce_scale,
        "si_iterations": cfg.iterations,
        "si_episodes_per_iter": cfg.episodes_per_iter,
        "si_base_ckpt": cfg.policy_ckpt,
    }
    torch.save(payload, out_path)
    save_run_config(out_dir, task_cfg, policy_cfg, policy_name)
    shutil.copy(stats_path, os.path.join(out_dir, "normalization_stats.json"))


# ------------------------------------------------------------------------ main

def _bind_sampler(eta, min_std, logp_min_std=None):
    """ddpo 함수들에 샘플러 설정(DDIM eta, 노이즈 하한)을 묶는다 — 롤아웃(`sample_with_trace`)과
    업데이트(`step_logp*`)가 서로 다른 전이를 쓰면 로그확률이 조용히 틀리므로 한 곳에서만 정한다.

    `logp_min_std`(None이면 `min_std`와 같음)는 로그확률 쪽 하한만 따로 둔다 — DPPO 원본의
    min_sampling_denoising_std / min_logprob_denoising_std 분리. 샘플링 하한 0 + 로그확률 하한 0.1이면
    롤아웃은 노이즈 없는 평가와 같은 분포로 돌고, 표준편차가 작은(또는 0인 마지막) 단계의 확률비는
    0.1 가우시안으로 재서 수치가 안정된다(원본도 두 하한이 다를 때 잘림 보정 없이 이렇게 쓴다)."""
    logp_min_std = min_std if logp_min_std is None else logp_min_std
    fns = {"sample_with_trace": partial(ddpo_module.sample_with_trace, eta=eta, min_std=min_std)}
    fns.update({name: partial(getattr(ddpo_module, name), eta=eta, min_std=logp_min_std)
                for name in ("step_logp", "step_logp_elem")})
    return SimpleNamespace(**fns)


def _pair_logp_nograd(policy, ddpo_module, global_cond_all, xs_all, timesteps_all,
                      j_idx, p_idx, batch_size, device, horizon):
    """수집 시점 정책(=행동 정책)의 (결정, 디노이징-단계)별 로그확률. PPO 비율의 분모다.

    업데이트 전에 한 번만 재므로 첫 epoch의 비율은 정확히 1이 된다 — 그게 맞는지는
    clip_frac과 approx_kl이 첫 epoch에서 0인지로 바로 보인다.
    """
    out = torch.empty(len(j_idx), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(j_idx), batch_size):
            sl = slice(start, start + batch_size)
            bj, bp = j_idx[sl], p_idx[sl]
            lp = dppo_module.reduce_logp(ddpo_module.step_logp_elem(
                policy.unet, policy.inference_scheduler, global_cond_all[bj].to(device),
                xs_all[bj, bp].to(device), xs_all[bj, bp + 1].to(device),
                timesteps_all[bp].to(device)), horizon)
            out[sl] = lp.detach().cpu()
    return out


def _dppo_update(policy, ddpo_module, optimizer, critic, critic_optimizer, global_cond_all,
                 xs_all, rewards_all, ep_decision_counts, timesteps_all, n_pairs_per_decision,
                 cfg, device, it, global_cond_fn=None):
    """DPPO 업데이트 — 한 배치를 cfg.update_epochs번 재사용한다.

    어드밴티지는 결정(=청크) 단위 GAE로 만들고, 한 결정의 디노이징 단계들은 그 값에 단계별
    할인만 곱해 나눠 갖는다(dppo.py 참고). 크리틱은 정책과 별도 옵티마이저로 같은 배치에서 학습한다.

    global_cond_fn(결정 인덱스 배열) -> global_cond(그래디언트 흐름): 주면 정책 쪽 로그확률을 인코더를 다시 통과시켜 계산해
    인코더까지 미세조정한다(DPPO 원본처럼 액터 전체). 이전 정책 로그확률과 크리틱 입력은 수집 때 저장한 global_cond 그대로다.
    """
    steps = dppo_module.denoising_step_filter(n_pairs_per_decision, cfg.get("ft_denoising_steps"))
    n_decisions = global_cond_all.shape[0]
    j_idx = np.repeat(np.arange(n_decisions), len(steps))
    p_idx = np.tile(steps, n_decisions)
    k_idx = np.tile(np.arange(len(steps)), n_decisions)
    discount, clip = dppo_module.denoising_weights(np.arange(len(steps)), len(steps), cfg.gamma_denoising,
                                                   cfg.clip_ratio, cfg.clip_ratio_base, cfg.clip_ratio_rate)
    horizon = cfg.policy.action_horizon   # 청크에서 실제 실행하는 앞쪽 스텝 수
    # DPPO 원본(train_ppo_agent.py): 처음 n_critic_warmup_itr iteration은 크리틱만 배우고 정책은 그대로 둔다
    # (원본 itr는 0부터, 우리 it는 1부터라 it <= n). 정책 쪽 로그확률 계산도 건너뛴다.
    warmup = it <= cfg.get("n_critic_warmup_itr", 0)

    logp_old = None if warmup else _pair_logp_nograd(policy, ddpo_module, global_cond_all, xs_all, timesteps_all,
                                                     j_idx, p_idx, cfg.logp_batch, device, horizon)

    # 결정별 V(o) -> 에피소드마다 끊어 GAE. 에피소드 경계를 무시하면 다음 에피소드의
    # 보상이 이번 에피소드 마지막 결정으로 새어든다.
    with torch.no_grad():
        values = critic(global_cond_all.to(device)).cpu().numpy()
    adv_all, ret_all, off = [], [], 0
    for n in ep_decision_counts:
        a, r = dppo_module.gae(rewards_all[off:off + n], values[off:off + n],
                               cfg.gamma, cfg.gae_lambda)
        adv_all.append(a); ret_all.append(r); off += n
    adv_all = np.concatenate(adv_all)
    ret_all = torch.as_tensor(np.concatenate(ret_all), dtype=torch.float32, device=device)
    if cfg.advantage_norm:
        adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)

    rng = np.random.default_rng(cfg.seed0 + it)
    # ppo_batch: 옵티마이저 한 스텝의 쌍 수(null이면 logp_batch와 같음 = 예전 동작). logp_batch는 GPU 메모리 청크일 뿐 —
    # 청크 그래디언트를 모아 ppo_batch마다 한 번 step한다(DPPO 원본: 큰 배치 + 그래디언트 누적, 2026-10-07 원인 분석).
    ppo_batch = cfg.get("ppo_batch") or cfg.logp_batch
    losses, infos = [], []

    def critic_step(dec_idx):
        v = critic(global_cond_all[dec_idx].to(device))
        v_loss = torch.nn.functional.mse_loss(v, ret_all[dec_idx])
        critic_optimizer.zero_grad()
        (cfg.value_coef * v_loss).backward()
        critic_optimizer.step()
        return float(v_loss)

    for epoch in range(cfg.update_epochs):
        perm = rng.permutation(len(j_idx))
        for start in range(0, len(perm), ppo_batch):
            mb = perm[start:start + ppo_batch]
            if warmup:
                losses.append(0.0); infos.append({})
                if cfg.get("critic_per_minibatch"):
                    infos[-1]["value_loss"] = critic_step(np.unique(j_idx[mb]))
                continue
            optimizer.zero_grad()
            loss_sum, mb_infos = 0.0, []
            for c in range(0, len(mb), cfg.logp_batch):
                sl = mb[c:c + cfg.logp_batch]
                bj, bp, bk = j_idx[sl], p_idx[sl], k_idx[sl]
                if global_cond_fn is not None:   # 결정마다 인코더를 한 번만 통과시켜 그 결정의 디노이징 쌍들이 나눠 쓴다
                    uj, inv = np.unique(bj, return_inverse=True)
                    cond_b = global_cond_fn(uj)[torch.as_tensor(inv, device=device)]
                else:
                    cond_b = global_cond_all[bj].to(device)
                lp = dppo_module.reduce_logp(ddpo_module.step_logp_elem(
                    policy.unet, policy.inference_scheduler, cond_b,
                    xs_all[bj, bp].to(device), xs_all[bj, bp + 1].to(device),
                    timesteps_all[bp].to(device)), horizon)
                adv_b = torch.as_tensor(adv_all[bj] * discount[bk], dtype=torch.float32, device=device)
                clip_b = torch.as_tensor(clip[bk], dtype=torch.float32, device=device)
                loss, info = dppo_module.clipped_surrogate(lp, logp_old[sl].to(device), adv_b, clip_b)
                (loss * len(sl) / len(mb)).backward()   # 청크 평균 → 미니배치 평균
                loss_sum += loss.item() * len(sl) / len(mb)
                mb_infos.append((len(sl), info))
            if cfg.get("max_grad_norm"):   # 인코더를 같이 학습하면 그 파라미터도 옵티마이저에 있다
                torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], cfg.max_grad_norm)
            optimizer.step()
            losses.append(loss_sum)
            infos.append({k: sum(n * i[k] for n, i in mb_infos) / len(mb) for k in mb_infos[0][1]})
            if cfg.get("critic_per_minibatch"):   # DPPO 원본 Algorithm 1(21행): 크리틱도 미니배치마다
                infos[-1]["value_loss"] = critic_step(np.unique(j_idx[mb]))

        if not cfg.get("critic_per_minibatch"):
            # 크리틱은 결정 단위라 쌍 단위보다 훨씬 작다 — epoch마다 전부 한 번에 돌린다.
            infos[-1]["value_loss"] = critic_step(np.arange(n_decisions))

    agg = {k: float(np.mean(v)) if (v := [i[k] for i in infos if k in i]) else 0.0 for k in
           ("ratio_mean", "clip_frac", "approx_kl", "value_loss")}
    agg["adv_std"] = float(adv_all.std())
    return losses, agg


@hydra.main(config_path="../configs", config_name="train_si", version_base=None)
def main(cfg: DictConfig):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed0)

    # task/policy는 policy_ckpt 옆 run_config.yaml에서 복원한다 — eval.py의 _apply_run_config와
    # 동일 이유(학습·추론 설정이 사람 실수로 어긋나는 걸 구조적으로 막음). 직접 대입으로
    # 교체한다(OmegaConf.merge는 깊은 병합이라 defaults의 square.yaml에만 있고 실제 학습
    # task엔 없는 필드가 살아남는 문제가 있음 — eval.py의 동일 주석 참고).
    saved = load_run_config(cfg.policy_ckpt)
    if saved is not None:
        cfg.task = saved.task
        cfg.policy = saved.policy
        policy_name = saved.policy_name
        logger.info(f"run_config.yaml에서 자동 적용: task={saved.task.name} policy_name={policy_name}")
    else:
        policy_name = "diffusion"
    task_cfg, policy_cfg = cfg.task, cfg.policy

    policy = registry.create_policy(policy_name, task_cfg, policy_cfg).to(device)
    load_epoch_checkpoint(cfg.policy_ckpt, policy, device)
    if policy_name == "diffusion_dp":
        raise ValueError("diffusion_dp는 청크 1번부터 실행한다 — DPPO 수집·로그확률([:, :horizon])이 아직 그 오프셋을 모른다")
    policy.eval()  # VisionEncoder crop을 CenterCrop으로 고정(rollout.py/eval.py와 동일 관례) —
    # 학습 내내 이 모드를 유지한다(BatchNorm은 이미 GroupNorm으로 교체돼 있어 train/eval
    # 차이가 없고, RandomCrop 같은 확률적 augmentation만 이 플래그로 갈린다).
    # 샘플러: 수집기와 같은 DDIM(기본 10스텝, eta=1). ddim_steps가 0/null이면 학습 때의 DDPM 그대로.
    maybe_speed_up_inference(policy, cfg.get("ddim_steps") or None, eta=cfg.get("ddim_eta", 1.0))
    eta = getattr(policy, "inference_step_kwargs", {}).get("eta", 1.0)
    min_std = cfg.get("min_denoising_std") if cfg.algo == "dppo" else None
    logp_min_std = cfg.get("min_logprob_std") if cfg.algo == "dppo" else None
    logp_floor = min_std if logp_min_std is None else logp_min_std   # 로그확률에 실제 쓰이는 하한
    if eta <= 0 and not min_std:
        raise ValueError("ddim_eta=0은 단계별 노이즈가 없어 로그확률이 정의되지 않는다 — eta>0으로 돌릴 것.")
    ddpo_fns = _bind_sampler(eta, min_std, logp_min_std)
    policy.encoders.requires_grad_(False)  # 이중 안전판 — collect 단계는 이미 no_grad로 감싸고
    # global_cond를 detach해서 저장하므로 인코더로 그래디언트가 흐를 경로 자체가 없지만,
    # DstgPredictor(step 1)와 같은 원칙으로 명시적으로도 얼려둔다.

    base_unet = copy.deepcopy(policy.unet).to(device)
    base_unet.requires_grad_(False)
    base_unet.eval()

    stats_path = os.path.join(os.path.dirname(cfg.policy_ckpt), "normalization_stats.json")
    normalizer = MinMaxNormalizer(load_stats(stats_path))
    obs_keys = task_obs_keys(task_cfg)
    rgb_keys = list(task_cfg.rgb_keys) if is_image_task(task_cfg) else []

    dstg_reward = load_stg_reward(cfg.dstg_ckpt, normalizer, statistic=cfg.statistic, cvar_alpha=cfg.cvar_alpha, device=device)

    # 예측기 키 + 정책 키 — 이미지만 쓰는 예측기(obs_parts=feat)여도 드리프트 배치는 정책 입력 전부가 필요하다
    calib_dataset = RobomimicSequenceDataset(
        hdf5_path=cfg.calib_hdf5_path, obs_keys=list(dict.fromkeys([*dstg_reward.obs_keys, *obs_keys])),
        obs_horizon=dstg_reward.obs_horizon, pred_horizon=1, normalizer=normalizer,
        rgb_keys=list(dict.fromkeys([*dstg_reward.rgb_keys, *rgb_keys])),
        relative_action_scale=DiffusionTrainer._relative_scale(task_cfg),   # 상대 궤적 정책이면 액션이 10차원이라 정규화기와 맞춘다
    )
    _, val_idx, n_train_demos, n_val_demos = _episode_split(calib_dataset, cfg.calib_val_fraction, cfg.calib_split_seed)

    if (cfg.get("success_bonus") or cfg.get("failure_penalty") or cfg.get("zero_failure_dense")
            or not cfg.get("dense_reward", True)) and cfg.termination != "env":
        raise ValueError("success_bonus·failure_penalty는 termination=env에서만 쓴다 — 성공 판정과 에피소드 끝이 어긋난다")
    if cfg.get("hack_filter_threshold") is not None and (cfg.termination != "env" or cfg.algo != "dppo"):
        raise ValueError("hack_filter_threshold는 termination=env·algo=dppo에서만 쓴다 — 실패 판정에 환경 성공이 필요하다")
    if cfg.termination == "learned":
        best_s, calib_metrics = calibrate_threshold(dstg_reward, calib_dataset, val_idx)
        dstg_reward.threshold = best_s
        logger.info(
            f"[calib] threshold s={best_s:.3f} f1={calib_metrics['f1']:.3f} precision={calib_metrics['precision']:.3f} "
            f"recall={calib_metrics['recall']:.3f} (held-out {n_val_demos} demos/{len(val_idx)} samples, "
            f"train={n_train_demos} demos)"
        )
        print(f"[calib] threshold s={best_s:.3f} f1={calib_metrics['f1']:.3f}", flush=True)

    # ---- 드리프트 진단용 고정 배치(held-out demo 프레임 + 고정 노이즈 x + 고정 t) ----
    drift_obs = _load_drift_batch(calib_dataset, val_idx, device)
    with torch.no_grad():
        drift_global_cond = policy.get_global_cond(drift_obs)
    drift_gen = torch.Generator(device=device).manual_seed(DRIFT_SEED)
    drift_x = torch.randn(
        (drift_global_cond.shape[0], policy_cfg.pred_horizon, task_cfg.action_dim),
        generator=drift_gen, device=device,
    )
    policy.inference_scheduler.set_timesteps(policy.num_inference_steps, device=device)
    n_steps = len(policy.inference_scheduler.timesteps)
    drift_t = policy.inference_scheduler.timesteps[n_steps // 2].expand(drift_global_cond.shape[0])

    env = make_eval_env(task_cfg)

    finetune_encoder = bool(cfg.get("finetune_encoder", False))
    if finetune_encoder:   # DPPO 원본처럼 액터 전체 — 인코더는 BC 때처럼 작은 학습률(encoder_lr_scale배). 보상이 인코더와 따로일 때만 안전하다
        policy.encoders.requires_grad_(True)
        optimizer = torch.optim.Adam([{"params": policy.unet.parameters()},
                                      {"params": policy.encoders.parameters(), "lr": cfg.lr * cfg.get("encoder_lr_scale", 0.1)}],
                                     lr=cfg.lr, foreach=False)   # foreach는 파라미터 전체 크기 임시 텐서를 만들어 12GB GPU에서 OOM(2026-12-02)
    else:
        optimizer = torch.optim.Adam(policy.unet.parameters(), lr=cfg.lr, foreach=False)
    critic = critic_optimizer = None
    if cfg.algo == "dppo":
        # cond_dim은 정책이 실제로 내놓는 global_cond에서 재는 게 확실하다 — 설정값을
        # 베끼면 인코더가 바뀌었을 때 조용히 어긋난다.
        cond_dim = int(drift_global_cond.shape[-1])   # 위에서 이미 잰 값 재사용
        critic = dppo_module.Critic(cond_dim, hidden=tuple(cfg.critic_hidden)).to(device)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.value_lr)
        logger.info(f"DPPO: critic cond_dim={cond_dim} update_epochs={cfg.update_epochs} "
                    f"clip={cfg.clip_ratio_base}~{cfg.clip_ratio} gae_lambda={cfg.gae_lambda} "
                    f"gamma_denoising={cfg.gamma_denoising} min_denoising_std={min_std} min_logprob_std={logp_floor} "
                    f"ft_denoising_steps={cfg.get('ft_denoising_steps')} "
                    f"reward_scale_running={cfg.get('reward_scale_running')} n_critic_warmup_itr={cfg.get('n_critic_warmup_itr', 0)}")
    reward_scaler = dppo_module.RunningRewardScaler(num_envs=1) if (cfg.algo == "dppo" and cfg.get("reward_scale_running")) else None
    generator = torch.Generator(device=device).manual_seed(cfg.seed0 + 1_000_000)
    env_seed_counter = cfg.seed0

    first_update_checked = False
    # 로그확률 하한이 있으면 마지막 단계도 로그확률이 있다. 없으면 결정론적이라 뺀다.
    n_pairs_per_decision = n_steps if logp_floor else n_steps - 1
    os.makedirs(os.path.dirname(cfg.out) or ".", exist_ok=True)

    best_succ_rate, best_R_mean, best_it = -1.0, -np.inf, None
    out_root, out_ext = os.path.splitext(cfg.out)
    best_out = f"{out_root}_best{out_ext}"
    # iteration마다 통계량(집계 + 에피소드별 raw 배열)을 한 줄씩 append하는 JSON Lines
    # 파일 — 실제 모델 체크포인트는 best/final 둘만 저장되지만(용량 문제), 이 파일은
    # 매 iteration 다 남기므로 나중에 "그 iteration에서 뭐가 있었는지"를 소급 조회할 수
    # 있다(2026-08-11: 2D에서 이 로그가 없어 지난 iteration들의 성공길이 분포 등을 못
    # 구했던 문제의 재발 방지).
    stats_jsonl_path = os.path.join(os.path.dirname(cfg.out) or ".", "train_stats.jsonl")
    wandb_run = None
    if cfg.get("use_wandb", False):   # iteration마다 train_stats.jsonl과 같은 값(에피소드별 배열 제외)을 올린다
        import wandb

        wandb_run = wandb.init(
            project=cfg.wandb_project, name=cfg.get("wandb_run_name"), group=cfg.get("wandb_group"),
            mode=cfg.get("wandb_mode", "online"), dir=os.path.dirname(cfg.out) or ".", save_code=False,
            settings=wandb.Settings(disable_git=True),
            config={k: cfg.get(k) for k in (
                "algo", "policy_ckpt", "dstg_ckpt", "iterations", "episodes_per_iter", "max_steps", "termination",
                "lr", "gamma", "statistic", "advantage_norm", "ddim_steps", "ddim_eta", "min_denoising_std", "min_logprob_std",
                "update_epochs", "clip_ratio", "clip_ratio_base", "gae_lambda", "value_lr", "logp_batch", "seed0",
                "success_bonus", "failure_penalty", "hack_filter_threshold", "zero_failure_dense", "dense_reward",
                "finetune_encoder", "encoder_lr_scale",
                "ppo_batch", "critic_per_minibatch", "gamma_denoising", "clip_ratio_base", "critic_hidden")})

    # 이어 돌리기(2026-11-22 사용자 요청): iteration마다 si_resume_state.pt를 덮어쓴다. resume=true면 거기서 이어
    # cfg.iterations(전체 목표 iteration 수)까지 돈다. 인코더는 얼려져 있어 UNet·크리틱·옵티마이저·보상 정규화·시드만 있으면 된다.
    resume_path = os.path.join(os.path.dirname(cfg.out) or ".", "si_resume_state.pt")
    start_it = 1
    if cfg.get("resume", False):
        st = torch.load(resume_path, map_location=device, weights_only=False)
        policy.unet.load_state_dict(st["unet"])
        optimizer.load_state_dict(st["optimizer"])
        if critic is not None:
            critic.load_state_dict(st["critic"])
            critic_optimizer.load_state_dict(st["critic_optimizer"])
        if reward_scaler is not None:
            reward_scaler = st["reward_scaler"]
        generator.set_state(st["generator"].cpu() if hasattr(st["generator"], "cpu") else st["generator"])
        env_seed_counter, first_update_checked = st["env_seed_counter"], st["first_update_checked"]
        best_succ_rate, best_R_mean, best_it = st["best"]
        start_it = st["it"] + 1
        logger.info(f"이어 돌리기: {resume_path} it={st['it']} -> it {start_it}..{cfg.iterations}")
        print(f"이어 돌리기: it {start_it}..{cfg.iterations} ({resume_path})", flush=True)

    for it in range(start_it, cfg.iterations + 1):
        t_iter_start = time.time()

        all_global_cond, all_xs, all_R, all_r = [], [], [], []
        all_obs = []   # finetune_encoder일 때 결정별 정책 입력(_compact_obs)
        ep_lens, ep_decision_counts, ep_env_succ, ep_returns = [], [], [], []
        ep_filtered, upd_decision_counts = [], []   # 업데이트에서 뺀 에피소드(해킹형 실패), 남은 에피소드의 결정 수
        ep_stg_net, ep_stg_tv = [], []   # STG 보상 합(순 진전)과 |보상| 합(출렁임) — 종료 보상·0 처리 전
        ep_end_state = []   # 에피소드 끝 시뮬 상태 요약(nut_state) — 진단 전용
        ep_hacky = []   # 환경 성공인데 마지막 파지가 손잡이가 아닌 에피소드(hacky_as_failure면 실패로 셈)

        with torch.no_grad():
            for ep_i in range(cfg.episodes_per_iter):
                np.random.seed(env_seed_counter)  # robosuite 초기 배치 시퀀스 고정(eval.py와 동일 방식)
                env_seed_counter += 1
                decisions, env_success, n_env_steps, stg_rewards, hacky = collect_episode_si(
                    env, policy, ddpo_fns, dstg_reward, normalizer, obs_keys, rgb_keys,
                    policy_cfg.obs_horizon, policy_cfg.action_horizon, policy_cfg.pred_horizon,
                    task_cfg.action_dim, cfg.max_steps, device, cfg.gamma, generator, cfg.termination,
                    cfg.get("success_bonus", 0.0), cfg.get("failure_penalty", 0.0), cfg.get("zero_failure_dense", False),
                    cfg.get("dense_reward", True), cfg.get("hacky_as_failure", False), state_log=ep_end_state,
                    obs_log=(ep_obs := []) if finetune_encoder else None,
                )
                ep_hacky.append(hacky)
                skip = skip_episode(stg_rewards, env_success, hacky, cfg.get("hack_filter_threshold"), cfg.get("drop_hacky", False))
                ep_filtered.append(skip)
                ep_stg_net.append(float(stg_rewards.sum())); ep_stg_tv.append(float(np.abs(stg_rewards).sum()))
                if not skip:
                    upd_decision_counts.append(len(decisions))
                    if finetune_encoder:
                        all_obs += ep_obs
                    for gc, xs, ret, rew in decisions:
                        all_global_cond.append(gc)
                        all_xs.append(xs)
                        all_R.append(ret)
                        all_r.append(rew)
                ep_lens.append(n_env_steps)
                ep_decision_counts.append(len(decisions))
                ep_env_succ.append(env_success)
                ep_returns.append(float(sum(rew for *_, rew in decisions)))   # 할인 없는 보상 합(성공 보상 포함)
                print(f"  it={it} ep {ep_i + 1}/{cfg.episodes_per_iter}: steps={n_env_steps} "
                      f"decisions={len(decisions)} success={env_success}  "
                      f"누적 성공 {sum(ep_env_succ)}/{ep_i + 1} ({sum(ep_env_succ) / (ep_i + 1):.1%})"
                      + ("  [업데이트에서 뺌]" if skip else "") + ("  [야매]" if hacky else ""), flush=True)

        # 전부 걸러지면(해킹형 실패만) 업데이트 없이 통계·저장만 한다.
        global_cond_all = torch.stack(all_global_cond) if all_global_cond else None  # (N, cond_dim), CPU
        xs_all = torch.stack(all_xs) if all_xs else None                              # (N, n_steps+1, Tp, Da), CPU
        R_all = np.asarray(all_R or [0.0], dtype=np.float32)
        n_decisions = len(all_global_cond)

        if cfg.advantage_norm:
            R_train = (R_all - R_all.mean()) / (R_all.std() + 1e-8)
        else:
            R_train = R_all

        timesteps_all = policy.inference_scheduler.timesteps[:n_pairs_per_decision]
        ppo_info = {}

        if cfg.algo == "dppo" and not all_global_cond:
            losses = [0.0]
            print(f"  it={it}: 모든 에피소드가 해킹형 실패라 업데이트를 건너뜀", flush=True)
        elif cfg.algo == "dppo":
            rewards_upd = np.asarray(all_r, dtype=np.float32)
            if reward_scaler is not None:   # DPPO 원본 reward_scale_running: 역방향 할인합의 이동 표준편차로 나눔
                first = np.zeros(len(rewards_upd))
                first[np.cumsum([0] + list(upd_decision_counts[:-1]))] = 1
                rewards_upd = reward_scaler(rewards_upd[None], first[None])[0].astype(np.float32)
            env.env.close(); torch.cuda.empty_cache()   # 업데이트 동안 렌더러(EGL) GPU 메모리를 비운다(12GB GPU OOM, 2026-12-02)
            losses, ppo_info = _dppo_update(
                policy, ddpo_fns, optimizer, critic, critic_optimizer, global_cond_all,
                xs_all, rewards_upd, upd_decision_counts,
                timesteps_all, n_pairs_per_decision, cfg, device, it,
                global_cond_fn=(lambda js: policy.get_global_cond(_stack_obs([all_obs[j] for j in js], rgb_keys, device)))
                if finetune_encoder else None)
            torch.cuda.empty_cache(); env = make_eval_env(task_cfg)   # 업데이트가 잡아 둔 캐시를 돌려준 뒤 렌더러를 다시 만든다
            if not first_update_checked:
                first_update_checked = True
        else:
            # ---- (결정, 역확산-단계) 쌍 나열 → 셔플 → 미니배치 순회 (이 배치로 딱 한 번) ----
            j_idx, p_idx = _tile_pair_indices(n_decisions, n_pairs_per_decision)
            perm = np.random.default_rng(cfg.seed0 + it).permutation(len(j_idx))
            j_idx, p_idx = j_idx[perm], p_idx[perm]

            losses = []
            n_total_pairs = len(j_idx)
            n_batches = (n_total_pairs + cfg.logp_batch - 1) // cfg.logp_batch
            for b_i, start in enumerate(range(0, n_total_pairs, cfg.logp_batch)):
                sl = slice(start, start + cfg.logp_batch)
                bj, bp = j_idx[sl], p_idx[sl]
                if n_batches > 4 and (b_i % max(1, n_batches // 10) == 0 or b_i == n_batches - 1):
                    print(f"  it={it} REINFORCE 배치 {b_i + 1}/{n_batches}", flush=True)

                global_cond_b = global_cond_all[bj].to(device)
                x_in_b = xs_all[bj, bp].to(device)
                x_out_b = xs_all[bj, bp + 1].to(device)
                t_b = timesteps_all[bp].to(device)
                R_b = torch.as_tensor(R_train[bj], dtype=torch.float32, device=device)

                if not first_update_checked:
                    encoders_before = {k: v.clone() for k, v in policy.encoders.state_dict().items()}

                lp = ddpo_fns.step_logp(policy.unet, policy.inference_scheduler, global_cond_b, x_in_b, x_out_b, t_b)
                loss = -cfg.reinforce_scale * (R_b * lp).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())

                if not first_update_checked:
                    _assert_encoders_frozen(encoders_before, policy.encoders.state_dict())
                    first_update_checked = True
                    logger.info("[check] 첫 업데이트 후 비전 인코더 파라미터 불변 확인됨.")

        # ---- 로그 -----------------------------------------------------------
        drift = _drift_metric(base_unet, policy.unet, drift_global_cond, drift_x, drift_t)
        n_env_succ = sum(ep_env_succ)
        iter_time = time.time() - t_iter_start

        msg = (
            f"it={it:4d}  R_mean={R_all.mean():+8.4f}  |R|_mean={np.abs(R_all).mean():7.4f}  "
            f"env_succ_rate={n_env_succ / cfg.episodes_per_iter:5.1%}  "
            f"decisions_per_ep={np.mean(ep_decision_counts):5.1f}  ep_len_mean={np.mean(ep_lens):6.1f}  "
            f"drift_L2={drift:7.4f}  loss={np.mean(losses):+9.5f}  filtered={sum(ep_filtered)}  hacky={sum(ep_hacky)}  time={iter_time:5.1f}s"
            + ("".join(f"  {k}={v:+.4f}" for k, v in ppo_info.items()) if ppo_info else "")
        )
        print(msg, flush=True)
        logger.info(msg)

        succ_lens = [n for n, s in zip(ep_lens, ep_env_succ) if s]
        stats_row = {
            **{f"ppo_{k}": v for k, v in ppo_info.items()},
            "it": it,
            "R_mean": float(R_all.mean()), "R_abs_mean": float(np.abs(R_all).mean()),
            "env_succ_rate": n_env_succ / cfg.episodes_per_iter,
            "decisions_per_ep_mean": float(np.mean(ep_decision_counts)),
            "ep_len_mean": float(np.mean(ep_lens)),
            "ep_len_succ_mean": float(np.mean(succ_lens)) if succ_lens else None,
            "ep_len_succ_median": float(np.median(succ_lens)) if succ_lens else None,
            "drift_L2": float(drift), "loss": float(np.mean(losses)), "iter_time_s": iter_time,
            "ep_lens": ep_lens, "ep_env_succ": ep_env_succ, "ep_returns": ep_returns,
            "n_filtered": int(sum(ep_filtered)), "ep_filtered": ep_filtered,
            "ep_stg_net": ep_stg_net, "ep_stg_tv": ep_stg_tv,
            "n_hacky": int(sum(ep_hacky)), "ep_hacky": ep_hacky, "ep_end_state": ep_end_state,
        }
        with open(stats_jsonl_path, "a") as f:
            f.write(json.dumps(stats_row) + "\n")
        if wandb_run is not None:
            wandb_run.log({k: v for k, v in stats_row.items() if v is not None and not isinstance(v, list)}, step=it)

        if not np.isfinite(R_all).all() or not np.isfinite(drift):
            raise RuntimeError(
                f"it={it}: 리턴 또는 드리프트가 비유한(NaN/inf)이 됐다 — 중단. "
                f"R_all finite={np.isfinite(R_all).all()}  drift={drift}"
            )

        torch.save({"it": it, "unet": policy.unet.state_dict(), "optimizer": optimizer.state_dict(),
                    "critic": critic.state_dict() if critic is not None else None,
                    "critic_optimizer": critic_optimizer.state_dict() if critic_optimizer is not None else None,
                    "reward_scaler": reward_scaler, "generator": generator.get_state(),
                    "env_seed_counter": env_seed_counter, "first_update_checked": first_update_checked,
                    "best": (best_succ_rate, best_R_mean, best_it)}, resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)   # 저장 도중 죽어도 이전 상태가 남는다

        if cfg.get("save_every") and it % cfg.save_every == 0:   # 중간 정책(끝·best만 남으면 경과를 못 본다)
            _save_checkpoint(policy, cfg, cfg.out.replace(".pt", f"_it{it}.pt"), it, task_cfg, policy_cfg, policy_name,
                             stats_path)

        # ---- best-so-far 체크포인트 -----------------------------------------
        # 이 루프는 --episodes-per-iter가 작아(예: 8) iteration별 env_succ_rate
        # 분산이 크다 — 정점을 찍고 다시 나빠지는 경우(2026-08-09 실측: it=7에서
        # 75%까지 올랐다가 이후 drift가 계속 커지며 하락) 마지막 iteration만
        # 저장하면 그 정점을 영영 잃는다. 그래서 env_succ_rate가 갱신될 때마다
        # (동률이면 R_mean으로 타이브레이크) 즉시 별도 파일로 저장해둔다.
        succ_rate = n_env_succ / cfg.episodes_per_iter
        is_new_best = (succ_rate > best_succ_rate or
                      (succ_rate == best_succ_rate and R_all.mean() > best_R_mean))
        if is_new_best:
            best_succ_rate, best_R_mean, best_it = succ_rate, float(R_all.mean()), it
            _save_checkpoint(policy, cfg, best_out, it, task_cfg, policy_cfg, policy_name, stats_path)
            logger.info(f"  [best 갱신] it={it} env_succ_rate={succ_rate:.1%} -> {best_out}")
            print(f"  [best 갱신] it={it} env_succ_rate={succ_rate:.1%} -> {best_out}", flush=True)

    env.env.close()
    if wandb_run is not None:
        wandb_run.finish()

    _save_checkpoint(policy, cfg, cfg.out, cfg.iterations, task_cfg, policy_cfg, policy_name, stats_path)
    logger.info(f"저장: {cfg.out} (+ run_config.yaml, normalization_stats.json)")
    print(f"저장(final): {cfg.out}", flush=True)
    logger.info(f"best-so-far: it={best_it} env_succ_rate={best_succ_rate:.1%} -> {best_out}")
    print(f"best-so-far: it={best_it} env_succ_rate={best_succ_rate:.1%} -> {best_out}", flush=True)


if __name__ == "__main__":
    main()
