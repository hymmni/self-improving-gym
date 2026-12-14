r"""정책만으로 env 리셋부터 max_steps까지 롤아웃해 sim 상태·액션·obs와 손잡이 기준 성공을 저장한다.

STG 보상 상한 실험(2026-12-09)용: (a) 오라클 라벨링에 쓸 states/actions/obs 수집, (b) RL 체크포인트(`policy_it{N}.pt`)나
DP 체크포인트의 성공률 평가. 성공은 env 성공이면서 성공 전 마지막 파지가 손잡이인 경우(야매 성공은 실패).
attrs: is_success(손잡이 기준)·env_success·hacky·length·seed·init_nut_yaw. 샘플러는 eval.py 기본(체크포인트 그대로,
DDPM)이고 파일 attrs["sampler"]에 남긴다. `OUT.summary.json`에 집계(Wilson 95% 구간).

    MUJOCO_GL=egl NUMBA_CACHE_DIR=/tmp/numba_cache /opt/venvs/torch/bin/python -m square_assembly.scripts.collect_policy_rollouts \
        --ckpt <policy.pt> --episodes 80 --seed 0 --out OUT.hdf5 [--full-range] [--no-obs]

이미 출력에 있는 demo는 건너뛰므로 끊겨도 같은 명령으로 이어 간다(단, 건너뛴 만큼 시드 난수열이 어긋난다).
"""

import argparse
import json
import math
import os

import h5py
import numpy as np
import torch

from square_assembly.scripts.branch_rollout import _NoIntervention, grasp_part, is_hacky


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def summarize(attrs):
    n = len(attrs)
    hs = sum(bool(a["env_success"]) and not bool(a["hacky"]) for a in attrs)
    return {"n": n, "handle_success": hs, "env_success": sum(bool(a["env_success"]) for a in attrs),
            "hacky": sum(bool(a["hacky"]) for a in attrs), "rate": hs / n if n else 0.0, "ci95": wilson(hs, n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="DP 학습 체크포인트 또는 train_si 체크포인트(옆에 run_config.yaml 필요)")
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0, help="np/torch 시드 1회 — eval.py eval_seed와 같다")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--full-range", action="store_true", help="nut_yaw_exclude 제거(eval.py nut_yaw_full_range)")
    ap.add_argument("--no-obs", action="store_true", help="obs/*를 저장하지 않는다")
    args = ap.parse_args()

    from omegaconf import open_dict

    from square_assembly.datasets.normalization import MinMaxNormalizer, load_stats
    from square_assembly.factory import registry
    from square_assembly.runners.intervention_rollout import _predict_chunk, collect_episode
    from square_assembly.scripts.collect_square_scripted_intervention import (
        make_recorder, sampler_label, wait_for_renderer, write_episode)
    from square_assembly.scripts.eval import _record_init_nut_yaw
    from square_assembly.utils.checkpoints import load_epoch_checkpoint, load_run_config
    from square_assembly.utils.task_utils import is_image_task, make_eval_env, task_obs_keys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = load_run_config(args.ckpt)
    task_cfg, policy_cfg = saved.task, saved.policy
    if args.full_range and task_cfg.get("env_kwargs"):
        with open_dict(task_cfg.env_kwargs):
            task_cfg.env_kwargs.pop("nut_yaw_exclude", None)
    policy = registry.create_policy(saved.policy_name, task_cfg, policy_cfg).to(device)
    load_epoch_checkpoint(args.ckpt, policy, device)  # DP·train_si 둘 다 ckpt["model"]
    policy.eval()
    sampler = sampler_label(policy)
    normalizer = MinMaxNormalizer(load_stats(os.path.join(os.path.dirname(args.ckpt), "normalization_stats.json")))
    obs_horizon, action_horizon = task_cfg.get("obs_horizon", policy_cfg.obs_horizon), policy_cfg.action_horizon
    obs_keys = task_obs_keys(task_cfg)
    rgb_keys = list(task_cfg.rgb_keys) if is_image_task(task_cfg) else []
    env = wait_for_renderer(lambda: make_eval_env(task_cfg), rgb_keys[0], 84)
    raw = env.env
    yaws = _record_init_nut_yaw(env)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    def predict_fn(history):
        return _predict_chunk(policy, normalizer, history, obs_keys, device, rgb_keys=rgb_keys)

    interv = _NoIntervention()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with h5py.File(args.out, "a") as f:
        f.attrs.update(ckpt=args.ckpt, sampler=sampler, full_range=args.full_range, seed=args.seed)
        out = f.require_group("data")
        for i in range(args.episodes):
            name = f"demo_{i}"
            if name in out:
                continue
            parts = []
            pre_step, obs_ep, states_ep = make_recorder(env, interv, obs_keys, rgb_keys)

            def pre_step_and_grasp(step, obs_raw):
                parts.append(grasp_part(raw))
                return pre_step(step, obs_raw)

            result = collect_episode(
                env, policy, normalizer, obs_keys, obs_horizon, action_horizon, device,
                intervention_fn=interv, max_steps=args.max_steps, pre_step_fn=pre_step_and_grasp,
                predict_fn=predict_fn, print_diagnostics=False,
            )
            success = bool(result["success"])
            g, _ = write_episode(out, name, np.asarray(result["actions"], dtype=np.float64), result["action_modes"],
                                 states_ep, obs_ep, obs_keys, rgb_keys, rgb_keys[0], sampler, raw.sim.model.get_xml())
            if args.no_obs:
                del g["obs"]
            g.attrs.update(is_success=success and not is_hacky(success, parts), env_success=success,
                           hacky=is_hacky(success, parts), length=len(result["actions"]), seed=args.seed,
                           init_nut_yaw=round(yaws[-1], 2) if yaws else float("nan"))
            f.flush()
            print(f"{name}: {g.attrs['length']}/{args.max_steps} yaw={g.attrs['init_nut_yaw']} "
                  f"{'성공' + (' (야매)' if g.attrs['hacky'] else '') if success else '실패'}", flush=True)
        summary = summarize([dict(out[n].attrs) for n in out])
    with open(os.path.splitext(args.out)[0] + ".summary.json", "w") as fp:
        json.dump(summary, fp, indent=1)
    print(summary, flush=True)
    if hasattr(env, "close"):
        env.close()


if __name__ == "__main__":
    main()
