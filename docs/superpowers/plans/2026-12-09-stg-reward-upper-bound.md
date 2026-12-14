# STG 보상 상한 실험 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** sim 상태로 만든 "거의 정확한 STG"가 RL을 희소 보상보다 빠르게 만드는지 판정한다. 1단계에서는 오프라인으로 정확도를 채점하고, 판정을 통과하면 2단계로 RL 조건 A/B/C/C+를 돌린다.

**Architecture:** 진행 순서는 다음과 같다.
1. 상대 궤적 DP를 사람 개입 없이 롤아웃해 sim 상태와 손잡이 판정을 저장한다.
2. 단계별로 상태를 골라 오라클로 완주시켜 정답 스텝 수를 만든다.
3. 상태 STG(16차원 입력, rmlp8과 같은 학습 방식)와 rmlp8을 S1/S2/S3로 채점한다.
4. 판정을 통과하면 `train_si.py`에 정식 PBRS 보상과 크리틱 없는 어드밴티지를 넣고 RL 12런을 돌린다.

**Tech Stack:** Python 3.11 (`/opt/venvs/torch/bin/python`), PyTorch, robosuite/robomimic, h5py, scipy, Hydra(train_si), W&B.

**Spec:** `docs/superpowers/specs/2026-12-04-stg-reward-upper-bound-design.md`

## Global Constraints

- 실행과 테스트는 컨테이너에서 한다: `docker compose exec -T -w /workspace dev /opt/venvs/torch/bin/python ...`, 테스트는 `... -m pytest projects/square_assembly/tests/<file> -q`. sim을 쓰는 명령에는 `MUJOCO_GL=egl NUMBA_CACHE_DIR=/tmp/numba_cache`를 붙인다.
- 성공 판정은 env 성공이면서 성공 전 마지막 파지가 손잡이인 경우다(`branch_rollout.grasp_part`/`is_hacky`). hacky 성공은 실패로 센다.
- 오라클은 `collect_oracle_demos._KW` = `dict(profile=(0.008, 0.0006), blend=True, align_peg=True, keep_grasp=True, regrasp=True, plan_grasp=True)`로 쓰고 상한은 900스텝이다. infeasible이나 glitch가 나온 상태는 빼고, 뺀 개수를 보고한다.
- 오라클을 돌릴 때는 상태마다 새 env를 만들고 `np.random.seed(0)`을 건다. 같은 env를 재사용하면 앞 상태의 영향이 남는다.
- 단계 정의: 너트 z = `states[:, 12]`, PEG xy = (0.23, 0.10).
  - at_peg: 너트와 peg의 xy 거리 < 0.03이고 z > 0.85
  - lifted: z > 0.85
  - table: 그 외
  - t < 20은 고르지 않는다(시작 직후 너트가 z 0.89에서 떨어지는 중이라 단계가 잘못 잡힌다).
- 판정에는 오라클 정답, proper scoring rule, RL 학습곡선만 쓴다. 거짓 진전, 점프 수, 떨어뜨림 Δd는 판정 근거로 쓰지 않는다.
- 학습과 RL 런은 `use_wandb=true`로 띄운다. 띄울 때마다 설정값과 각 값의 이유를 사용자에게 보고한다. 서버를 쓰기 전에는 "MoAI Resources" 캘린더를 확인한다.
- 커밋은 영어 scoped conventional commit으로 쓰고, 본문은 `-` 글머리표로 쓴다. 끝에 attribution 줄을 붙인다. main에 직접 커밋하지 않는다.
- 기준 정책은 `outputs/square_quest_20261204/random30_rel_e500/policy_epoch500.pt`다(Task 4에서 바뀔 수 있다).

## Review Focus

1. **상대 궤적 정책을 DPPO 수집에서 실행하는 경우**: 청크마다 *청크 시작* 손 자세를 기준으로 월드 목표를 계산해야 한다. 스텝마다 기준을 바꾸면 안 된다. Task 2 테스트로 고정한다.
2. **복원한 상태의 그리퍼 누적 명령**: 기록된 액션으로 되살리지 않으면 쥐고 있던 너트가 풀린다. Task 5 테스트로 고정한다.
3. **성공으로 끝난 PBRS 에피소드의 마지막 Φ**: 0이어야 한다. timeout이면 −d_T를 유지해야 한다. Task 9 테스트로 고정한다.
4. **크리틱 없는 조건**: 웜업, 크리틱 스텝, 크리틱 저장과 resume에서 None 크리틱 때문에 죽으면 안 된다. Task 9 테스트로 고정한다.
5. **상태 STG 래퍼와 오프라인 특징의 상태 인덱스**: 래퍼의 `sim.get_state().flatten()[10:17]`과 HDF5 `states[:, 10:17]`이 같아야 한다. Task 7의 래퍼/오프라인 d 최대 차 확인으로 고정한다.

---

### Task 1: 작업 브랜치 만들기

**Files:**
- Commit: `docs/superpowers/specs/2026-12-04-stg-reward-upper-bound-design.md`, 이 플랜

- [ ] **Step 1: 작업 트리 확인.** 현재 브랜치 `feat/stg-rollout-scaling`에 커밋하지 않은 수정 3개가 있다(`stg_scaling_paired.py`, `stg_scaling_sweep.py`, `test_stg_scaling.py`). 이 파일들은 다른 작업분이다. 브랜치를 바꾸기 전에 이 수정을 어떻게 할지(그 브랜치에 커밋하거나 stash) 사용자에게 묻는다.
- [ ] **Step 2: 새 브랜치 만들고 병합**

```bash
git checkout -b feat/stg-reward-upper-bound main
git merge --no-ff feat/dppo-nofloor
git merge --no-ff feat/dp-relative-action
git merge --no-ff feat/oracle-smooth
```
충돌이 나면 양쪽 변경을 모두 살린다. 특히 `intervention_rollout.py`, `task_utils.py`, `factory.py`를 확인한다.
- [ ] **Step 3: 전체 테스트**

Run: `docker compose exec -T dev bash -lc "cd /workspace && /opt/venvs/torch/bin/python -m pytest projects/square_assembly/tests -q"`
Expected: 병합 전 각 브랜치에서 통과하던 테스트가 모두 통과한다.
- [ ] **Step 4: spec과 플랜 커밋**

```bash
git add docs/superpowers/specs/2026-12-04-stg-reward-upper-bound-design.md docs/superpowers/plans/2026-12-09-stg-reward-upper-bound.md
git commit  # docs(stg): add the design and plan for the STG reward upper-bound experiment
```

### Task 2: DPPO 수집에서 상대 궤적 액션 실행

**Files:**
- Modify: `projects/square_assembly/src/square_assembly/scripts/train_si.py` (`collect_episode_si`, `action_chunk = normalizer.unnormalize_action(...)` 직후)
- Test: `projects/square_assembly/tests/test_si_relative_action.py`

**Interfaces:**
- Consumes: `runners.intervention_rollout.relative_to_world_chunk(policy, chunk: np.ndarray, obs_raw: dict) -> np.ndarray` (`policy.relative_action`가 False면 입력을 그대로 돌려준다)

- [ ] **Step 1: 실패하는 테스트 작성.** `test_collect_uses_chunk_start_pose`를 쓴다.
  - 가짜 env, 정책, ddpo_fns로 `collect_episode_si`를 2결정 돌린다.
    - 가짜 정책: `relative_action=True`, 청크 = 영(0) 상대 이동.
    - 가짜 env: 스텝마다 `robot0_eef_pos`를 +0.01씩 옮긴다.
  - 확인할 것: env가 받은 액션의 위치 3차원이 한 청크 안에서 모두 그 청크 시작 손 위치와 같고, 두 번째 청크에서는 두 번째 청크 시작 위치와 같다.
- [ ] **Step 2: 실행해 실패 확인.** Run: `... -m pytest projects/square_assembly/tests/test_si_relative_action.py -q`, Expected: FAIL.
- [ ] **Step 3: 구현.** unnormalize 직후 `action_chunk = torch.as_tensor(relative_to_world_chunk(policy, action_chunk.numpy(), obs_history[-1]))`를 넣는다. 청크를 시작하기 전 마지막 관측을 기준으로 쓴다.
- [ ] **Step 4: 실행해 통과 확인.** Expected: PASS. 전체 테스트도 통과해야 한다.
- [ ] **Step 5: 1-it 스모크.** 상대 궤적 정책으로 `train_si.py`를 `iters=1 eps_per_iter=2`로 돌린다. 나머지 플래그는 run_ft.sh와 같고, 희소 보상이다. 2 에피소드가 끝까지 돌고 로그 성공 판정이 나오는지 확인한다. 기록용으로 W&B는 끄고 `use_wandb=false`로 둔다.
- [ ] **Step 6: Commit.** `feat(si): run relative-trajectory DP chunks in DPPO collection from the chunk-start pose`

### Task 3: 정책 롤아웃 수집과 손잡이 기준 성공률

**Files:**
- Create: `projects/square_assembly/src/square_assembly/scripts/collect_policy_rollouts.py`
- Test: `projects/square_assembly/tests/test_collect_policy_rollouts.py`

**Interfaces:**
- Consumes: `branch_rollout.grasp_part`, `branch_rollout.is_hacky`, `branch_rollout._NoIntervention`, `collect_square_scripted_intervention.make_recorder / write_episode / wait_for_renderer`, `intervention_rollout`의 정책 실행 경로(상대 액션 변환 포함). 사용 예는 `branch_rollout.main()`이 따른다.
- Produces:
  - CLI `--ckpt PATH --episodes N --seed S --out OUT.hdf5 [--full-range] [--no-obs]`.
  - 에피소드 attrs: `is_success`(손잡이 기준), `env_success`, `hacky`, `length`, `seed`.
  - 데이터셋 `states`, `actions`(env에 넣은 delta), `obs/*`(`--no-obs`면 생략).
  - 같은 이름의 `OUT.summary.json`: `{"n", "handle_success", "env_success", "hacky", "rate", "ci95"}`. ci95는 Wilson 구간이다.
  - `summarize(attrs: list[dict]) -> dict`
  - 시드 규칙: `np.random.seed(seed)`, `torch.manual_seed(seed)` 1회. eval.py `eval_seed`와 같게 해서 초기 배치 80개가 기존 평가와 일치해야 한다.

- [ ] **Step 1: 실패하는 테스트 작성.** `test_summarize_counts_hacky_as_failure`를 쓴다. 입력 attrs 3개 `{env_success: T, hacky: F}`, `{T, T}`, `{F, F}`로 `handle_success == 1`, `env_success == 2`, `hacky == 1`, `rate == 1/3`을 확인한다.
- [ ] **Step 2: 실행해 실패 확인**(모듈 없음).
- [ ] **Step 3: 구현.** env 리셋부터 정책만으로 max_steps까지 돌린다. max_steps는 `--max-steps`, 기본 1000이고 eval.py와 같다. 스텝마다 `grasp_part`를 쌓는다. 이미 출력에 있는 demo는 건너뛰어서, 끊겨도 같은 명령으로 이어 갈 수 있게 한다.
- [ ] **Step 4: 테스트 통과 확인.**
- [ ] **Step 5: 손잡이 기준 재집계(2회).** 다른 GPU 작업이 없는지 확인하고 돌린다. 각 80 에피소드, seed 0, `--no-obs`.
  - `--full-range`: 기존 40/80과 비교할 초기 배치. 첫 에피소드들의 초기 yaw가 `outputs/square_quest_20261204/random30_rel_e500/eval_full80_seed0/episodes.csv`의 `init_nut_yaw`와 일치하는지 확인한다.
  - RL env 설정(체크포인트 task 그대로).
  - Expected: summary.json 두 개. `env_success`는 full-range에서 40 근처여야 한다. 다르면 멈추고 원인을 본다.
- [ ] **Step 6: Commit.** `feat(data): collect policy-only rollouts with sim states and handle-grasp success`
- [ ] **Step 7: 보고.** 시연 30개 정책의 두 성공률을 보고한다. 이 값은 Task 4에서 시연 10/15/20 정책과 비교할 기준점이다. spec 기준은 RL env 설정에서 성공률 20~30%이고, 5% 미만은 쓰지 않는다.

### Task 4: 기준 정책 확정 (학습은 다른 세션)

시연 10/15/20개 상대 궤적 DP 학습은 다른 세션에서 진행 중이다(12/09). 이 플랜에서는 학습하지 않는다.

- [ ] **Step 1: 체크포인트 경로 받기.** 다른 세션의 결과(시연 10/15/20 체크포인트 경로)를 사용자에게서 받는다.
- [ ] **Step 2: 재집계.** 각 체크포인트를 Task 3 스크립트로, RL env 설정에서 80회(seed 0, `--no-obs`) 다시 센다. 다른 세션이 이미 손잡이 기준으로 쟀으면 그 값을 쓴다.
- [ ] **Step 3: 사용자 결정.** 성공률 20~30%인 것을 후보로 제시하고, 사용자가 기준 정책을 정한다. 정한 경로를 Global Constraints의 기준 정책 줄에 고쳐 쓴다.
- [ ] **Step 4: Commit.** `docs(stg): pin the RL base policy for the STG upper-bound experiment`

### Task 5: 정확한 상태 복원과 오라클 정답 스텝 수

**Files:**
- Modify: `projects/square_assembly/src/square_assembly/runners/square_oracle.py` (복원 함수 추가)
- Create: `projects/square_assembly/src/square_assembly/scripts/oracle_steps_to_go.py`
- Test: `projects/square_assembly/tests/test_oracle_restore.py`

**Interfaces:**
- Produces:
  - `restore_exact(env, state: np.ndarray, actions: np.ndarray | None) -> dict`(obs). `scratch/oracle_smooth/classify.py`의 `restore()`를 옮긴다. 내용은 다음과 같다.
    - `reset_to` 뒤 warmstart, ctrl, act를 0으로 만든다.
    - 그리퍼 `current_action`을 `actions[:, -1]`로 다시 적분한다.
    - 컨트롤러를 `update(force=True)`하고 `reset_goal`한다.
  - CLI `oracle_steps_to_go.py --selection SEL.json --out OUT.json [--repeat R]`. SEL 항목은 `{"file", "demo", "t", "phase", "role"}`이다.
    - 상태마다 `restore_exact(fresh_env, states[t], actions[:t])`를 하고, `np.random.seed(0)`을 건 뒤, 오라클(`_KW`)을 최대 900스텝 돌린다.
    - 출력은 항목마다 `{..., "steps": int|None, "ok": bool, "excluded": "infeasible"|"glitch"|None, "last_grasp"}`다. `ok`는 env 성공이면서 손잡이로 끝났다는 뜻이다.
    - `--repeat R`이면 `steps_runs: list`도 쓴다.
  - 상태마다 새 env를 만드는 방식은 `scratch/oracle_smooth/eval_v2.py`의 `fresh()`를 따른다. 이전 env는 `close` 후 gc한다. 렌더러 없는 env(rgb_keys=[])를 쓴다.

- [ ] **Step 1: 실패하는 테스트 작성.** `test_restore_keeps_held_nut`(sim 사용)을 쓴다.
  - 기록된 시연 하나에서 너트를 쥔 프레임 t를 고른다. 첫 `grasp_part == "handle"`인 프레임 +5.
  - `restore_exact`를 하고 그리퍼 닫기 명령으로 10스텝 돌린다.
  - 확인할 것: `grasp_part(raw) == "handle"`이고, 복원 직후 `sim.get_state().flatten()`과 `states[t]`의 최대 차가 1e-6 미만이다.
- [ ] **Step 2: 실패 확인**(함수 없음).
- [ ] **Step 3: 구현**(위 Interfaces 그대로).
- [ ] **Step 4: 테스트 통과 확인.**
- [ ] **Step 5: Commit.** `feat(oracle): restore saved sim states exactly and measure oracle steps-to-go from them`

### Task 6: 채점용 상태 고르기와 정답 만들기

**Files:**
- Create: `projects/square_assembly/src/square_assembly/scripts/select_stg_states.py`
- Test: `projects/square_assembly/tests/test_select_stg_states.py`

**Interfaces:**
- Produces:
  - `phase_of(state: np.ndarray) -> str`: `"table" | "lifted" | "at_peg"`, Global Constraints의 정의를 따른다.
  - `select(episodes: dict[str, np.ndarray(states)], per_phase: int, max_per_episode: int, rng) -> list[(demo, t, phase)]`: t ≥ 20, 성공 프레임 이후는 제외한다. 단계마다 per_phase개를 뽑고, 에피소드당 max_per_episode개를 넘기지 않는다.
  - CLI `--rollouts R.hdf5 --demos data/square_quest_random30.hdf5 --per-phase 100 --max-per-episode 3 --n-demo-starts 30 --seed 0 --out SEL.json`. demo 시작은 `role: "demo_start"`, t = 0이다.

- [ ] **Step 1: 실패하는 테스트 작성.**
  - `test_phase_of`: z 0.83 → table, (0.0, 0.0, 0.95) → lifted, (0.23, 0.10, 0.90) → at_peg.
  - `test_select_caps_per_episode`: 에피소드 2개가 모두 at_peg 프레임 100개를 가질 때 `per_phase=10, max_per_episode=3`이면 at_peg 결과가 6개다.
- [ ] **Step 2: 실패 확인.** **Step 3: 구현.** **Step 4: 통과 확인.**
- [ ] **Step 5: 1단계 롤아웃 수집.** Task 3 스크립트로 기준 정책을 200 에피소드, seed 1000, 이미지 포함으로 돌린다. 출력은 `outputs/stg_upper_bound_20261209/rollouts.hdf5`다. 평가 시드 0~79와 겹치지 않는다.
- [ ] **Step 6: 상태 고르기.** `--out outputs/stg_upper_bound_20261209/selection.json`. 단계별 개수와 에피소드 수를 보고한다. at_peg가 100개 미만이면 그대로 쓰고 개수를 보고한다.
- [ ] **Step 7: 결정성 확인.** 단계별 7개, 모두 21개를 `--repeat 2`로 돌린다. 두 run의 steps가 모두 같으면 결정적이므로 이후 1회만 돌린다. 하나라도 다르면 이후 `--repeat 4`로 돌리고 평균을 정답으로 쓴다(spec K=4).
- [ ] **Step 8: 정답 생성.** `selection.json` 전체로 `oracle_steps_to_go.py`를 돌려 `oracle_labels.json`을 만든다. 오래 걸리면 shard로 나눠 백그라운드로 돌린다.
- [ ] **Step 9: 속도 비율 보고.** demo_start 항목에서 `median(오라클 steps)`와 `median(시연 길이)`를 비교한다. 기존 측정은 195 대 206이다.
- [ ] **Step 10: Commit.** `feat(stg): select phase-stratified rollout states for oracle-labelled STG scoring`

### Task 7: 상태 STG 예측기와 보상 래퍼

**Files:**
- Modify: `projects/square_assembly/src/square_assembly/policies/diffusion/rv_stg_reward.py` (`StateStgReward` 추가)
- Modify: `projects/square_assembly/src/square_assembly/policies/diffusion/vip_stg_reward.py` (`load_stg_reward`에 `kind == "rv_state"` 분기)
- Create: `projects/square_assembly/src/square_assembly/scripts/train_state_stg.py`
- Modify: `projects/square_assembly/src/square_assembly/scripts/train_si.py` (`collect_episode_si`에서 `hasattr(dstg_reward, "bind_env")`이면 에피소드 시작 때 `bind_env(env)`)
- Test: `projects/square_assembly/tests/test_state_stg_reward.py`

**Interfaces:**
- Produces:
  - 16차원 특징 `state_feat(lowdim9: np.ndarray, sim_state: np.ndarray) -> np.ndarray`.
    - lowdim9는 `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`를 이 순서로 이은 것이다. 캐시 `lowdim`과 같은 순서다.
    - 여기에 `sim_state[10:17]`(너트 pos + quat)를 붙인다.
  - `StateStgReward(ckpt_path, normalizer=None, device="cpu", **_)`
    - 메서드는 `reset()`, `bind_env(env)`, `observe(obs_raw)`, `observe_arrays(lowdim9, sim_state)`, `d(obs=None) -> Tensor(1,)`, `dist() -> Tensor(num_bins,)`.
    - `observe`는 `observe_arrays`를 부르기만 한다. 오프라인 채점에서는 저장된 배열로 `observe_arrays`를 직접 부른다.
    - observe는 `env.env.sim.get_state().flatten()`을 그 시점에 읽는다.
    - 헤드는 `RvMlpHead`를 재사용하고 offsets 규칙은 `RvStgReward`와 같다.
    - `RvStgReward`에도 같은 `dist()`를 추가한다(S2용).
  - 체크포인트 키: `kind="rv_state", K=8, W=96, num_bins=522, hidden=256, offsets, mu, sd, state, train_cache, seed, note`.
  - CLI `train_state_stg.py --train-cache outputs/stg_rollout_scaling_20261120/caches/random30_train_delay.vip.h5 --seed S --out DIR`.
    - 캐시의 `lowdim`과, attrs `source`/`source_name`이 가리키는 원본 HDF5의 `states[:, 10:17]`로 특징을 만든다. 길이가 다르면 assert로 멈춘다.
    - 학습은 `scratch/rynn/rynn_stg.py`의 rmlpK와 같다(`# From: scratch/rynn/rynn_stg.py` 주석).
      - MLPK, 절대 CE + 상대 CE(가중치 1). 라벨은 `success_tail_start(modes, first=True)` 이후 프레임에 `min(L-1-u, 521)`.
      - 샘플링: 현재 + 과거 W 안 K−1개, 절반은 시간순, 절반은 섞기.
      - run3 설정: lr 1e-4, batch 64, wd 1e-6, 4000 steps, cosine.

- [ ] **Step 1: 실패하는 테스트 작성.**
  - `test_state_feat_order`: lowdim 9개 값과 sim_state[10:17]이 정확히 그 순서로 이어지는지 확인한다.
  - `test_state_reward_matches_offline`: 무작위 가중치 체크포인트를 저장하고, 가짜 env(sim state를 시퀀스로 돌려줌)에 observe를 T=20번 한다. 래퍼 d와 같은 특징 행렬로 직접 계산한 d의 최대 차가 1e-4 미만이다.
  - `test_load_dispatch_rv_state`: `load_stg_reward`가 `StateStgReward`를 돌려준다.
- [ ] **Step 2: 실패 확인.** **Step 3: 구현.** **Step 4: 통과 확인.**
- [ ] **Step 5: 5시드 학습.** 시드 0~4, `outputs/stg_upper_bound_20261209/state_stg_s{S}/predictor.pt`. 수 분짜리라 W&B는 생략해도 된다고 사용자에게 알린다.
- [ ] **Step 6: 래퍼 검증.** 실제 env로 기준 정책 1 에피소드를 돌린다. 이때 래퍼 d와, 같은 에피소드의 저장 states와 lowdim으로 오프라인 계산한 d의 최대 차를 보고한다(rmlp8 때 0.07).
- [ ] **Step 7: Commit.** `feat(stg): add a privileged-state STG predictor with the rmlp8 recipe and its reward wrapper`

### Task 8: S1/S2/S3 채점과 1단계 판정

**Files:**
- Create: `projects/square_assembly/src/square_assembly/scripts/score_stg_upper_bound.py`
- Test: `projects/square_assembly/tests/test_score_stg_upper_bound.py`

**Interfaces:**
- Consumes: `load_stg_reward`(rmlp8: `outputs/stg_rv_20261124/rmlp8_s0/predictor.pt`, 상태 STG 5시드)와 `reset/observe/observe_arrays/d/dist`. 상태 STG는 저장된 lowdim과 states로 `observe_arrays`를 부르고, rmlp8은 저장된 obs 이미지로 `observe`를 부른다. mlp2는 spec의 "기록용" 비교이고 rv_mlp 형식으로 내보낸 체크포인트가 없어서 빼고, 보고서에 그렇게 적는다.
- Produces:
  - `crps_discrete(p: np.ndarray(num_bins), y: float) -> float`: `sum_k (F(k) - 1[k >= y])^2`
  - `nll_discrete(p, y) -> float`: `-log(max(p[round(y)], 1e-12))`, y는 bin 범위로 자른다
  - `discounted_success_return(n_decisions_left: np.ndarray, success: bool, gamma=0.999) -> np.ndarray`
  - `explained_variance(pred, target) -> float`: `1 - var(target - pred) / var(target)`
  - `episode_bootstrap(values_by_episode: dict, stat_fn, n=2000, seed=0) -> (lo, hi)`
  - CLI `--rollouts R.hdf5 --labels oracle_labels.json --predictors NAME=PATH ... --out score.json`. 지표 정의는 다음과 같다.
    - S1: 고른 상태에서 d와 오라클 steps의 Spearman ρ. 제외 상태는 빼고 개수를 함께 보고한다.
    - S2: 배율 c = median(demo_start 시연 길이 / 오라클 steps). y = c·steps에 대해 CRPS와 NLL의 평균을 낸다.
    - S3: 롤아웃 200개의 결정 경계 프레임(8스텝마다)마다 Φ = 0.999^(d/8)를 계산한다. G = 0.999^(남은 결정 수)·1[손잡이 성공]과 비교해 Spearman과 EV를 낸다.
    - 셋 다 전체와 단계별로 내고, 에피소드 단위 bootstrap 95% 구간을 붙인다.

- [ ] **Step 1: 실패하는 테스트 작성.**
  - `test_crps_point_mass_zero`: p가 y에 점질량이면 0이다.
  - `test_crps_shifted`: 점질량이 y+3이면 3이다.
  - `test_nll_clip`
  - `test_discounted_return_failure_zero`: 실패면 모두 0이다.
  - `test_explained_variance_perfect`: pred가 target과 같으면 1이다.
  - `test_bootstrap_resamples_episodes`: 에피소드 2개, 각 값이 상수 0과 1이면 구간이 [0, 1] 안에 있고 n=2000에서 lo < 0.5 < hi다.
- [ ] **Step 2: 실패 확인.** **Step 3: 구현.** **Step 4: 통과 확인.**
- [ ] **Step 5: 채점 실행.** rmlp8과 상태 STG 5시드를 채점한다. S1 중앙값 시드를 "상태 STG 대표"로 정해 score.json에 기록한다.
- [ ] **Step 6: 판정과 보고(멈춤 지점).** spec 1단계 판정을 그대로 적용한다. 상태 STG 대표 시드가 S1과 S3 *둘 다*에서 rmlp8보다 높고 bootstrap 구간이 겹치지 않아야 통과다.
  - 결과 표(전체와 단계별)와 판정을 `experiments/2026-12-09_stg-upper-bound-stage1.md`에 쓰고 사용자에게 보고한다.
  - 통과하지 못하면 여기서 멈춘다. 오라클 라벨로 학습하는 안은 사용자와 다시 정한다.
- [ ] **Step 7: Commit.** `feat(stg): score STG predictors against oracle steps-to-go and realized policy returns`

---

**아래 Task 9~11은 Task 8 판정을 통과하고 사용자가 RL 진행을 승인한 뒤에만 한다.**

### Task 9: 정식 PBRS 보상과 크리틱 없는 어드밴티지

**Files:**
- Modify: `projects/square_assembly/src/square_assembly/scripts/train_si.py`
- Modify: train_si Hydra 설정(`reward_form`, `pbrs_kappa`, `use_critic` 기본값 추가. 기존 동작은 `reward_form=si_efm use_critic=true`)
- Test: `projects/square_assembly/tests/test_si_pbrs.py`

**Interfaces:**
- Produces:
  - `pbrs_decision_rewards(d_bounds: np.ndarray, env_success: bool, gamma: float, kappa: float) -> np.ndarray`
    - d_bounds는 결정 경계의 d이고 길이는 결정 수 + 1이다.
    - `r_k = kappa * (gamma * Phi[k+1] - Phi[k])`, `Phi = -d`.
    - 성공이면 `Phi[-1] = 0`이고, timeout이면 `-d_T`를 그대로 둔다.
  - `collect_episode_si`는 `reward_form == "pbrs"`이면 `compute_decision_reward` 대신 이 함수를 쓰고, 그 뒤 기존 `add_terminal_reward(bonus=1)`로 희소 +1을 더한다.
  - `use_critic=false`면 다음과 같이 동작한다.
    - 크리틱을 만들지 않는다.
    - `_dppo_update`에서 values를 0 배열로 두고 `gae_lambda=1`을 강제해 어드밴티지를 MC 리턴으로 만든다.
    - 웜업 it를 0으로 강제하고, critic_step과 저장/resume을 건너뛴다.

- [ ] **Step 1: 실패하는 테스트 작성.**
  - `test_pbrs_success_terminal_zero`: d_bounds=[100, 60, 20], 성공, γ=0.999, κ=1/200 → `r = κ*[0.999*(-60)+100, 0.999*0+60]`.
  - `test_pbrs_timeout_keeps_last_potential`: 같은 d, 실패 → 마지막 항이 `κ*(0.999*(-20)+60)`.
  - `test_pbrs_telescopes`: 할인 합이 `κ*(γ^K Φ_K − Φ_0)`이다.
  - `test_no_critic_advantage_is_mc_return`: `use_critic=false`일 때 정규화 전 어드밴티지가 `compute_returns(rewards, gamma)`와 같다.
- [ ] **Step 2: 실패 확인.** **Step 3: 구현.** **Step 4: 통과 확인.**
- [ ] **Step 5: 조건별 1-it 스모크.** A/B/C/C+를 각각 `iters=1 eps_per_iter=2`로 돌려 죽지 않는지 확인한다. C의 로그에 크리틱 손실이 없어야 한다.
- [ ] **Step 6: Commit.** `feat(si): add a formal PBRS reward and a critic-free Monte Carlo advantage option to DPPO`

### Task 10: RL 런 12개

**Files:**
- Create: `experiments/stg_upper_bound_rl_20261209/run.sh` (조건 × 시드 인자로 run_ft.sh 설정을 띄운다)

공통 설정은 run_ft.sh 플래그에서 다음만 바꾼다.
- `POLICY`: 기준 정책
- `DSTG`: 상태 STG 대표 시드
- `ITERS=40 EPS=50 save_every=2 use_wandb=true`. save_every=2로 두는 건 웜업 직후인 it2 체크포인트가 필요해서다

조건별 설정:

| 조건 | 플래그 |
|---|---|
| A | `dense=false BONUS=1 GAMMA=0.999 use_critic=true n_critic_warmup_itr=2` |
| B | `reward_form=si_efm BONUS=0 GAMMA=0.9 use_critic=false n_critic_warmup_itr=0` |
| C | `reward_form=pbrs pbrs_kappa=0.005 BONUS=1 GAMMA=0.999 use_critic=false n_critic_warmup_itr=0` |
| C+ | C와 같고 `use_critic=true n_critic_warmup_itr=2` |

- [ ] **Step 1: 서버 배치 결정.** 캘린더를 확인하고 사용자와 서버를 정한다. 서버 `.env`에 W&B 키가 있는지 확인한다.
- [ ] **Step 2: run.sh 작성.** 각 조건의 1-it 드라이런 로그에서 플래그가 적용됐는지 확인한다.
- [ ] **Step 3: 12런 실행.** 띄울 때 설정과 이유를 보고한다. 런당 약 8시간이고 결과를 기다린다. 런을 도중에 바꾸거나 멈추지 않는다.
- [ ] **Step 4: Commit.** `chore(si): add launch script for the STG upper-bound RL conditions`

### Task 11: 평가와 3단계 판정

**Files:**
- Create: `projects/square_assembly/src/square_assembly/scripts/rl_curve_auc.py`
- Test: `projects/square_assembly/tests/test_rl_curve_auc.py`

**Interfaces:**
- Produces:
  - `total_episodes(it: int, eps_per_iter: int) -> int`: 웜업 it를 포함한 누적 에피소드 수다.
  - `curve_auc(xs: list[int], rates: list[float], x_max=2000) -> float`: 선형 보간한 사다리꼴 넓이를 x_max로 나눈다.
  - `first_reach(xs, rates, target) -> int | None`
  - CLI `--runs RUNS.json --out auc.json`. 조건 쌍 A–C, C–C+, C+–A, B–C의 시드 짝 차이 평균과 bootstrap(2000) 95% 구간을 낸다.

- [ ] **Step 1: 실패하는 테스트 작성.**
  - `test_auc_constant`: 모든 점이 0.3이면 0.3이다.
  - `test_auc_linear`: (0, 0)에서 (2000, 1)이면 0.5다.
  - `test_total_episodes_includes_warmup`: it=2, 50 ep/it면 100이다.
  - `test_first_reach_none`
- [ ] **Step 2: 실패 확인.** **Step 3: 구현.** **Step 4: 통과 확인.**
- [ ] **Step 5: 평가.** 각 런의 `_it{0,10,20,30,40}.pt`를 Task 3 스크립트로 100회씩 평가한다(`--no-obs`, seed 0). 웜업 조건(A, C+)은 웜업 직후인 it2 체크포인트도 평가한다. it 0은 기준 정책 1회 평가를 공유한다.
- [ ] **Step 6: 판정과 보고.** spec 3단계 판정을 그대로 적용해 `experiments/2026-12-09_stg-upper-bound-rl.md`에 쓰고 사용자에게 보고한다. 다음 방향은 사용자와 정한다.
- [ ] **Step 7: Commit.** `feat(si): compute episode-axis learning-curve AUC and paired seed differences for RL conditions`
