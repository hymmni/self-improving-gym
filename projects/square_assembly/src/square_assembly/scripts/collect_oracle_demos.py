"""오라클 시연 자동 수집(2026-12-08): env 리셋 직후부터 SquareAssemblyOracle이 끝까지 수행한 에피소드를 사람 시연과 같은 형식으로 저장.

사람 시연(data/square_quest_random30.hdf5)과 같은 키·해상도(84, 카메라 2개)·delta 액션으로 쓴다 — 학습 쪽은 파일만 바꾸면 된다.
- 성공(env 판정 + 마지막 파지가 손잡이)만 demo_N으로 저장하고, 실패·불가·물리 엔진 끼임(glitch)은 버리고 새 초기 상태로 다시 돈다.
- 리셋 직후부터 그대로 저장한다(앞의 그리퍼 여는 정지 구간도 포함). 2026-12-08에 그 구간을 잘라 냈더니 시연이 모두
  다 열린 그리퍼(폭 0.077)에서 시작해, 리셋 상태(0.042)를 못 본 DP가 시작하자마자 그리퍼를 닫았다(전체 범위 DP 0/9).
- --live PATH면 스텝마다 현재 화면(agentview + 왼쪽 아래 wrist)을 PATH에 덮어쓴다 — scripts/live_view로 띄워 본다.

사용: python -m square_assembly.scripts.collect_oracle_demos --episodes 30 --out data/square_oracle30.hdf5
"""

import argparse
import json
import os

import h5py
import numpy as np

_KW = dict(profile=(0.008, 0.0006), blend=True, align_peg=True, keep_grasp=True, regrasp=True, plan_grasp=True)
_HANDLE, _BODY = ["SquareNut_g4"], [f"SquareNut_g{i}" for i in range(4)]


def write_live(path, obs, rgb_keys, text):
    """agentview를 4배로 키우고 wrist를 왼쪽 아래에 넣어 path에 원자적으로 덮어쓴다(보기용, 데이터와 무관)."""
    import cv2

    big = cv2.resize(obs[rgb_keys[0]], (336, 336), interpolation=cv2.INTER_NEAREST)
    big[-168:, :168] = cv2.resize(obs[rgb_keys[1]], (168, 168), interpolation=cv2.INTER_NEAREST)
    big = cv2.cvtColor(big, cv2.COLOR_RGB2BGR)
    cv2.putText(big, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    tmp = path + ".tmp.png"
    cv2.imwrite(tmp, big)
    os.replace(tmp, path)


def run_episode(env, max_steps, obs_keys, rgb_keys, live=None, tag=""):
    from square_assembly.runners.square_oracle import SquareAssemblyOracle
    from square_assembly.scripts.collect_square_scripted_intervention import _to_storage

    raw = env.env
    obs = env.reset()
    orc = SquareAssemblyOracle(env, **_KW)
    orc.reset()
    grip = raw.robots[0].gripper[raw.robots[0].arms[0]]
    obs_ep, states, actions, last = [], [], [], None
    for t in range(max_steps):
        obs_ep.append({k: _to_storage(k, obs[k], rgb_keys) for k in obs_keys})
        states.append(np.asarray(raw.sim.get_state().flatten()))
        if live:
            write_live(live, obs_ep[-1], rgb_keys, f"{tag} t={t} {orc.phase}")
        a = np.asarray(orc(t, obs), dtype=np.float64)
        actions.append(a)
        obs, *_ = env.step(a)
        last = "handle" if raw._check_grasp(grip, _HANDLE) else ("body" if raw._check_grasp(grip, _BODY) else last)
        if orc.infeasible or orc.glitch:
            return None, "infeasible" if orc.infeasible else "glitch"
        if env.is_success()["task"]:
            if last != "handle":
                return None, "not_by_handle"
            return (obs_ep, states, np.stack(actions)), "success"
    return None, f"timeout({orc.phase})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--out", default="data/square_oracle30.hdf5")
    ap.add_argument("--task-from", default="outputs/square_quest_20261117/random30_e500/policy_epoch500.pt",
                    help="이 체크포인트의 task 설정(env·카메라·obs 키)을 그대로 쓴다 — 사람 시연 정책과 같은 env")
    ap.add_argument("--max-steps", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ik-kp", type=float, default=None,
                    help="주면 팔 제어기를 관절 위치(이 kp) + IK(IKActionEnv, UMI 방식)로 바꾼다. 액션 형식은 그대로")
    ap.add_argument("--live", default=None, help="스텝마다 현재 화면 PNG를 덮어쓸 경로(보기용)")
    args = ap.parse_args()

    from square_assembly.scripts.collect_square_scripted_intervention import wait_for_renderer, write_episode
    from square_assembly.utils.checkpoints import load_run_config
    from square_assembly.utils.task_utils import make_eval_env, task_obs_keys

    if os.path.exists(args.out):
        raise FileExistsError(f"{args.out}가 이미 있다 — 다른 --out을 쓴다")
    task = load_run_config(args.task_from).task
    if args.ik_kp is not None:
        from omegaconf import OmegaConf

        from square_assembly.envs.robomimic.factory import ik_controller_config

        OmegaConf.set_struct(task, False)
        ek = OmegaConf.to_container(task.env_kwargs, resolve=True)
        ek["controller_configs"]["body_parts"]["right"] = ik_controller_config(args.ik_kp)
        task.env_kwargs = ek
    obs_keys, rgb_keys = task_obs_keys(task), list(task.rgb_keys)
    env = wait_for_renderer(lambda: make_eval_env(task), rgb_keys[0], 84)
    np.random.seed(args.seed)   # robosuite 초기 배치는 전역 난수를 쓴다
    tries, log = 0, []
    with h5py.File(args.out, "w") as f:
        grp = f.create_group("data")
        env_args = env.serialize()
        env_args["env_kwargs"].setdefault("control_freq", 20)   # robosuite 기본값 — 사람 시연 파일엔 적혀 있다
        grp.attrs["env_args"] = json.dumps(env_args, indent=4)
        total = 0
        while len(grp) < args.episodes:
            ep, why = run_episode(env, args.max_steps, obs_keys, rgb_keys, args.live, f"{os.path.basename(args.out)} try {tries + 1} saved {len(grp)}")
            tries += 1
            log.append(why)
            if ep is None:
                print(f"try {tries}: {why} — 버리고 다시", flush=True)
                continue
            obs_ep, states, actions = ep
            name = f"demo_{len(grp)}"
            g, rough = write_episode(grp, name, actions, np.ones(len(actions), dtype=np.int64), states, obs_ep,
                                     obs_keys, rgb_keys, rgb_keys[0], "oracle", env.env.sim.model.get_xml())
            if not all(2.0 < r < 15.0 for r in rough):   # 렌더 노이즈(collect_square_scripted_intervention과 같은 기준)
                del grp[name]
                print(f"try {tries}: 렌더 노이즈 — 버리고 다시", flush=True)
                continue
            g.attrs.update(is_success=True, source="oracle", oracle_kwargs=json.dumps(_KW))
            total += len(actions)
            grp.attrs["total"] = total
            f.flush()
            print(f"try {tries}: {name} {len(actions)}스텝", flush=True)
        grp.attrs["tries"] = json.dumps(log)
    print(f"완료: {args.episodes}개 / 시도 {tries} — 사유별 {dict(zip(*np.unique(log, return_counts=True)))}")


if __name__ == "__main__":
    main()
