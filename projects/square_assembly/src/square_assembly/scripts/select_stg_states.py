"""오라클 정답으로 STG를 채점할 상태를 단계(table/lifted/at_peg)별로 고른다.

python -m square_assembly.scripts.select_stg_states --rollouts R.hdf5 --demos D.hdf5 --per-phase 100 \
    --max-per-episode 3 --n-demo-starts 30 --seed 0 --out SEL.json
출력: oracle_steps_to_go.py가 읽는 [{"file","demo","t","phase","role"}]. role = rollout | demo_start(t=0).
"""

import argparse
import json

import h5py
import numpy as np

PEG_XY = np.array([0.23, 0.10])
PHASES = ("table", "lifted", "at_peg")
MIN_T = 20  # 시작 직후 너트가 떨어지는 중이라 단계가 잘못 잡힌다


def phase_of(state):
    x, y, z = state[10:13]
    if z <= 0.85:
        return "table"
    return "at_peg" if np.hypot(x - PEG_XY[0], y - PEG_XY[1]) < 0.03 else "lifted"


def select(episodes, per_phase, max_per_episode, rng):
    """episodes: {demo: states(T,D)}. 단계마다 per_phase개, 에피소드당 max_per_episode개 이하. [(demo, t, phase)]."""
    cands = {p: [] for p in PHASES}
    for demo in sorted(episodes, key=lambda d: int(d.split("_")[-1])):
        for t in range(MIN_T, len(episodes[demo])):
            cands[phase_of(episodes[demo][t])].append((demo, t))
    # 성공 프레임 이후 제외는 수집기가 맡는다: collect_policy_rollouts는 성공 시점에서 에피소드를 끊는다.
    out, used = [], {}  # used: 에피소드당 개수, 모든 단계 합산
    for p in ("at_peg", "lifted", "table"):  # 드문 단계부터 채워 at_peg가 굶지 않게 한다
        c, n = cands[p], 0
        for i in rng.permutation(len(c)):
            demo, t = c[i]
            if used.get(demo, 0) < max_per_episode:
                used[demo] = used.get(demo, 0) + 1
                out.append((demo, t, p))
                n += 1
                if n == per_phase:
                    break
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--rollouts", required=True)
    a.add_argument("--demos", required=True)
    a.add_argument("--per-phase", type=int, default=100)
    a.add_argument("--max-per-episode", type=int, default=3)
    a.add_argument("--n-demo-starts", type=int, default=30)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", required=True)
    a = a.parse_args()
    rng = np.random.default_rng(a.seed)
    with h5py.File(a.rollouts) as h:
        eps = {k: h["data"][k]["states"][:] for k in h["data"]}
    items = [dict(file=a.rollouts, demo=d, t=int(t), phase=p, role="rollout") for d, t, p in select(eps, a.per_phase, a.max_per_episode, rng)]
    with h5py.File(a.demos) as h:
        keys = sorted(h["data"], key=lambda d: int(d.split("_")[-1]))
        for k in keys[: a.n_demo_starts]:
            items.append(dict(file=a.demos, demo=k, t=0, phase=phase_of(h["data"][k]["states"][0]), role="demo_start"))
    json.dump(items, open(a.out, "w"), indent=1)
    for p in PHASES:
        r = [i for i in items if i["role"] == "rollout" and i["phase"] == p]
        print(p, len(r), "episodes", len({i["demo"] for i in r}))
    print("demo_start", len(items) - sum(i["role"] == "rollout" for i in items))


if __name__ == "__main__":
    main()
