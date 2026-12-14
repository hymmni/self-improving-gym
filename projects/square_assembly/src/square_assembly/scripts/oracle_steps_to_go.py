"""저장된 상태마다 오라클을 돌려 정답 남은 스텝 수(steps-to-go)를 잰다.

python -m square_assembly.scripts.oracle_steps_to_go --selection SEL.json --out OUT.json [--repeat R] [--shard i/n]
SEL 항목: {"file", "demo", "t", "phase", "role"}. 출력 항목: 입력 + steps(성공까지 스텝 수, 실패면 None)·ok(env 성공이면서
마지막 파지가 손잡이)·excluded("infeasible"|"glitch"|None)·last_grasp, --repeat면 steps_runs.
scratch/oracle_smooth/eval_v2.py fresh()/run2()에서 옮김(2026-12-04): 상태마다 새 env + np.random.seed(0).
"""

import argparse
import gc
import json
import os

import h5py
import numpy as np

MAX_STEPS = 900


def oracle_task(ckpt):
    """체크포인트의 task config를 오라클용으로 — 렌더러 없음, 7차원 OSC delta를 그대로 받는 env."""
    from omegaconf import OmegaConf

    from square_assembly.utils.checkpoints import load_run_config

    task = load_run_config(ckpt).task
    OmegaConf.set_struct(task, False)
    # rgb_keys가 있으면(빈 목록이어도) 이미지 env 경로라 오프스크린 GL을 만든다 — GPU가 찬 상태에서 EGL 세그폴트(12/09).
    # 키를 지워 low-dim env(렌더러 없음, 액션 래퍼 없음)로 만든다. eval_v2는 rgb_keys=[]였다
    task.obs_keys = list(task.lowdim_keys)
    for k in ("rgb_keys", "camera_names", "relative_action", "abs_rot6d_action"):  # 오라클은 delta 7차원 — AbsRot6d 래퍼 금지
        task.pop(k, None)
    return task


def make_oracle_env(task):
    from square_assembly.utils.task_utils import make_eval_env

    return make_eval_env(task)


def run_oracle(env, state, actions, kw=None):
    from square_assembly.runners.square_oracle import SquareAssemblyOracle, restore_exact
    from square_assembly.scripts.branch_rollout import grasp_part
    from square_assembly.scripts.collect_oracle_demos import _KW

    np.random.seed(0)  # 스텝 안에서 전역 난수를 쓴다
    obs = restore_exact(env, state, actions)
    orc = SquareAssemblyOracle(env, **{**_KW, **(kw or {})})
    orc.reset()
    # 넘겨받을 때 이미 쥐고 있던 부위부터 센다 — 손잡이를 쥔 정책을 이어받아 놓기만 해 성공하면 오라클은 한 번도 안 쥐어
    # 손잡이 성공이 실패로 셌다(실패 상태 13/90, 2026-12-14)
    last = grasp_part(env.env)
    for t in range(MAX_STEPS):
        obs, *_ = env.step(orc(t, obs))
        last = grasp_part(env.env) or last
        for flag in ("infeasible", "glitch"):
            if getattr(orc, flag, False):
                return dict(steps=None, ok=False, excluded=flag, last_grasp=last)
        if env.is_success()["task"]:
            return dict(steps=t + 1, ok=last == "handle", excluded=None, last_grasp=last)
    return dict(steps=None, ok=False, excluded=None, last_grasp=last)


def _dump(path, out):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selection", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--shard", default="0/1", help="i/n: n개마다 i번째만")
    p.add_argument("--task-from", default="outputs/square_quest_20261204/random30_rel_e500/policy_epoch500.pt",
                   help="파일 attrs에 ckpt가 없을 때 쓸 task config")
    p.add_argument("--task", default=None, help="모든 상태에 이 체크포인트의 task config(제어기)를 쓴다 — 파일 attrs의 ckpt 무시")
    p.add_argument("--oracle-kw", default="{}", help="_KW에 덮어쓸 오라클 인자(JSON) — 변형 비교용")
    args = p.parse_args()
    i, n = map(int, args.shard.split("/"))
    items = json.load(open(args.selection))[i::n]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    tasks, env, out = {}, None, []
    kw = json.loads(args.oracle_kw)

    def fresh(task):
        nonlocal env
        if env is not None:
            env.env.close()  # 안 닫으면 상태마다 쌓여 메모리 부족으로 죽었다(2026-12-04)
            env = None
            gc.collect()
        env = make_oracle_env(task)
        return env

    for k, it in enumerate(items):
        with h5py.File(it["file"]) as h:
            ckpt = args.task or str(h.attrs.get("ckpt", args.task_from))
            g = h["data"][it["demo"]]
            state, actions = g["states"][int(it["t"])], g["actions"][:int(it["t"])]
        if ckpt not in tasks:
            tasks[ckpt] = oracle_task(ckpt)
            if not out:  # 프로세스 첫 롤아웃은 결과가 1~2스텝 달랐다 — env만 버리면 부족해 한 번 돌려 버린다(12/09)
                run_oracle(fresh(tasks[ckpt]), state, actions, kw)
        runs = [run_oracle(fresh(tasks[ckpt]), state, actions, kw) for _ in range(args.repeat)]
        r = dict(it, **runs[0])
        if args.repeat > 1:
            r["steps_runs"] = [x["steps"] for x in runs]
        out.append(r)
        print(k, it["demo"], it["t"], r["steps"], r["ok"], r["excluded"], r.get("steps_runs"), flush=True)
        if (k + 1) % 10 == 0:
            _dump(args.out, out)
    _dump(args.out, out)
    print(f"ok {sum(r['ok'] for r in out)} / {len(out)}, 제외 {sum(r['excluded'] is not None for r in out)}")


if __name__ == "__main__":
    main()
