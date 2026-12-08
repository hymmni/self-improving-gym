r"""STG 예측기를 오라클 남은 스텝(S1·S2)과 정책 롤아웃의 실제 할인 리턴(S3)으로 채점한다 — STG 보상 상한 1단계(2026-12-09).

python -m square_assembly.scripts.score_stg_upper_bound --rollouts R.hdf5 --labels oracle_labels.json \
    --predictors rmlp8=P1.pt state_s0=P2.pt ... --out score.json [--max-episodes N] [--device cuda]

- S1: 고른 상태(role=rollout)에서 예측 기댓값 d와 오라클 steps의 Spearman ρ.
- S2: c = median(demo_start 시연 길이 / 오라클 steps), y = c·steps에 대한 예측 분포의 CRPS·NLL 평균(낮을수록 좋다).
- S3: 롤아웃 결정 경계(8스텝마다) 프레임의 Φ = 0.999^(d/8)와 G = 0.999^(남은 결정 수)·1[손잡이 성공]의 Spearman·EV.
- 셋 다 전체와 단계별(table/lifted/at_peg), 에피소드 단위 bootstrap(2000회) 95% 구간. demo_start는 S1·S2에 별도 그룹으로만 낸다.
- 라벨은 ok=True이고 excluded=None인 항목만 쓴다(steps_runs가 있으면 평균). 뺀 개수는 counts에 남긴다.
"""

import argparse
import json
import math
import os
from collections import defaultdict

import h5py
import numpy as np
from scipy.stats import spearmanr

from square_assembly.scripts.select_stg_states import PHASES, phase_of

GAMMA, CHUNK = 0.999, 8


def crps_discrete(p, y):
    """sum_k (F(k) - 1[k >= y])^2. p: bin 0..K-1의 확률."""
    k = np.arange(len(p))
    return float(np.sum((np.cumsum(p) - (k >= y)) ** 2))


def nll_discrete(p, y):
    """-log p[round(y)], y는 bin 범위로 자른다."""
    return float(-np.log(max(p[int(np.clip(round(y), 0, len(p) - 1))], 1e-12)))


def discounted_success_return(n_decisions_left, success, gamma=GAMMA):
    return gamma ** np.asarray(n_decisions_left, np.float64) * float(bool(success))


def explained_variance(pred, target):
    pred, target = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    return float(1 - np.var(target - pred) / np.var(target))


def episode_bootstrap(values_by_episode, stat_fn, n=2000, seed=0):
    """에피소드를 복원 추출해 값들을 이어 붙인 뒤 stat_fn -> 95% 구간 (lo, hi). 상수 표본 등 nan은 빼고 잰다."""
    vals = list(values_by_episode.values())
    rng = np.random.default_rng(seed)
    stats = [stat_fn(np.concatenate([vals[i] for i in rng.integers(len(vals), size=len(vals))])) for _ in range(n)]
    lo, hi = np.nanpercentile(np.asarray(stats, np.float64), [2.5, 97.5])
    return float(lo), float(hi)


def _spearman(xy):
    return float(spearmanr(xy[:, 0], xy[:, 1])[0]) if len(xy) > 2 else float("nan")


def _ev(xy):
    return explained_variance(xy[:, 0], xy[:, 1]) if len(xy) > 2 else float("nan")


def _metric(by_ep, fn):
    """by_ep: {episode: (m, 2) 배열}. 값·95% 구간·표본 수."""
    by_ep = {k: v for k, v in by_ep.items() if len(v)}
    if not by_ep:
        return {"value": None, "ci95": None, "n": 0, "episodes": 0}
    allv = np.concatenate(list(by_ep.values()))
    v = fn(allv)
    ci = episode_bootstrap(by_ep, fn) if len(by_ep) > 1 else (float("nan"), float("nan"))
    return {"value": None if np.isnan(v) else v, "ci95": [None if np.isnan(c) else c for c in ci],
            "n": int(len(allv)), "episodes": len(by_ep)}


def episode_dists(w, g, ts):
    """에피소드 g를 0번 프레임부터 래퍼에 넣고 ts의 각 시점에서 남은 스텝 분포 {t: (num_bins,)}."""
    from square_assembly.policies.diffusion.rv_stg_reward import LOWDIM_KEYS

    ts, n = set(ts), max(ts) + 1
    obs, out = g["obs"], {}
    w.reset()
    if hasattr(w, "observe_arrays"):   # 상태 STG: 저장된 lowdim 9 + sim 상태
        low = np.concatenate([obs[k][:n] for k in LOWDIM_KEYS], -1)
        st = g["states"][:n]
        for i in range(n):
            w.observe_arrays(low[i], st[i])
            if i in ts:
                out[i] = w.dist().cpu().numpy()
        return out
    imgs = {k: obs[k][:n] for k in w.rgb_keys}   # 이미지 STG: 저장된 uint8 HWC
    for i in range(n):
        w.observe({k: imgs[k][i] for k in imgs})
    # ponytail: RvStgReward 내부(_encode/_frames)를 직접 쓴다 — 프레임을 한 번에 인코딩해 프레임별 dist 호출을 피한다.
    w._encode(list(range(n)))
    frames = w._frames
    for t in sorted(ts):
        w._frames = frames[: t + 1]
        out[t] = w.dist().cpu().numpy()
    w._frames = frames
    return out


def _demo_idx(demo):
    return int(demo.split("_")[-1])


def load_labels(path, max_episodes=None):
    """쓸 수 있는 라벨 항목(steps는 실수)과 개수 집계."""
    items = json.load(open(path))
    if max_episodes is not None:
        items = [i for i in items if _demo_idx(i["demo"]) < max_episodes]
    counts = {"total": len(items), "excluded": defaultdict(int), "failed": 0, "used": 0}
    used = []
    for it in items:
        if it.get("excluded"):
            counts["excluded"][it["excluded"]] += 1
        elif not it.get("ok") or it.get("steps") is None:
            counts["failed"] += 1
        else:
            runs = it.get("steps_runs")
            used.append(dict(it, y=float(np.mean(runs)) if runs else float(it["steps"])))
    counts["used"], counts["excluded"] = len(used), dict(counts["excluded"])
    return used, counts


def score(rollouts, labels, predictors, device="cpu", max_episodes=None):
    from square_assembly.policies.diffusion.vip_stg_reward import load_stg_reward

    items, counts = load_labels(labels, max_episodes)
    demo_starts = [i for i in items if i["role"] == "demo_start"]
    lens = {}
    for it in demo_starts:
        with h5py.File(it["file"]) as h:
            lens[(it["file"], it["demo"])] = len(h["data"][it["demo"]]["actions"])
    c = float(np.median([lens[(i["file"], i["demo"])] / i["y"] for i in demo_starts])) if demo_starts else 1.0

    # 에피소드별로 필요한 시점을 모은다 — 예측기마다 에피소드당 한 번만 재생한다.
    need = defaultdict(set)
    for it in items:
        need[(os.path.realpath(it["file"]), it["demo"])].add(int(it["t"]))
    rk = os.path.realpath(rollouts)
    s3_eps = {}
    with h5py.File(rollouts) as h:
        demos = sorted(h["data"], key=_demo_idx)
        if max_episodes is not None:
            demos = demos[:max_episodes]
        for dm in demos:
            g = h["data"][dm]
            L = int(g.attrs["length"])
            ts = np.arange(0, L, CHUNK)
            st = g["states"][:]
            s3_eps[dm] = dict(ts=ts, G=discounted_success_return(np.ceil((L - ts) / CHUNK), g.attrs["is_success"]),
                              phase=[phase_of(st[t]) for t in ts], success=bool(g.attrs["is_success"]))
            need[(rk, dm)].update(ts.tolist())

    out = {"meta": {"rollouts": rollouts, "labels": labels, "scale_c": c, "gamma": GAMMA, "chunk": CHUNK,
                    "label_counts": counts, "s3_episodes": len(s3_eps),
                    "s3_successes": sum(e["success"] for e in s3_eps.values())},
           "predictors": {}}
    for name, path in predictors.items():
        w = load_stg_reward(path, None, device=device)
        bins = np.arange(w.num_bins)
        dist = {}
        for (f, dm), ts in need.items():
            with h5py.File(f) as h:
                for t, p in episode_dists(w, h["data"][dm], sorted(ts)).items():
                    dist[(f, dm, t)] = p
        groups = ["all", *PHASES, "demo_start"]
        s1, crps, nll = ({gname: defaultdict(list) for gname in groups} for _ in range(3))
        for it in items:
            key = (os.path.realpath(it["file"]), it["demo"])
            p = dist[(*key, int(it["t"]))]
            gl = ["demo_start"] if it["role"] == "demo_start" else ["all", it["phase"]]
            for gname in gl:
                s1[gname][key].append((p @ bins, it["y"]))
                crps[gname][key].append((crps_discrete(p, c * it["y"]), 0.0))
                nll[gname][key].append((nll_discrete(p, c * it["y"]), 0.0))
        s3 = {gname: defaultdict(list) for gname in ["all", *PHASES]}
        for dm, e in s3_eps.items():
            for t, G, ph in zip(e["ts"], e["G"], e["phase"]):
                phi = GAMMA ** ((dist[(rk, dm, int(t))] @ bins) / CHUNK)
                s3["all"][dm].append((phi, G))
                s3[ph][dm].append((phi, G))
        arr = lambda d: {k: np.asarray(v, np.float64) for k, v in d.items()}
        mean0 = lambda xy: float(np.mean(xy[:, 0]))
        res = {}
        for gname in groups:
            r = {"S1": _metric(arr(s1[gname]), _spearman), "S2_crps": _metric(arr(crps[gname]), mean0),
                 "S2_nll": _metric(arr(nll[gname]), mean0)}
            if gname in s3:
                r.update(S3_spearman=_metric(arr(s3[gname]), _spearman), S3_ev=_metric(arr(s3[gname]), _ev))
            res[gname] = r
        out["predictors"][name] = {"path": path, **res}
        print(name, {k: v["value"] for k, v in res["all"].items()}, flush=True)
        del w
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--rollouts", required=True)
    a.add_argument("--labels", required=True)
    a.add_argument("--predictors", nargs="+", required=True, help="NAME=PATH ...")
    a.add_argument("--out", required=True)
    a.add_argument("--max-episodes", type=int, default=None, help="스모크용: demo 번호가 N 미만인 에피소드·라벨만")
    a.add_argument("--device", default="cuda")
    a = a.parse_args()
    preds = dict(s.split("=", 1) for s in a.predictors)
    res = score(a.rollouts, a.labels, preds, a.device, a.max_episodes)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
