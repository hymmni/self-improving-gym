r"""특권 상태(손끝 lowdim 9 + 너트 pos·quat 7 = 16차원) 단독 STG 예측기 — rmlp8 학습법 그대로, 입력만 상태.

STG 보상 상한 실험(2026-12-09): 이미지 대신 정답에 가까운 상태를 넣었을 때 RL이 얼마나 빨라지는지의 상한.
특징: 캐시 `lowdim`(robot0_eef_pos·eef_quat·gripper_qpos) + 원본 HDF5(attrs source/source_name) `states[:, 10:17]`.
학습: scratch/rynn/rynn_stg.py rmlpK의 run3(lr 1e-4, batch 64, wd 1e-6, 4000 steps, cosine, K=8, W=96, 상대 가중치 1).
출력 체크포인트는 rv_stg_reward.StateStgReward가 읽는다(kind="rv_state").
`--feat vip`면 같은 학습법으로 입력만 캐시의 VIP 이미지 특징(rmlp8)으로 바꾼다 — RvStgReward가 읽는 kind="rv_mlp"
(scratch/rynn/export_rv.py와 같은 키). 두 예측기를 같은 코드로 학습해 입력 말고는 다른 게 없게 한다.

    /opt/venvs/torch/bin/python -m square_assembly.scripts.train_state_stg \
        --train-cache outputs/stg_rollout_scaling_20261120/caches/random30_train_delay.vip.h5 --seed 0 --out DIR
"""

import argparse
import json
import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from square_assembly.datasets.stg_labels import success_tail_start
from square_assembly.policies.diffusion.rv_stg_reward import RvMlpHead, state_feat

NB, K, W, HIDDEN = 522, 8, 96, 256


def load_feats(cache_path, feat="state"):
    """캐시 에피소드마다 (특징 (T,D), action_mode (T,)). state: 16차원(캐시와 원본 길이가 다르면 멈춘다), vip: 캐시 feat."""
    out, raw = {}, {}
    with h5py.File(cache_path, "r") as f:
        for n, g in f["data"].items():
            if feat == "vip":
                out[n] = (g["feat"][()].astype(np.float32), g["action_mode"][()])
                continue
            src = str(g.attrs["source"])
            if src not in raw:
                raw[src] = h5py.File(src, "r")
            states = raw[src]["data"][str(g.attrs["source_name"])]["states"][()]
            low = g["lowdim"][()]
            assert len(states) == len(low) == len(g["action_mode"]), f"{n}: 길이 불일치 {len(states)} vs {len(low)}"
            out[n] = (state_feat(low, states).astype(np.float32), g["action_mode"][()])
    for h in raw.values():
        h.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train-cache", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--feat", choices=["state", "vip"], default="state")
    ap.add_argument("--wandb-name", default=None, help="주면 W&B(project square_assembly)에 손실을 남긴다")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    steps, batch_size, lr, wd, rel_weight = 4000, 64, 1e-4, 1e-6, 1.0   # run3 설정
    dev = torch.device(a.device)

    # From: scratch/rynn/rynn_stg.py (시드·데이터 준비·라벨 대상)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tr = load_feats(a.train_cache, a.feat)
    run = None
    if a.wandb_name:
        import wandb

        run = wandb.init(project="square_assembly", name=a.wandb_name, config={
            "feat": a.feat, "train_cache": a.train_cache, "seed": a.seed, "steps": steps, "batch": batch_size,
            "lr": lr, "wd": wd, "rel_weight": rel_weight, "K": K, "W": W, "num_bins": NB, "hidden": HIDDEN})
    names = sorted(tr, key=lambda n: int(n.split("_")[1]))
    allf = np.concatenate([tr[n][0] for n in names])
    mu, sd = allf.mean(0), allf.std(0) + 1e-6
    FE = [torch.tensor((tr[n][0] - mu) / sd, device=dev) for n in names]
    L = [len(tr[n][0]) for n in names]; S = [success_tail_start(tr[n][1], first=True) for n in names]
    targets = np.array([(i, t) for i in range(len(names)) for t in range(S[i], L[i])])
    print(f"학습 에피소드 {len(names)}, 라벨 프레임 {len(targets)}", flush=True)

    def batch(B):
        # From: scratch/rynn/rynn_stg.py batch() (rv 경로만)
        idx = targets[rng.integers(len(targets), size=B)]
        times = np.zeros((B, K), int); epi = idx[:, 0]
        for b, (i, t) in enumerate(idx):
            off = rng.choice(np.arange(1, W + 1), K - 1, replace=False)
            tt = np.sort(np.r_[np.maximum(t - off, 0), t])
            times[b] = tt if rng.random() < 0.5 else rng.permutation(tt)   # 절반은 시간순, 절반은 섞기
        lab = np.array([[min(L[i] - 1 - u, NB - 1) if u >= S[i] else -100 for u in row] for i, row in zip(epi, times)])
        x = torch.stack([FE[i][torch.tensor(row, device=dev)] for i, row in zip(epi, times)])
        dt = np.clip(times[:, 1:] - times[:, :-1], -W, W) + W
        both = (lab[:, 1:] >= 0) & (lab[:, :-1] >= 0)
        return x, torch.tensor(lab, device=dev), torch.tensor(np.where(both, dt, -100), device=dev)

    # From: scratch/rynn/rynn_stg.py MLPK + 학습 루프 — RvMlpHead가 같은 구조(body → abs, rel)
    model = RvMlpHead(allf.shape[1], K, NB, W, hidden=HIDDEN).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    recent = []
    for step in range(steps):
        model.train(); x, lab, rel = batch(batch_size)
        h = model.body(x.flatten(1))
        la, lr_ = model.abs(h).view(-1, K, NB), model.rel(h).view(-1, K - 1, 2 * W + 1)
        loss = F.cross_entropy(la.reshape(-1, NB), lab.reshape(-1), ignore_index=-100)
        if (rel >= 0).any():
            loss = loss + rel_weight * F.cross_entropy(lr_.reshape(-1, 2 * W + 1), rel.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        recent = (recent + [loss.item()])[-100:]
        if run is not None and step % 50 == 0:
            run.log({"loss": loss.item(), "loss_avg100": float(np.mean(recent)), "lr": sched.get_last_lr()[0]}, step=step)
        if step % 1000 == 0 or step == steps - 1:
            print(f"step {step} loss {loss.item():.3f} (최근 100 평균 {np.mean(recent):.3f})", flush=True)

    ck = {"kind": "rv_state" if a.feat == "state" else "rv_mlp", "K": K, "W": W, "num_bins": NB, "hidden": HIDDEN,
          "offsets": [int(o) for o in np.round(np.linspace(W, 0, K))],   # 추론 맥락: 현재 + [W..0] 고른 간격(rynn_stg.offsets)
          "mu": mu.astype(np.float32), "sd": sd.astype(np.float32), "state": {k: v.cpu() for k, v in model.state_dict().items()},
          "train_cache": a.train_cache, "seed": a.seed,
          "note": "train_state_stg.py: rmlp8 run3(lr 1e-4, batch 64, wd 1e-6, 4000 steps), 첫 개입 이후 성공 구간 라벨, "
                  + ("입력 lowdim9 + 너트 states[10:17]" if a.feat == "state" else "입력 VIP 이미지 특징만")}
    if a.feat == "vip":   # RvStgReward가 이미지를 같은 전처리로 인코딩하게(export_rv.py와 같은 키)
        with h5py.File(a.train_cache, "r") as f:
            meta = json.loads(f.attrs["meta"])
        ck.update(rgb_keys=list(meta["rgb_keys"]), crop=int(meta["crop"]), size=int(meta["size"]))
    torch.save(ck, os.path.join(a.out, "predictor.pt"))
    print(f"저장 {a.out}/predictor.pt | 마지막 100스텝 평균 손실 {np.mean(recent):.4f}", flush=True)
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
