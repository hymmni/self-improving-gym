r"""STG 보상 상한 실험(2026-12-09)의 예측기 학습 캐시 — 개입 에피소드 수를 바꿔 가며.

N=15 시연 15개 + 정책 단독 성공(지연 개입 파일에서 넘겨받지 않은 것) 전부 + 개입 k개. 개입 k개는 개입 에피소드를
seed 0으로 한 번 섞은 순서의 앞 k개라 k가 커지면 앞의 것을 포함한다(중첩).
출처별 VIP 캐시는 cache_vip_feats.py로 `{root}/caches/src/<hdf5 이름>.vip.h5`에 미리 굽는다.

    /opt/venvs/torch/bin/python -m square_assembly.scripts.stg_upper_bound_data --k 0 10 20 30 56
"""

import argparse

import h5py
import numpy as np

from square_assembly.datasets.labels import LABEL_INTV
from square_assembly.scripts.stg_scaling_data import assemble_cache, by_index, source_cache

DEMOS = "data/square_oracle15_full_ik.hdf5"
INTV = "data/square_oracle15_full_delay_intv_v2.hdf5"


def split_intv(path):
    """(개입 에피소드, 정책 단독 성공) 이름 — 성공 에피소드만."""
    intv, solo = [], []
    with h5py.File(path, "r") as f:
        for n in by_index(f["data"]):
            g = f["data"][n]
            if bool(g.attrs.get("is_success", True)):
                (intv if (np.asarray(g["action_mode"]) == LABEL_INTV).any() else solo).append(n)
    return intv, solo


def nested_subset(names, k, seed=0):
    return [names[i] for i in np.random.RandomState(seed).permutation(len(names))[:k]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="outputs/stg_upper_bound_20261209")
    ap.add_argument("--k", type=int, nargs="+", required=True)
    a = ap.parse_args()
    intv, solo = split_intv(INTV)
    with h5py.File(DEMOS, "r") as f:
        demos = by_index(f["data"])

    def ent(h, names, role):
        return [dict(cache=source_cache(a.root, h), hdf5=h, name=n, role=role) for n in names]

    for k in a.k:
        assert k <= len(intv), f"개입 에피소드는 {len(intv)}개뿐이다"
        out = f"{a.root}/caches/train_intv{k}.vip.h5"
        assemble_cache(out, ent(DEMOS, demos, "demo") + ent(INTV, nested_subset(intv, k), "intv") + ent(INTV, solo, "solo"))
        print(f"{out}: demos {len(demos)} intv {k} solo {len(solo)}", flush=True)


if __name__ == "__main__":
    main()
