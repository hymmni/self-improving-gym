"""RynnValue식 학습(불규칙 시점 K장·순서 섞기·절대+상대 손실)으로 만든 단독 STG 예측기를 보상으로 쓴다.

헤드 구조는 기존 단독 예측기와 같다(프레임 특징 이어 붙임 → 256 → 256). 출력층만 프레임별 남은 스텝(K × num_bins)과
이웃 프레임 시간 차((K−1) × (2W+1))로 넓다. 학습은 scratch/rynn/rynn_stg.py의 rmlpK(2026-11-24, 실험 로그 7절).

입력: 현재 프레임과 과거 W스텝 안 고정 간격(offsets, 시간순, 에피소드 시작 전이면 0번 프레임) K장의 VIP 특징.
특징은 카메라별 1024(cache_vip_feats와 같은 전처리: 84 → CenterCrop 76 → 224, float16 반올림)를 이어 붙이고 학습 때의
평균·표준편차로 표준화한다. 보상 d는 마지막(현재) 프레임 분포의 기댓값.

이력이 정책의 obs_horizon(2)보다 길어 train_si의 obs 배치로는 만들 수 없다. 그래서 collect_episode_si가 reset()과
observe(obs_raw)로 매 프레임을 알리고, d()는 받은 배치를 쓰지 않고 마지막으로 본 프레임을 기준으로 잰다.
"""

import numpy as np
import torch
import torch.nn as nn

from square_assembly.runners.rollout import _to_chw01


class RvMlpHead(nn.Module):
    def __init__(self, in_dim, K, num_bins, W, hidden=256):
        super().__init__()
        self.K, self.num_bins = K, num_bins
        self.body = nn.Sequential(nn.Linear(K * in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.abs = nn.Linear(hidden, K * num_bins)
        self.rel = nn.Linear(hidden, (K - 1) * (2 * W + 1))   # 학습 때만 쓰는 상대값 출력(보상엔 안 씀)

    def forward(self, x):
        """(B, K, D) -> 프레임별 남은 스텝 logits (B, K, num_bins)."""
        return self.abs(self.body(x.flatten(1))).view(x.shape[0], self.K, self.num_bins)


class RvStgReward:
    """DstgReward와 같은 d() 인터페이스 + reset()/observe(). termination=env 전용(성공 판정 threshold 없음)."""

    def __init__(self, ckpt_path, normalizer=None, device="cpu", encoder=None, **_):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.device = torch.device(device)
        self.K, self.W, self.num_bins = int(ck["K"]), int(ck["W"]), int(ck["num_bins"])
        self.offsets = [int(o) for o in ck["offsets"]]
        self.rgb_keys = list(ck["rgb_keys"])
        self.obs_keys, self.obs_horizon, self.threshold = list(self.rgb_keys), 2, None   # train_si의 보정 데이터셋 구성용
        self.crop, self.size = int(ck.get("crop", 76)), int(ck.get("size", 224))
        self.mu = torch.as_tensor(np.asarray(ck["mu"], np.float32), device=self.device)
        self.sd = torch.as_tensor(np.asarray(ck["sd"], np.float32), device=self.device)
        self.head = RvMlpHead(len(ck["mu"]), self.K, self.num_bins, self.W, hidden=int(ck.get("hidden", 256)))
        self.head.load_state_dict(ck["state"])
        self.head.to(self.device).eval().requires_grad_(False)
        if encoder is None:
            from square_assembly.scripts.cache_vip_feats import build_encoder
            encoder = build_encoder(pretrained=True, device=self.device)
        self.encoder = encoder.to(self.device).eval()
        self.bins = torch.arange(self.num_bins, dtype=torch.float32, device=self.device)
        self.reset()

    def reset(self):
        self._frames, self._cache = [], {}

    def observe(self, obs_raw):
        """env 관측 하나(이미지는 CHW 0~1 float 또는 HWC uint8) -> 이력에 uint8 HWC로 쌓는다."""
        self._frames.append({k: (np.clip(_to_chw01(obs_raw[k]), 0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)
                             for k in self.rgb_keys})

    def _feat(self, i):
        if i not in self._cache:
            self._encode([i])
        return self._cache[i]

    def _encode(self, idx):
        from square_assembly.scripts.cache_vip_feats import encode_frames
        per_cam = [encode_frames(self.encoder, np.stack([self._frames[i][k] for i in idx]), self.crop, self.size, self.device)
                   for k in self.rgb_keys]
        for n, i in enumerate(idx):
            self._cache[i] = np.concatenate([f[n] for f in per_cam]).astype(np.float32)

    @torch.no_grad()
    def dist(self):
        """마지막(현재) 프레임의 남은 스텝 분포 (num_bins,)."""
        t = len(self._frames) - 1
        if t < 0:
            raise RuntimeError("observe()로 프레임을 먼저 넣어야 한다")
        idx = [max(t - o, 0) for o in self.offsets]
        missing = sorted({i for i in idx if i not in self._cache})
        if missing:
            self._encode(missing)
        x = torch.as_tensor(np.stack([self._cache[i] for i in idx]), device=self.device)
        return self.head(((x - self.mu) / self.sd)[None])[0, -1].softmax(-1)

    def d(self, obs=None):
        return (self.dist() * self.bins).sum().reshape(1)


LOWDIM_KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]   # 캐시 lowdim과 같은 순서


def state_feat(lowdim9, sim_state):
    """손끝 lowdim 9(eef pos·quat·gripper qpos) + 너트 pos·quat(sim_state[10:17]) -> 16차원. (…, 9)·(…, D) 배치도 된다."""
    return np.concatenate([np.asarray(lowdim9), np.asarray(sim_state)[..., 10:17]], -1)


class StateStgReward:
    """RvStgReward와 같은 헤드·offsets 규칙인데 입력이 특권 상태 16차원(state_feat)이다 — STG 보상 상한(2026-12-09).

    sim 상태는 bind_env로 받은 env에서 observe 때마다 새로 읽는다(robosuite hard_reset이 MjSim을 매번 새로 만든다).
    오프라인 채점은 저장된 lowdim·states로 observe_arrays를 직접 부른다.
    """

    def __init__(self, ckpt_path, normalizer=None, device="cpu", **_):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.device = torch.device(device)
        self.K, self.W, self.num_bins = int(ck["K"]), int(ck["W"]), int(ck["num_bins"])
        self.offsets = [int(o) for o in ck["offsets"]]
        self.obs_keys, self.rgb_keys, self.obs_horizon, self.threshold = list(LOWDIM_KEYS), [], 2, None   # train_si 보정 데이터셋용
        self.mu = torch.as_tensor(np.asarray(ck["mu"], np.float32), device=self.device)
        self.sd = torch.as_tensor(np.asarray(ck["sd"], np.float32), device=self.device)
        self.head = RvMlpHead(len(ck["mu"]), self.K, self.num_bins, self.W, hidden=int(ck.get("hidden", 256)))
        self.head.load_state_dict(ck["state"])
        self.head.to(self.device).eval().requires_grad_(False)
        self.bins = torch.arange(self.num_bins, dtype=torch.float32, device=self.device)
        self._env = None
        self.reset()

    def reset(self):
        self._feats = []

    def bind_env(self, env):
        """robomimic 래퍼(또는 그걸 감싼 래퍼)에서 .sim을 가진 robosuite env까지 벗긴다."""
        while not hasattr(env, "sim"):
            env = env.env
        self._env = env

    def observe(self, obs_raw):
        self.observe_arrays(np.concatenate([np.asarray(obs_raw[k], np.float32).ravel() for k in LOWDIM_KEYS]),
                            self._env.sim.get_state().flatten())

    def observe_arrays(self, lowdim9, sim_state):
        self._feats.append(state_feat(np.asarray(lowdim9, np.float32), np.asarray(sim_state, np.float32)))

    @torch.no_grad()
    def dist(self):
        t = len(self._feats) - 1
        if t < 0:
            raise RuntimeError("observe()로 프레임을 먼저 넣어야 한다")
        x = torch.as_tensor(np.stack([self._feats[max(t - o, 0)] for o in self.offsets]), device=self.device)
        return self.head(((x - self.mu) / self.sd)[None])[0, -1].softmax(-1)

    def d(self, obs=None):
        return (self.dist() * self.bins).sum().reshape(1)
