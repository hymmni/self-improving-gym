"""NutAssemblySquare를 특권 정보(sim 상태)로 직접 푸는 룰 기반 오라클.

학습 대상이 아니라 "성공 데모를 만들어내는 도구"다 — SIRIUS 스킴에서 사람이 개입해
실패를 수습하던 자리를 스크립트가 대신한다(scripted_intervention.py에서 트리거 키로
호출되고, 그 프레임들은 intervention_fn 경로라 INTV로 라벨된다).

정책처럼 관측(이미지)만 보는 게 아니라 sim에서 너트/핸들/peg 위치를 그대로 읽어
폐루프 P 제어로 웨이포인트를 따라간다. 그래서 정책이 어떤 실패 상태에 있든(너트를
떨어뜨렸든, 잘못 쥐었든) 일단 놓고 처음부터 다시 집어서 꽂는다. 한 번에 안 되면
(들어올리기 실패 등) 같은 절차를 처음부터 반복한다 — 포기하지 않는다.

실측 성공률(2026-09-17, 고정 시드 20개, robosuite raw env):
- reset 직후부터 돌리면 20/20, 성공까지 중앙값 195스텝
- 무작위 액션 60스텝으로 흐트러뜨린 뒤 돌리면 20/20(스텝 상한 900), 중앙값 224·최대 539스텝
  → 실패 모드는 "못 한다"가 아니라 "스텝이 모자란다"뿐이라, max_steps를 넉넉히 줘야 한다.

측정값(2026-09-17 서버 robosuite 1.5.1 NutAssemblySquare/Panda 실측):
- OSC_POSE delta 스케일: action[:3] 1.0 == 0.05m/step, action[3:6] 1.0 == 0.5rad/step
- 핸들 site는 너트 중심에서 5.4cm 떨어져 있고, 그 방향각 == 너트 yaw
- OSC delta 회전은 월드/베이스 프레임 기준(robot0_base xmat == I) axis-angle이다
- peg1은 [0.23, 0.1, 0.85]의 box(half-height 0.1) — 윗면이 z=0.95라 그보다 높이 들어야
  너트가 peg를 넘어간다. 성공 판정(NutAssembly._check_success)은 너트 중심이 peg에서
  xy 3cm 이내 + z < 0.87 + **eef가 너트에서 4.3cm 이상 떨어져 있을 것**(r_reach<0.6)이라
  마지막에 반드시 놓고 물러나야 한다.
"""

import itertools

import numpy as np

_POS_SCALE = 0.05
_ROT_SCALE = 0.5
_HALF_PI = np.pi / 2
_QUARTER_PI = np.pi / 4
# 너트가 peg 윗면 아래에 있는 동안 너트 중심이 peg 중심에 다가갈 수 있는 최소 수평 거리:
# peg 반대각선(1.6·√2=2.3cm) + 너트 바깥 반대각선(4.4·√2=6.2cm) + 여유
_PEG_CLEAR_R = 0.09
_PEG_TOP_CLEAR_Z = 0.975  # peg 윗면 0.95 + 너트 반두께 0.01 + 여유 1.5cm
# blend 운반 높이(너트 중심). 0.98로 낮추면 먼 peg(35cm) 시드 4/20에서 peg 위에서 1.5cm 처지며 테두리가 윗면에 걸렸다(2026-12-01)
_CARRY_NUT_Z = 1.0
_NUT_LIFTED_Z = 0.85  # 바닥에 놓인 너트 중심 0.83 + 2cm
_WRIST_MARGIN = 0.05  # 손목 관절 한계(±2.897rad) 여유. 0.2는 개입 시작 상태 12/135에서 0.01 차이로 로봇 쪽 후보를 빼
                      # 핸들이 바깥(+x)을 향한 채 운반 → 팔이 닿지 않아 실패(2026-12-02)
_CARRY_ROT_CAP = 0.12  # 쥔 채 회전 속도 상한(액션 단위, 0.06rad ≈ 3.4°/step)
_GRIPPER_OPEN, _GRIPPER_CLOSE = -1.0, 1.0
# 손 몸통(hand 충돌 mesh)을 위에서 본 반폭: 손가락 축 방향 0.11, 수직 0.045. 아랫면은 grip site보다 3.8cm 위(2026-12-03 실측)
_HAND_HALF = (0.11, 0.045)
_HAND_BOTTOM_DZ = 0.038
_PEG_TOP_Z = 0.95
_HAND_PEG_MARGIN = 0.01
# 그리퍼가 닿는 베이스 수평 거리. 0.82m(x 0.26)에서 액션이 최대인데 더 못 나가고 처졌다(time/demo_74, 팔꿈치 관절 한계, 2026-12-03)
_REACH_XY = 0.83
# regrasp(2026-12-04): 손잡이를 기울기에 맞춰 한 번에 잡는 최대 기울기. 넘으면 접근이 거의 수평이라 끌어와 눕힌 뒤 다시 잡는다
_TILT_DIRECT_MAX = np.deg2rad(45)
_DROP_FROM_PEG = 0.2   # 끌어와 내려놓을 너트 중심: peg에서 베이스 쪽으로 20cm(두 peg와 모두 떨어지고 팔이 편히 닿는 곳)
_MAX_PULLS = 2
_PULL_LOCAL_R = 0.12   # 그 자리 내려놓기: 너트 중심이 peg에서 이만큼은 떨어져야 손잡이를 다시 잡을 손 자리가 난다
_PULL_OPEN_STEPS = 15  # 끌어와 내려놓은 뒤 손을 다 벌릴 때까지 — 5스텝 만에 오르면 덜 벌어진 손가락에 너트가 딸려 올라왔다(glitch 22/90)
_APPROACH_TILTS = np.deg2rad([0, 20, 40, 60])  # 수직으로 안 닿으면 손을 바깥쪽(베이스 반대)으로 이만큼 기울여 본다
_HANDLE_GEOM = "SquareNut_g4"
# 도달 판정·멈춤 감지(2026-12-04): OSC는 관절 한계를 모르고 손끝만 당긴다 — 한계에 닿으면 그 자리에 멈춘 채 시간 초과로
# 다음 단계로 넘어가 허공에서 쥐었다(time/demo_55·70·74·84). IK 판정은 지금 자세에서만, 한계에서 이만큼 떨어진 해만 인정한다
_IK_JOINT_MARGIN = 0.05   # rad (≈3°)
_STUCK_JOINT_MARGIN = 0.01  # rad — 이보다 한계에 붙은 채
_STUCK_STEPS = 10           # 이만큼 연속이면 막힌 것으로 본다
_ARRIVE_TOL = 0.03          # 정렬·하강이 시간 초과로 끝났을 때 이 거리(m) 안이면 그대로 쥐고, 밖이면 막힌 것
# 관절 공간 접근(2026-12-04): 손끝 직선으로 당기면 목표 자세는 멀쩡한데 가는 길에 어깨·팔꿈치가 한계에 걸렸다(time/demo_70,
# 목표 자세의 관절 여유 40°). 목표 관절각까지 관절 공간에서 보간하고 그 순기구학 손끝 자세를 OSC 목표로 준다
_JOINT_STEP = 0.025         # rad/step, 관절 공간 기준점 최대 이동
_JOINT_ALIGN_TIMEOUT = 150
_OVERDUE_X = 3  # 움직이는 중이면 align·descend 시간 한도를 이 배수까지 늘린다

# 각 페이즈의 스텝 상한 — 조건을 못 맞춰도 여기서 다음(또는 재시도)으로 넘어간다.
_PLAN_MARGIN = 0.15  # rad — 계획한 관절각은 한계에서 이만큼 안쪽(실제 OSC 추종 오차 여유)
_PLAN_STARTS = 6     # 다중 시작 IK의 무작위 시작 자세 수(고정 시드)
_PLAN_GRASP_BACKS = (0.009, 0.015)  # 계획 파지: 박스 중심 앞 0.9cm에서 멈춘다. 1.5cm(기존 descend 문턱)에 천천히 도착하면 패드가 손잡이 윗부분만
                          # 스치고 빈손으로 닫혔다 — 성공한 파지는 0.6~1.1cm(time/demo_43, 2026-12-08). 0.9cm에서 손가락이 테이블에 닿으면
                          # 1.5cm로 — 팔 끝의 평평한 너트(time/demo_84)는 1.5cm에서만 충돌 없는 해가 있었다
_PLAN_TILTS = np.deg2rad([0, 10, 20, 30, 40, 50, 60])
_PLAN_AZ = np.deg2rad(np.arange(0, 360, 45))

_TIMEOUT = {
    "release": 10, "clear": 40, "align": 80, "descend": 60, "grasp": 10,
    "lift": 40, "over_peg": 80, "insert": 60, "open": 5, "retreat": 15,
    "pull_move": 100, "pull_down": 40, "give_up": 10 ** 9,
}


def _wrap_axis(angle):
    """축(180° 대칭) 각도 오차를 [-pi/2, pi/2)로 접는다 — 그리퍼는 뒤집어 잡아도 같다."""
    return (angle + _HALF_PI) % np.pi - _HALF_PI


def yaw_of(R):
    """그리퍼 회전행렬의 손가락 축(x열)이 월드 xy 평면에서 향하는 각."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def rot_delta_toward(cur, yaw, rot_cap):
    """그리퍼를 수직 아래로 + 손가락 축을 yaw로 향하게 만드는 OSC delta 회전(axis-angle).

    Returns:
        (delta(3,), angle): rot_cap으로 클립된 액션과 남은 회전각(rad).
    """
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return rot_delta_to(cur, np.column_stack([x, np.cross(z, x), z]), rot_cap)


def rot_delta_to(cur, target, rot_cap):
    """그리퍼 회전행렬 cur를 target으로 돌리는 OSC delta 회전(axis-angle), (delta, 남은 각)."""
    dR = target @ cur.T
    angle = float(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1.0, 1.0)))
    if angle < 1e-6:
        return np.zeros(3), 0.0
    axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * np.sin(angle))
    return np.clip(axis * angle / _ROT_SCALE, -rot_cap, rot_cap), angle


_BOX_CORNERS = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))


def box_footprints(sim, body_id):
    """body의 충돌 박스 geom(group 0)들을 위에서 본 꼭짓점 (8,2)들로. 기울어져도 볼록 껍질을 그리면 맞다."""
    m, d = sim.model, sim.data
    return [(d.geom_xpos[g] + (_BOX_CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T)[:, :2]
            for g in np.flatnonzero(m.geom_bodyid == body_id)
            if m.geom_group[g] == 0 and m.geom_type[g] == 6]  # 6 = mjGEOM_BOX


def hand_peg_gap(center_xy, finger_yaw, peg_pts, half=_HAND_HALF):
    """손 몸통 그림자(손가락 축 반폭 half[0], 수직 half[1] 직사각형)와 peg 꼭짓점 볼록 집합 사이 분리 거리(SAT, 겹치면 음수).
    축은 손 두 축 + peg 변 방향(peg 꼭짓점 주성분 두 축)."""
    u = np.array([np.cos(finger_yaw), np.sin(finger_yaw)]); v = np.array([-u[1], u[0]])
    q = peg_pts - peg_pts.mean(axis=0)
    pu = np.linalg.svd(q, full_matrices=False)[2]
    gap = -np.inf
    for a in (u, v, pu[0], pu[1]):
        r = half[0] * abs(u @ a) + half[1] * abs(v @ a)
        c, proj = center_xy @ a, peg_pts @ a
        gap = max(gap, max(proj.min() - (c + r), (c - r) - proj.max()))
    return gap


def ik_reachable(raw, target, approach=(0.0, 0.0, -1.0), iters=300, tol=0.01, margin=0.0, from_init=True):
    """grip site를 target에, 접근 축(site z열)을 approach로 보내는 팔 관절각이 관절 한계 안에 있나(감쇠 최소제곱 IK).
    sim 데이터 복사본에서 풀어 실제 sim은 건드리지 않는다. 충돌은 보지 않는다(peg 회피는 hand_peg_gap이 따로 본다).
    margin: 관절 한계에서 이만큼 안쪽 해만 인정. from_init=False면 지금 자세에서만 푼다 — 실제 팔을 움직이는 OSC도
    지금 자세에서 손끝을 당겨 가므로, 기본 자세에서 찾은 다른 팔 모양의 해는 실제로 못 간다(2026-12-04)."""
    import mujoco

    m, d0 = raw.sim.model._model, raw.sim.data._data
    robot = raw.robots[0]
    site = robot.eef_site_id[robot.arms[0]]
    qi = np.asarray(robot._ref_joint_pos_indexes)
    vi = np.asarray(robot._ref_joint_vel_indexes)
    lo, hi = m.jnt_range[np.asarray(robot._ref_joint_indexes)].T
    lo, hi = lo + margin, hi - margin
    d = mujoco.MjData(m)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    a = np.asarray(approach, dtype=float)
    # 지금 자세에서 풀면 국소해에 갇혀 닿는 점을 놓쳤다(time/demo_84) — 로봇 기본 자세에서도 한 번 더 푼다
    for start in (d0.qpos[qi], np.asarray(robot.init_qpos))[:2 if from_init else 1]:
        d.qpos[:] = d0.qpos
        d.qpos[qi] = start
        if _ik_solve(m, d, site, qi, vi, lo, hi, target, a, jp, jr, iters, tol):
            return True
    return False


def _arm(raw):
    import mujoco

    m, robot = raw.sim.model._model, raw.robots[0]
    qi = np.asarray(robot._ref_joint_pos_indexes)
    lo, hi = m.jnt_range[np.asarray(robot._ref_joint_indexes)].T
    return mujoco, m, raw.sim.data._data, robot, robot.eef_site_id[robot.arms[0]], qi, np.asarray(robot._ref_joint_vel_indexes), lo, hi


def ik_pose(raw, target, R_target, margin=0.0, iters=300, tol=0.01):
    """grip site를 위치 target·자세 R_target(site_xmat)으로 보내는 팔 관절각(한계에서 margin 안쪽). 지금 자세, 로봇 기본 자세
    순으로 풀어 처음 찾은 해, 없으면 None. sim 복사본에서 푼다."""
    mujoco, m, d0, robot, site, qi, vi, lo, hi = _arm(raw)
    d = mujoco.MjData(m)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for start in (d0.qpos[qi], np.asarray(robot.init_qpos)):
        d.qpos[:] = d0.qpos
        d.qpos[qi] = start
        if _ik_solve(m, d, site, qi, vi, lo + margin, hi - margin, target, None, jp, jr, iters, tol, R_target=R_target):
            return d.qpos[qi].copy()
    return None


def fk_site(raw, q):
    """팔 관절각 q일 때 grip site의 (위치, 자세)."""
    mujoco, m, d0, robot, site, qi, *_ = _arm(raw)
    d = mujoco.MjData(m)
    d.qpos[:] = d0.qpos
    d.qpos[qi] = q
    mujoco.mj_kinematics(m, d)
    return d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()


def _ik_solve(m, d, site, qi, vi, lo, hi, target, a, jp, jr, iters, tol, R_target=None, rot_tol=0.05):
    """R_target이 있으면 자세 전체를, 없으면 접근 축(site z열)만 a에 맞춘다."""
    import mujoco

    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        e_p = np.asarray(target) - d.site_xpos[site]
        Rc = d.site_xmat[site].reshape(3, 3)
        e_r = (0.5 * sum(np.cross(Rc[:, i], R_target[:, i]) for i in range(3)) if R_target is not None
               else np.cross(Rc[:, 2], a))
        if np.linalg.norm(e_p) < tol and np.linalg.norm(e_r) < rot_tol:
            return True
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, vi], jr[:, vi]])
        e = np.concatenate([e_p, e_r])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
        d.qpos[qi] = np.clip(d.qpos[qi] + dq, lo, hi)
    return False


def _robot_geom(m, g):
    n = m.body(m.geom_bodyid[g]).name
    return n.startswith("robot0_") or n.startswith("gripper0_")


def _hits(m, d, ignore):
    """팔·그리퍼 geom이 그 밖의 geom(테이블, peg, 너트 — ignore 빼고)과 닿아 있나."""
    for c in d.contact[:d.ncon]:
        ra, rb = _robot_geom(m, c.geom1), _robot_geom(m, c.geom2)
        if ra != rb and (c.geom2 if ra else c.geom1) not in ignore:
            return True
    return False


def plan_grasp(raw, gid, approaches, grasp_R, hover_dz, hover_up=0.0, margin=_PLAN_MARGIN, n_starts=_PLAN_STARTS):
    """박스 gid를 접근 축 approaches(차례대로) 중 하나로 쥐는, 충돌 없는 팔 관절각을 찾는다(sim 복사본).

    접근 축마다 손가락 부호 두 개 × 시작 자세(지금, 로봇 기본, 고정 시드 무작위 n_starts개)로 관절 한계 안 IK를 풀고,
    손가락을 연 채 파지 자세(박스 중심 앞 _PLAN_GRASP_BACKS 중 먼저 되는 거리)와 hover 자세(hover_dz 앞) 모두 팔·그리퍼가 박스 밖 물체에 닿지 않는 해만 받는다.
    한 접근 축에서 해가 나오면 그중 지금 관절각에서 가장 가까운 것(최대 |dq|)을 돌려준다 — (i, R, q_hover, q_grasp, 파지 거리), 없으면 None.
    가장 덜 기운 접근부터 보므로 손끝 직선 접근과 같은 자세가 되면 그대로 쓴다. 2026-12-08: 실패 상태 43·70번은 손잡이를 충돌 없이
    쥐는 해가 수백 개 있는데 OSC 영공간이 기본 자세로 당겨 팔꿈치가 한계에 걸렸고, 84번은 손잡이 해가 모두 테이블에 닿았다."""
    import mujoco

    m, d0 = raw.sim.model._model, raw.sim.data._data
    robot = raw.robots[0]
    site, qi, vi = robot.eef_site_id[robot.arms[0]], np.asarray(robot._ref_joint_pos_indexes), np.asarray(robot._ref_joint_vel_indexes)
    lo, hi = m.jnt_range[np.asarray(robot._ref_joint_indexes)].T
    gq = np.asarray(robot._ref_gripper_joint_pos_indexes[robot.arms[0]])
    gr = m.jnt_range[[list(m.jnt_qposadr).index(i) for i in gq]]
    gopen = np.where(gr[:, 1] > 0, gr[:, 1], gr[:, 0])
    q_now = d0.qpos[qi].copy()
    rng = np.random.default_rng(0)
    starts = [q_now, np.asarray(robot.init_qpos)] + [rng.uniform(lo + 0.1, hi - 0.1) for _ in range(n_starts)]
    p = d0.geom_xpos[gid].copy()
    d = mujoco.MjData(m)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def solve(qs, target, R):
        d.qpos[:] = d0.qpos
        d.qpos[qi], d.qpos[gq] = qs, gopen
        return _ik_solve(m, d, site, qi, vi, lo + margin, hi - margin, target, None, jp, jr, 200, 0.005, R_target=R)

    for i, a in enumerate(approaches):
      for back in _PLAN_GRASP_BACKS:
        sols = []
        for R in grasp_R(a):
            for qs in starts:
                if not solve(qs, p - a * back, R):
                    continue
                mujoco.mj_forward(m, d)
                if _hits(m, d, {gid}):
                    continue
                qg = d.qpos[qi].copy()
                if not solve(qg, p - a * hover_dz + np.array([0.0, 0.0, hover_up]), R):
                    continue
                mujoco.mj_forward(m, d)
                if _hits(m, d, set()):
                    continue
                sols.append((float(np.abs(qg - q_now).max()), R, d.qpos[qi].copy(), qg))
        if sols:
            _, R, qh, qg = min(sols, key=lambda x: x[0])
            return i, R, qh, qg, back
    return None


def _circle(center, r, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)], axis=1)


def _robot_state(raw):
    sim, robot = raw.sim, raw.robots[0]
    grip_id = robot.eef_site_id[robot.arms[0]]
    return {
        # 손목(마지막) 관절의 (각도, 하한, 상한) rad — 텔레옵이 야우를 얼마나 더 돌릴 수 있는지 보여준다
        "wrist": np.array([sim.data.qpos[robot._ref_joint_pos_indexes[-1]],
                           *sim.model.jnt_range[robot._ref_joint_indexes[-1]]]),
        "grip": sim.data.site_xpos[grip_id].copy(),
        # 열: [손가락이 벌어지는 축, y, 접근 축] — x축이 손가락 축인 건 finger body 위치로 확인(2026-09-17)
        "R": sim.data.site_xmat[grip_id].reshape(3, 3).copy(),
    }


def read_pickplace_state(raw):
    """PickPlace(Can) 버전 — 텔레옵 맵·높이 규칙이 쓰는 키를 Square와 같은 이름으로 채운다(2026-10-07, Can 트랙).

    "nut" = 집을 물체(캔) 중심, "nut_boxes" = [캔 윤곽(원)](마지막 = 밝게 칠하는 손잡이 자리라 캔 전체가 밝다),
    "peg_boxes" = 두 상자의 벽(바닥판은 빼고 group 0 박스), "target" = 캔 목표 칸, "z_mark" = 상자 벽 윗면.
    """
    sim, m = raw.sim, raw.sim.model
    obj = raw.objects[raw.object_id]
    can = sim.data.body_xpos[raw.obj_body_id[obj.name]].copy()
    r = max(float(m.geom_size[g][0]) for g in np.flatnonzero(m.geom_bodyid == raw.obj_body_id[obj.name])
            if m.geom_group[g] == 0)
    walls = []  # 바닥판(두께 2cm)은 빼고 벽만
    for name in ("bin1", "bin2"):
        for g in np.flatnonzero(m.geom_bodyid == m.body(name).id):
            if m.geom_group[g] == 0 and m.geom_type[g] == 6 and m.geom_size[g][2] > 0.03:
                walls.append((sim.data.geom_xpos[g] + (_BOX_CORNERS * m.geom_size[g])
                              @ sim.data.geom_xmat[g].reshape(3, 3).T)[:, :2])
    tx, ty = raw.target_bin_placements[raw.object_id][:2]
    hx, hy = raw.bin_size[0] / 4, raw.bin_size[1] / 4  # 목표 칸 = 상자 2를 4등분한 한 칸
    target = np.array([[tx - hx, ty - hy], [tx + hx, ty - hy], [tx + hx, ty + hy], [tx - hx, ty + hy]])
    top = max(float(sim.data.geom_xpos[g][2] + m.geom_size[g][2]) for g in np.flatnonzero(m.geom_bodyid == m.body("bin1").id)
              if m.geom_group[g] == 0 and m.geom_type[g] == 6)
    return {**_robot_state(raw), "nut": can, "handle": can, "nut_boxes": [_circle(can, r)],
            "peg_boxes": walls, "target": target, "z_mark": (top, "bin")}


def read_privileged_state(raw):
    """sim에서 그리퍼/너트/핸들/peg 상태를 한 번에 읽는다(오라클·텔레옵 맵 공용). PickPlace(Can)면 read_pickplace_state.

    인덱스는 robosuite가 env 생성 시 잡아둔 것 그대로 쓴다. 매 호출마다 새로 읽으므로
    env.reset() 뒤에도 안전하다.
    """
    if not hasattr(raw, "nuts"):
        return read_pickplace_state(raw)
    sim = raw.sim
    nut = raw.nuts[getattr(raw, "nut_id", 0)]
    handle = sim.data.site_xpos[sim.model.site_name2id(nut.important_sites["handle"])].copy()
    # 너트 = 사각 고리 박스 4개 + 손잡이 박스 1개(3.2cm 폭, 고리 벽 속까지 들어가 있고 밖으로 3.6cm
    # 나온다). 손잡이 site에 가장 가까운 박스가 손잡이 — 맨 뒤에 둔다.
    nut_boxes = sorted(box_footprints(sim, raw.obj_body_id[nut.name]),
                       key=lambda p: -np.linalg.norm(p.mean(axis=0) - handle[:2]))
    return {
        **_robot_state(raw),
        "nut": sim.data.body_xpos[raw.obj_body_id[nut.name]].copy(),
        "handle": handle,
        "peg": sim.data.body_xpos[raw.peg1_body_id].copy(),
        "nut_boxes": nut_boxes,
        "peg_boxes": box_footprints(sim, raw.peg1_body_id),
        "z_mark": (0.95, "peg"),
    }


class SquareAssemblyOracle:
    """intervention_fn 계약(`(step, obs_raw) -> action | None`)을 그대로 따르는 오라클.

    Args:
        env: robomimic EnvRobosuite(또는 raw robosuite env). sim/nuts/peg1_body_id를 읽는다.
        carry_z (float): 너트를 옮길 때의 그리퍼 높이. peg 윗면(0.95)보다 높아야 한다.
        grasp_dz (float): 핸들 site 위 몇 m에서 그리퍼를 닫을지.
        insert_z (float): peg 위에서 내려가는 목표 높이. 너트 중심이 z<0.87까지 내려가야
            성공으로 쳐주는데, 살짝 기운 채로 얕게 놓으면 peg 중간(z~0.91)에 끼어서 영영
            안 내려간다 — 쥔 채로 여기까지 눌러 내리면 그 끼임이 풀린다(0.91: 성공 7/10,
            0.88: 5/10, 0.85: 20/20 — 2026-09-17 고정 시드 실측).
        retreat_z (float): 놓은 뒤 물러날 높이(성공 판정의 r_reach 조건 때문에 필요).
        profile (tuple[float, float] | None): (최고 속도 m/step, 최대 가속 m/step²). 켜면 사다리꼴 모션
            프로파일 — 웨이포인트로 바로 P 제어하지 않고, 미터 단위 기준점(setpoint)을 가속 제한·남은 거리
            감속(v <= sqrt(2·a·d))으로 웨이포인트까지 움직이고 P 제어는 그 기준점을 따라간다. 목표가
            움직여도(핸들, peg 위 놓을 자리) 매 스텝 다시 계산하는 폐루프다. None이면 기존 동작.
            P 제어가 거의 늘 pos_cap에 걸려 속도가 0↔최대로 뚝뚝 바뀌던 것(2026-12-01 실측 저크 p95가
            사람 시연의 3.7배)을 고치려고 넣었다. 액션(OSC 목표 오프셋)에 직접 프로파일을 걸면 실제 속도가
            오프셋의 ~1/4이라 너무 느려져 단계가 타임아웃된다(같은 날 실측 0~10/20) — 그래서 기준점에 건다.
        blend (bool): 직각(올라가기→수평→내려가기) 대신 대각선 경로. 핸들에는 바로 위 hover_dz 높이 점으로
            곧장 가서 마지막만 수직으로 내려가고, 들어 올린 뒤에는 오르면서 peg 쪽으로 가되 너트가 peg 윗면보다
            낮은 동안은 peg 중심에서 _PEG_CLEAR_R 밖에 머문다. 전환 문턱도 느슨하게 해 단계 사이에 멈추지 않는다.
            다음 단계가 같은 목표를 계속 보정하므로 정확도는 유지된다.
        align_peg (bool): 옮기는 동안 그리퍼를 z축으로 돌려 너트 사각 구멍을 peg 사각 단면에 맞추고(90° 대칭이라
            ±45° 이내), 맞은 뒤에만 꽂는다. 구멍(4.55cm)이 peg 대각선(4.53cm)보다 커서 안 맞춰도 성공 판정은
            나지만, 집은 각도 그대로(실측 최대 44° 어긋남) 꽂는 건 실제 로봇에선 안 된다(2026-12-01).
        keep_grasp (bool): 넘겨받을 때 이미 너트(손잡이든 몸통이든)를 쥐고 있으면 놓지 않고 바로 들어 올려 꽂는다.
            놓고 다시 집으면 peg 위나 공중에서 놓친 너트가 뒤집히거나 서 버렸다(개입 시작 상태 135개 중 5개, 2026-12-03).
            regrasp와 함께 쓰면 손잡이를 쥐고 있을 때만 바로 들고, 몸통을 쥐고 있으면 끌어오기로 쓴다.
        avoid_peg (bool): peg 옆 너트를 집을 때 그리퍼가 peg에 부딪히지 않게 한다. (1) 잡을 곳을 손잡이와 고리 벽 4개 중
            손 몸통 그림자(손가락 축 ±11cm)가 peg와 겹치지 않는 곳으로 고르고(손잡이 우선), (2) 지금 위치에서 그 점까지의
            직선이 peg 가까이를 지나면 peg 윗면보다 높이 떠서 간다. 손잡이가 peg에서 9cm 떨어져도 손가락 축이 peg를 향하면
            손 몸통이 peg 윗면에 얹혀 못 내려갔다(개입 시작 상태 4/135, 2026-12-03).
        regrasp (bool): 꽂을 때는 항상 손잡이를 쥔다(2026-12-04 사용자 결정 — 아무 데나 쥐고 꽂으면 데이터 갈래가 늘고
            고리를 쥐고 떨어뜨리는 성공은 운에 달렸다). 시도마다 판정한다: 손잡이가 닿고 peg를 피하고 기울기가
            _TILT_DIRECT_MAX 이하면 한 번에(direct, 기울기에 맞춘 자세로), 아니면 닿는 곳을 쥐고 peg에서 떨어진 곳으로 끌어와
            내려놓은 뒤 다시 판정(pull, 최대 _MAX_PULLS번), 너트 어디에도 팔이 닿지 않으면 불가(infeasible=True, 멈춘다).
            avoid_peg를 포함한다.
        plan_grasp (bool): regrasp에서 기존 접근이 막혔거나(_blocked) 기존 IK 판정으로 안 닿는 박스는 충돌 검사한 다중 시작 IK
            (plan_grasp)로 접근 자세를 정하고, 그 관절 해로 관절 공간 접근한다. 처음부터 쓰면 135개 중 7개가 새로 실패했다 — OSC 영공간이
            약해 계획한 팔 모양(팔꿈치 굽힘)을 못 지키고 편 자세로 가 한계에 걸렸다(2026-12-08). 그래서 막혔을 때의 대안으로만 쓴다. 접근하는 동안 OSC 영공간 목표(initial_joint)를 관절 기준점·파지 관절각으로 바꿔 팔 모양을 계획대로
            유지하고, 들어 올리거나 다시 판정할 때 원래 값으로 되돌린다. 행동은 그대로 손끝 명령이다.
        local_pull (bool): 끌어오기(pull) 첫 번은 너트를 그 자리 바닥에 내려놓는다(peg 가까우면 peg 반대쪽으로 _PULL_LOCAL_R까지만).
            peg에 걸친 너트만 peg 윗면 위로 넘기고, 바닥까지 내려놓고, 손이 다 벌어질 때까지(_PULL_OPEN_STEPS) 기다렸다 오른다.
            끄면 예전처럼 운반 높이로 들어 peg에서 베이스 쪽 20cm로 옮겨 1.5cm 위에서 놓는다(2026-12-14).
    """

    def __init__(self, env, carry_z=1.02, grasp_dz=0.004, insert_z=0.85, retreat_z=1.06,
                 pos_cap=0.5, rot_cap=0.4, profile=None, blend=False,
                 align_peg=False, hover_dz=0.06, keep_grasp=False, avoid_peg=False, regrasp=False, joint_align=False, plan_grasp=False, local_pull=False):
        self.raw = getattr(env, "env", env)
        self.local_pull = local_pull
        self._from_pull = False   # 끌어와 내려놓고 연 참이다 → retreat(성공 판정용 높이 후퇴) 없이 바로 다시 판정
        self.carry_z = carry_z
        self.grasp_dz = grasp_dz
        self.insert_z = insert_z
        self.retreat_z = retreat_z
        self.pos_cap = pos_cap
        self.rot_cap = rot_cap
        self.profile = profile
        self.blend = blend
        self.align_peg = align_peg
        self.hover_dz = hover_dz
        self.keep_grasp = keep_grasp
        self.avoid_peg = avoid_peg or regrasp
        self.regrasp = regrasp
        self.plan = plan_grasp and regrasp
        self.joint_align = joint_align
        self._plan_sol = {}  # plan: 박스 geom → (그리퍼 자세 R, hover 관절각, 파지 관절각, 파지 거리)
        if self.plan:
            rb = self.raw.robots[0]
            self._ctrl = rb.part_controllers[rb.arms[0]]
            self._ctrl_q0 = np.array(self._ctrl.initial_joint, dtype=float)
        self.infeasible = False
        self._mode = None  # regrasp: "direct" | "pull" — release마다 다시 판정
        self._lift_z0 = None  # regrasp: 들기 시작할 때 너트 높이
        self._level = False  # regrasp: 너트가 크게 기운 채 쥐었으면 옮기며 수평으로 되돌린다
        self._approach = None  # regrasp: 접근 축(그리퍼 site z열, 물체 쪽) 또는 "normal"(너트 법선 반대, 매 스텝 갱신)
        self._pulls = 0
        self._blocked = set()  # regrasp: 실제로 가 보니 막힌 (박스 geom, 접근 후보) — 끌어와 너트가 옮겨지면 비운다
        self._approach_idx = {}
        self._ever_held = False  # regrasp: 오라클이 너트를 한 번이라도 들었나(불가 판정은 그 전까지만)
        self._stuck_n = 0
        self._last_grip = None
        self.glitch = False  # 물리 엔진 이상(연 손가락에 너트가 걸려 따라 올라옴) — 수집은 이 에피소드를 버리고 다시 돈다
        self._prev_nut = None
        self._jq = self._jsp = None  # 관절 공간 접근: 목표 관절각(못 풀면 False), 관절 기준점
        self._grasp_gid = None  # avoid_peg: 잡을 너트 박스 geom(손잡이 또는 고리 벽). release마다 다시 고른다
        self._sp = self._sv = None  # 프로파일 기준점 위치·속도(m, m/step)
        self._peg_yaw = None  # align_peg 목표 핸들 방향(들어 올릴 때 정하고 release까지 고정)
        self.attempts = 0
        self.phase = "release"
        self._t = 0

    def reset(self):
        self._sp = self._sv = None
        self.attempts = 0
        self.infeasible = False
        self.glitch = False
        self._pulls = 0
        self._blocked = set()
        self._ever_held = False
        self._from_pull = False
        self._go("release")

    def _go(self, phase):
        if phase == "release":
            self._peg_yaw = None
            self._grasp_gid = None
            self._mode = None
            self._approach = None
            self._plan_sol = {}
        if phase in ("release", "lift", "give_up") and self.plan:
            self._ctrl.initial_joint = self._ctrl_q0.copy()  # 계획한 팔 모양은 접근·파지 동안만
        self.phase = phase
        self._t = 0
        self._stuck_n = 0
        self._last_grip = None
        self._jq = self._jsp = None
        self._clear_nut_z = None

    def _state(self):
        return read_privileged_state(self.raw)

    def _holding(self, geoms=None):
        """양 손가락 패드가 너트(geoms 없으면 손잡이·고리 어디든)에 닿아 있나."""
        grip = self.raw.robots[0].gripper[self.raw.robots[0].arms[0]]
        return bool(self.raw._check_grasp(grip, geoms or [f"SquareNut_g{i}" for i in range(5)]))

    def _joint_pinned(self):
        """팔 관절 중 하나라도 한계에 _STUCK_JOINT_MARGIN 안으로 붙어 있나."""
        rb, m = self.raw.robots[0], self.raw.sim.model
        q = self.raw.sim.data.qpos[rb._ref_joint_pos_indexes]
        lo, hi = m.jnt_range[rb._ref_joint_indexes].T
        return bool(np.min(np.minimum(q - lo, hi - q)) < _STUCK_JOINT_MARGIN)

    def _give_up_approach(self):
        """지금 (박스, 접근)으로는 실제로 못 간다 — 막힌 조합으로 적고 손을 들어 다시 판정한다. 쥐지 않는다."""
        g = self._grasp_gid
        self._blocked.add((g, "normal" if isinstance(self._approach, str) else self._approach_idx.get(g)))
        self._go("release")

    def _align_joint(self, s, hover, action):
        """regrasp 정렬을 관절 공간으로: 처음 한 번 hover 자세의 관절각을 풀고, 관절 기준점을 _JOINT_STEP씩 옮기며 그 순기구학
        손끝 자세를 OSC 목표로 준다. 해가 없으면 False(기존 손끝 직선 접근)."""
        if self._jq is None:
            sol = self._plan_sol.get(self._grasp_gid) if self.plan else None
            self._jq = sol[1] if sol is not None else ik_pose(self.raw, hover, self._grasp_R(s), margin=_IK_JOINT_MARGIN)
            self._jq = False if self._jq is None else self._jq
            rb = self.raw.robots[0]
            self._jsp = self.raw.sim.data.qpos[rb._ref_joint_pos_indexes].copy()
        if self._jq is False:
            return False
        self._jsp = self._jsp + np.clip(self._jq - self._jsp, -_JOINT_STEP, _JOINT_STEP)
        if self.plan:
            self._ctrl.initial_joint = self._jsp.copy()
        p, R = fk_site(self.raw, self._jsp)
        if self.profile is not None:  # 손끝 프로파일 기준점은 따라오게 — 하강이 낡은 기준점에서 튀지 않게
            self._sp, self._sv = s["grip"].copy(), np.zeros(3)
        action[:3] = np.clip((p - s["grip"]) / _POS_SCALE, -self.pos_cap, self.pos_cap)
        action[3:6], _ = rot_delta_to(s["R"], R, self.rot_cap)
        err = float(np.linalg.norm(s["grip"] - hover))
        timed_out = self._t >= _JOINT_ALIGN_TIMEOUT
        if self._stuck(timed_out, err):
            return True
        # 시간 초과여도 목표에서 _ARRIVE_TOL 안이면(위 _stuck을 통과) 넘긴다 — OSC가 1~3cm 덜 따라온 채 멈춰 영영 못 넘어갔다(time/demo_15)
        if np.abs(self._jq - self._jsp).max() < 1e-6 and (float(np.linalg.norm(s["grip"] - p)) < 0.01 or timed_out):
            # 큰 이동은 끝났다 — 남은 1~2cm·십몇 도(IK 허용 오차, 그새 바뀐 목표)는 기존 손끝 정렬이 마무리한다
            self._jq, self._t = False, 0
        return True

    def _overdue(self, timed_out, grip):
        """시간 초과라도 손끝이 아직 움직이고 있으면(먼 곳에서 출발) 한도의 _OVERDUE_X배까지 기다린다(time/demo_10: 60cm 떨어진
        채 80스텝에 끊겨 멀쩡한 수직 접근이 막혔다)."""
        moving = self._last_grip is not None and np.linalg.norm(grip - self._last_grip) > 0.002
        return timed_out and not (moving and self._t < _OVERDUE_X * _TIMEOUT[self.phase])

    def _stuck(self, timed_out, err):
        """정렬·하강 중 팔이 관절 한계에 붙어 멈췄거나, 시간 초과인데 목표에서 _ARRIVE_TOL 넘게 떨어져 있으면
        이 접근을 포기하고 다시 판정한다(True). 예전엔 시간 초과면 그 자리에서 쥐어 허공을 잡았다."""
        # 한계에 붙어 있어도 손끝이 움직이고 있으면(넘겨받은 자세가 한계 근처였을 뿐) 막힌 게 아니다
        grip = self.raw.sim.data.site_xpos[self.raw.robots[0].eef_site_id[self.raw.robots[0].arms[0]]].copy()
        moving = self._last_grip is not None and np.linalg.norm(grip - self._last_grip) > 0.002
        self._last_grip = grip
        self._stuck_n = self._stuck_n + 1 if self._joint_pinned() and not moving else 0
        if self._stuck_n >= _STUCK_STEPS or (timed_out and err > _ARRIVE_TOL):
            self._give_up_approach()
            return True
        return False

    def _nut_R(self):
        return self.raw.sim.data.body_xmat[self.raw.obj_body_id[self.raw.nuts[getattr(self.raw, "nut_id", 0)].name]].reshape(3, 3)

    def _nut_normal(self):
        """너트 면의 법선(위쪽 부호). 기울기 = arccos(n_z)."""
        n = self._nut_R()[:, 2]
        return n if n[2] >= 0 else -n

    def _plan(self, s):
        """regrasp: (mode, 잡을 박스 geom). 손잡이를 한 번에 잡을 수 있으면 direct, 아니면 닿는 박스로 pull, 아무 데도 안 닿으면 infeasible."""
        m, pos = self.raw.sim.model, self.raw.sim.data.geom_xpos
        gids = self._nut_box_geoms()
        handle = m.geom_name2id(_HANDLE_GEOM)
        # 닿는지는 역기구학으로 — 거리 근사(_REACH_XY)는 높이·자세를 못 봤다(2026-12-04). 접근 축 후보를 차례로 본다
        tilt = np.arccos(np.clip(self._nut_normal()[2], -1, 1))
        appr = {g: self._approach_for(g, normal=(g == handle and np.deg2rad(5) < tilt <= _TILT_DIRECT_MAX)) for g in gids}
        reach = [g for g in gids if appr[g] is not None]
        if not reach:
            # 불가는 오라클이 너트를 아직 쥐거나 옮기지 않았고 역기구학상 처음부터 아무 접근도 안 닿을 때만. 가 보다 막힌 것(_blocked)은
            # 실패로 센다 — 실제로 갈 수 있는 상태가 불가로 빠져 성공률에서 숨는 걸 막는다(time/demo_43·70)
            return ("infeasible" if self._pulls == 0 and not self._ever_held and not self._blocked else "give_up"), None
        peg = np.vstack(s["peg_boxes"])
        clear = lambda g: self._clearance(g, peg)
        pick = lambda mode, g: (self.__setattr__("_approach", appr[g]), (mode, g))[1]
        # 접근 기울기. 평평한 너트를 50°로 기울여 잡으러 가면 손가락이 바닥에 걸렸다(time/demo_84). 너트 법선 접근은
        # 너트 기울기만큼 기운다 — 예전엔 0으로 쳐서 70° 기운 너트를 거의 수평으로 잡으러 가다 손목이 한계에 걸렸다(time/demo_55)
        lean = lambda g: tilt if isinstance(appr[g], str) else float(np.arccos(np.clip(-appr[g][2], -1, 1)))
        # 법선 접근은 너트 면과 손가락이 나란해 바닥에 안 걸린다 — 21° 제한은 평평한 너트를 기울여 잡을 때만
        if handle in reach and clear(handle) > _HAND_PEG_MARGIN and tilt <= _TILT_DIRECT_MAX and (
                isinstance(appr[handle], str) or handle in self._plan_sol or lean(handle) <= np.deg2rad(21)):
            return pick("direct", handle)
        if self._pulls >= _MAX_PULLS:
            return pick("direct", handle) if handle in reach else pick("pull", reach[0])
        # 끌어오기는 어디를 쥐어도 된다 — 손잡이에 박힌 고리 벽만 뺀다(손가락이 손잡이에 걸린다, time/demo_22)
        stuck = min((g for g in gids if g != handle), key=lambda g: np.linalg.norm(pos[g] - pos[handle]))
        cands = [g for g in reach if g != stuck] or reach
        # peg를 피하는 후보 중 가장 높은 것(기울어 기댄 너트는 위쪽 벽이 손이 닿기 쉽다), 없으면 가장 덜 겹치는 것
        ok = [g for g in cands if clear(g) > _HAND_PEG_MARGIN]
        # 덜 기울여 닿는 것 → 높은 것(기울어 기댄 너트는 위쪽 벽이 손이 닿기 쉽다)
        return pick("pull", min(ok, key=lambda g: (round(lean(g), 3), -pos[g][2])) if ok else max(cands, key=clear))

    def _approach_for(self, g, normal=False):
        """박스 g를 잡을 수 있는 접근 축(단위벡터, 물체 쪽). normal이면 너트 법선 반대를 먼저 본다. 안 닿으면 None."""
        if self.plan and any(b[0] == g for b in self._blocked):
            return self._approach_plan(g, normal)
        p = self.raw.sim.data.geom_xpos[g]
        # 관절 공간으로 접근하니 기본 자세에서 찾은 다른 팔 모양의 해도 실제로 갈 수 있다
        ik = lambda a: ik_reachable(self.raw, p, a, margin=_IK_JOINT_MARGIN)
        if normal and (g, "normal") not in self._blocked and ik(-self._nut_normal()):
            return "normal"
        out = p[:2] - self.raw.robots[0].base_pos[:2]
        out = out / np.linalg.norm(out)
        for i, th in enumerate(_APPROACH_TILTS):
            a = np.array([out[0] * np.sin(th), out[1] * np.sin(th), -np.cos(th)])
            if (g, i) not in self._blocked and ik(a):
                self._approach_idx[g] = i
                return a
        return self._approach_plan(g, normal) if self.plan else None

    def _approach_plan(self, g, normal):
        """plan_grasp로 박스 g의 접근 축을 고른다. 후보: (너트 법선 반대) → 기울기 0°, 그 뒤 기울기 오름차순 × 방위 _PLAN_AZ.
        실제로 가 보다 막힌 후보(_blocked)는 뺀다."""
        keys, vecs = [], []
        if normal:
            keys.append("normal"); vecs.append(-self._nut_normal())
        for th in _PLAN_TILTS:
            for ph in (_PLAN_AZ if th > 0 else [0.0]):
                keys.append(f"{np.degrees(th):.0f}/{np.degrees(ph):.0f}")
                vecs.append(np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)]))
        ok = [i for i, k in enumerate(keys) if (g, k) not in self._blocked]
        bar = self.raw.sim.data.geom_xmat[g].reshape(3, 3)[:, int(np.argmax(self.raw.sim.model.geom_size[g]))]

        def frames(a):
            f = np.cross(a, bar)
            if np.linalg.norm(f) < 1e-6:
                return []
            f = f / np.linalg.norm(f)
            return [np.column_stack([v, np.cross(a, v), a]) for v in (f, -f)]

        sol = plan_grasp(self.raw, g, [vecs[i] for i in ok], frames, self.hover_dz, hover_up=self.hover_dz if self.blend else 0.0)
        if sol is None:
            return None
        i = ok[sol[0]]
        self._approach_idx[g] = keys[i]
        self._plan_sol[g] = sol[1:]
        return "normal" if keys[i] == "normal" else vecs[i]

    def _approach_vec(self):
        if isinstance(self._approach, str):
            return -self._nut_normal()
        return np.array([0.0, 0.0, -1.0]) if self._approach is None else self._approach

    def _clearance(self, g, peg):
        p, bar = self._box_grasp(g)
        if p[2] + _HAND_BOTTOM_DZ > _PEG_TOP_Z + _HAND_PEG_MARGIN:
            return np.inf  # 손 몸통이 peg 윗면보다 높다
        return hand_peg_gap(p[:2], bar + _HALF_PI, peg)

    def _drop_spot(self, s):
        """끌어와 내려놓을 너트 중심 xy. 처음엔 그 자리(peg에서 _PULL_LOCAL_R 안이면 peg 반대쪽으로 그 거리까지만) — 다시 잡으려고
        높이 들어 정해진 곳까지 옮기는 건 불필요하게 길었다(2026-12-14 사용자). 두 번째부터는 예전 자리(peg에서 베이스 쪽 20cm)."""
        to_base = self.raw.robots[0].base_pos[:2] - s["peg"][:2]
        if self._pulls >= 1 or not self.local_pull:
            return s["peg"][:2] + to_base / np.linalg.norm(to_base) * _DROP_FROM_PEG
        off = s["nut"][:2] - s["peg"][:2]
        d = float(np.linalg.norm(off))
        if d >= _PULL_LOCAL_R:
            return s["nut"][:2].copy()
        u = off / d if d > 1e-6 else to_base / np.linalg.norm(to_base)
        return s["peg"][:2] + u * _PULL_LOCAL_R

    def _grasp_R(self, s):
        """regrasp: 접근 축 a, 손가락 축 = a × 박스 막대(막대를 가로질러 쥔다). 180° 대칭 중 지금 손에 가까운 쪽."""
        if self.plan and self._grasp_gid in self._plan_sol:
            return self._plan_sol[self._grasp_gid][0]
        a = self._approach_vec()
        g = self._grasp_gid
        bar = self.raw.sim.data.geom_xmat[g].reshape(3, 3)[:, int(np.argmax(self.raw.sim.model.geom_size[g]))]
        f = np.cross(a, bar)
        if np.linalg.norm(f) < 1e-6:
            f = s["R"][:, 0]
        f = f / np.linalg.norm(f)
        if f @ s["R"][:, 0] < 0:
            f = -f
        return np.column_stack([f, np.cross(a, f), a])

    def _move(self, cur, target):
        if self.profile is not None:
            target = self._step_setpoint(cur, np.asarray(target, dtype=float))
        return np.clip((np.asarray(target) - cur) / _POS_SCALE, -self.pos_cap, self.pos_cap)

    def _step_setpoint(self, cur, target):
        """기준점을 사다리꼴 프로파일로 한 스텝 target 쪽으로 옮기고 그 위치를 돌려준다."""
        v_max, a_max = self.profile
        if self._sp is None:
            self._sp, self._sv = cur.copy(), np.zeros(3)
        e = target - self._sp
        d = float(np.linalg.norm(e))
        want = e / d * min(v_max, np.sqrt(2 * a_max * d), d) if d > 1e-9 else np.zeros(3)
        dv = want - self._sv
        n = float(np.linalg.norm(dv))
        self._sv = self._sv + (dv * a_max / n if n > a_max else dv)
        self._sp = self._sp + self._sv
        return self._sp

    def _nut_box_geoms(self):
        m = self.raw.sim.model
        bid = self.raw.obj_body_id[self.raw.nuts[getattr(self.raw, "nut_id", 0)].name]
        return [int(g) for g in np.flatnonzero(m.geom_bodyid == bid) if m.geom_group[g] == 0 and m.geom_type[g] == 6]

    def _box_grasp(self, g):
        """박스 geom 하나를 잡는 그리퍼 목표 (중심 3D, 막대 방향 yaw) — 손가락 축은 막대에 수직."""
        sim = self.raw.sim
        ax = sim.data.geom_xmat[g].reshape(3, 3)[:, int(np.argmax(sim.model.geom_size[g]))]
        return sim.data.geom_xpos[g].copy(), float(np.arctan2(ax[1], ax[0]))

    def _grasp_target(self, s):
        """(잡을 점, 손가락 축 yaw). avoid_peg가 아니면 기존대로 손잡이 site + 핸들 방향에 수직."""
        if self.regrasp:
            if self._mode is None:
                self._mode, self._grasp_gid = self._plan(s)
            if self._mode in ("infeasible", "give_up"):
                return s["nut"], 0.0
            p, bar = self._box_grasp(self._grasp_gid)
            return p, bar + _HALF_PI
        if self.avoid_peg:
            if self._grasp_gid is None:
                self._grasp_gid = self._pick_grasp(s)
            p, bar = self._box_grasp(self._grasp_gid)
            return p, bar + _HALF_PI
        return s["handle"], np.arctan2(*(s["handle"] - s["nut"])[[1, 0]]) + _HALF_PI

    def _pick_grasp(self, s):
        """손잡이 → 고리 벽 순으로, 손 몸통 그림자가 peg와 _HAND_PEG_MARGIN 넘게 떨어진 박스. 없으면 가장 덜 겹치는 것.
        손잡이가 박힌 고리 벽은 뺀다 — 손가락 축이 손잡이 막대와 같은 줄이라 바깥 손가락이 손잡이에 걸려 빈손으로
        닫혔다(time/demo_22, 2026-12-03). 팔이 닿지 않는 박스(베이스에서 _REACH_XY 밖)는 다른 후보가 있으면 뺀다."""
        pos = self.raw.sim.data.geom_xpos
        gids = self._nut_box_geoms()
        handle = min(gids, key=lambda g: np.linalg.norm(pos[g] - s["handle"]))
        gids = [g for g in gids if g != min((g for g in gids if g != handle), key=lambda g: np.linalg.norm(pos[g] - s["handle"]))]
        base = self.raw.robots[0].base_pos[:2]
        gids = [g for g in gids if np.linalg.norm(pos[g][:2] - base) < _REACH_XY] or gids
        if handle not in gids:
            handle = gids[0]
        peg = np.vstack(s["peg_boxes"])
        def clearance(g):
            p, bar = self._box_grasp(g)
            if p[2] + _HAND_BOTTOM_DZ > _PEG_TOP_Z + _HAND_PEG_MARGIN:
                return np.inf  # 손 몸통이 peg 윗면보다 높다
            return hand_peg_gap(p[:2], bar + _HALF_PI, peg)
        if clearance(handle) > _HAND_PEG_MARGIN:
            return handle
        return max((g for g in gids if g != handle), key=clearance, default=handle) \
            if max(clearance(g) for g in gids) > _HAND_PEG_MARGIN else max(gids, key=clearance)

    def _approach_z(self, s, target_xy, z):
        """지금 그리퍼 xy에서 target_xy로 가는 직선이 peg 가까이(손 반폭 + 여유)를 지나면 peg 윗면 위로 띄운다."""
        if not self.avoid_peg:
            return z
        a, b, c = s["grip"][:2], np.asarray(target_xy), s["peg"][:2]
        ab = b - a
        t = np.clip(np.dot(c - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
        near = np.linalg.norm(a + t * ab - c) < _HAND_HALF[0]
        # 거의 도착했으면(2cm) 띄우지 않는다 — 잡을 점은 이미 손 그림자가 peg를 피하게 골랐다
        return max(z, _PEG_TOP_Z + _HAND_BOTTOM_DZ) if near and np.linalg.norm(ab) > 0.02 else z

    def _rot(self, s):
        """그리퍼를 수직 아래로 + 손가락 축이 핸들 막대와 직교하게 만드는 delta 회전.

        yaw만 맞추면 안 된다 — 정책이 실패한 자세는 손목이 기울어져 있는 경우가 많고,
        그 상태로 내려가면 손가락이 핸들을 비껴 지나가 빈손으로 닫힌다(2026-09-17 실측,
        무작위 액션 60스텝으로 흐트러뜨린 20개 시드: yaw만 제어 7/20 -> 자세 전체 제어 20/20).
        """
        if self.regrasp and self._mode in ("direct", "pull"):
            return rot_delta_to(s["R"], self._grasp_R(s), self.rot_cap)
        finger = self._grasp_target(s)[1] if self.avoid_peg else np.arctan2(*(s["handle"] - s["nut"])[[1, 0]]) + _HALF_PI
        cur_angle = yaw_of(s["R"])
        # 손가락 축은 180° 대칭이라 뒤집힌 해 중 가까운 쪽을 목표로 잡는다.
        yaw = cur_angle + _wrap_axis(finger - cur_angle)
        return rot_delta_toward(s["R"], yaw, self.rot_cap)

    def _drop_target_xy(self, s, clear=False):
        """지금 쥔 자세를 유지한 채 너트 중심이 peg 위로 가는 그리퍼 xy.

        clear면 너트가 peg 윗면보다 낮은 동안 너트 목표를 peg 중심에서 _PEG_CLEAR_R 떨어진 점으로 둔다
        (대각선으로 오르며 다가가다가 peg에 걸리지 않게)."""
        nut_xy = s["peg"][:2]
        off = s["nut"][:2] - s["peg"][:2]
        d = float(np.linalg.norm(off))
        if clear and s["nut"][2] < _PEG_TOP_CLEAR_Z and d > 1e-6:
            nut_xy = s["peg"][:2] + off / d * min(d, _PEG_CLEAR_R)
        return nut_xy + (s["grip"][:2] - s["nut"][:2])

    def _rot_to_peg(self, s):
        """너트 사각 구멍을 peg 단면에 맞추는 z축 회전(수직 자세 유지).

        구멍은 90° 대칭이라 목표 핸들 방향 후보가 넷이다. 90° 이내로 돌릴 수 있는 후보 중 핸들이 로봇 베이스
        쪽을 향하는 것을 고른다. 90° 제한을 풀면 120°쯤 돌리는 시드에서 너트가 손가락 안에서 미끄러져(손목 128° 돌 때
        너트 87°) 각도를 못 맞춘 채 꽂다 peg 윗면에 걸렸다(정상 시작 20시드 20→17, 2026-12-02) — 가장 가까운 해를 고르면 핸들이 바깥(+x)을 향할 때 그리퍼가 peg 너머 5.4cm까지
        나가야 해서 팔이 닿지 않아 처지고 너트가 peg 윗면에 걸렸다(2026-12-01, 20시드 중 3개).
        손목 관절 한계(여유 _WRIST_MARGIN)를 넘는 후보는 뺀다(손목각 변화 ≈ -그리퍼 yaw 변화, 실측). 바깥을 향하는 후보만 남으면 돌리지 않는다.
        목표는 한 번 정하면 release까지 고정한다(돌면서 후보가 바뀌어 왔다 갔다 하지 않게).
        쥔 채로 빨리 돌리면 막 들린 너트가 손가락에서 빠진다(rot_cap 0.4 = 11°/step에서 실측) — _CARRY_ROT_CAP으로 천천히."""
        nut_yaw = np.arctan2(*(s["handle"] - s["nut"])[[1, 0]])
        if self._peg_yaw is None:
            R_peg = self.raw.sim.data.body_xmat[self.raw.peg1_body_id].reshape(3, 3)
            to_base = self.raw.robots[0].base_pos[:2] - s["peg"][:2]
            cands = [yaw_of(R_peg) + k * _HALF_PI for k in range(4)]
            d = lambda c: (c - nut_yaw + np.pi) % (2 * np.pi) - np.pi
            w, lo, hi = s["wrist"]
            near = [c for c in cands if abs(d(c)) <= _HALF_PI + 1e-6]
            ok = [c for c in near if lo + _WRIST_MARGIN < w - d(c) < hi - _WRIST_MARGIN]
            to_base = to_base / np.linalg.norm(to_base)
            toward = lambda c: np.cos(c) * to_base[0] + np.sin(c) * to_base[1]   # 핸들 방향과 베이스 방향의 cos
            best = max(ok, key=toward) if ok else None
            # 남는 후보가 모두 바깥(베이스 방향에서 120° 넘게)이면 맞추지 않는다(기존 오라클처럼 돌리지 않고 꽂는다) — 바깥 후보로 돌리면 팔이
            # 닿지 않아 실패했다(개입 시작 상태 5/135, 기존 오라클은 이 5개 성공, 2026-12-02)
            self._peg_yaw = best if best is not None and toward(best) > -0.5 else np.nan
        if self.regrasp and self._level:
            # 쥔 자세가 기울었어도(기운 손잡이·기울인 접근) 너트를 수평 + 핸들 방향 목표로: 그리퍼 목표 = 너트 목표 · (너트→그리퍼 상대 자세)
            Rn = self._nut_R()
            h = Rn.T @ (s["handle"] - s["nut"])
            yaw_t = nut_yaw if np.isnan(self._peg_yaw) else self._peg_yaw
            psi = yaw_t - np.arctan2(h[1], h[0])
            Rt = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1.0]])
            if Rn[2, 2] < 0:  # 너트가 뒤집혀 쥐였으면 뒤집힌 수평으로
                Rt = Rt @ np.diag([1.0, -1.0, -1.0])
            delta, ang = rot_delta_to(s["R"], Rt @ Rn.T @ s["R"], _CARRY_ROT_CAP)
            return delta, ang
        if np.isnan(self._peg_yaw):
            return np.zeros(3), 0.0
        err = (self._peg_yaw - nut_yaw + np.pi) % (2 * np.pi) - np.pi
        return rot_delta_toward(s["R"], yaw_of(s["R"]) + err, _CARRY_ROT_CAP)

    def __call__(self, step, obs_raw):
        s = self._state()
        nut_v = 0.0 if self._prev_nut is None else float(np.linalg.norm(s["nut"] - self._prev_nut))  # m/step
        self._prev_nut = s["nut"].copy()
        action = np.zeros(7, dtype=np.float32)
        action[6] = _GRIPPER_OPEN
        self._t += 1
        timed_out = self._t >= _TIMEOUT[self.phase]
        # blend: 전환 문턱 (기본, 느슨) — 다음 단계가 같은 목표를 계속 보정한다
        b = self.blend

        if self.phase == "release" and self.keep_grasp and self.attempts == 0 and self._t == 1 and self._holding():
            self._go("lift")  # 넘겨받은 첫 스텝에 이미 쥐고 있다 → 놓지 않는다
            if self.regrasp:  # 손잡이면 그대로 꽂고, 몸통이면 끌어오기로 쓴 뒤 손잡이를 다시 잡는다
                self._mode = "direct" if self._holding([_HANDLE_GEOM]) else "pull"
                self._level = self._nut_normal()[2] < np.cos(np.deg2rad(10))
            action[6] = _GRIPPER_CLOSE

        elif self.phase == "give_up":  # 불가: 너트 어디에도 팔이 닿지 않는다 — 멈춘다
            pass

        elif self.phase == "release":  # 뭘 쥐고 있든 놓고 떨어진 게 안정될 때까지 대기
            if timed_out:
                self.attempts += 1
                self._go("clear")

        elif self.phase == "clear":  # 물체 위에서 벗어나 안전 높이로
            if self._clear_nut_z is None:
                self._clear_nut_z = s["nut"][2]
            # 손가락을 고리 안에 넣은 채 넘겨받으면 손을 열어도(쥐지 않아도) 너트가 손을 따라 올라오고, 닫아도 빠지지 않았다 —
            # 물리 엔진의 끼임으로 보고 멈춘다(glitch). 예전엔 그 너트를 쫓아 1.7m까지 올라갔다(time/demo_43, 2026-12-08)
            if self.regrasp and s["nut"][2] > self._clear_nut_z + 0.02 and not self._holding():
                self.glitch = True
                self._go("give_up")
                return action
            action[:3] = self._move(s["grip"], [s["grip"][0], s["grip"][1], self.carry_z])
            # blend: 너트보다 확실히 위면 충분하다 — 나머지 높이는 align이 대각선으로 맞춘다
            # regrasp: 너트가 아직 움직이면(떨어지는 중) 기다린다 — 매달린 너트 위치로 계획했다가 떨어져 빗나갔다(time/demo_43)
            settled = not self.regrasp or nut_v < 0.001
            if ((s["grip"][2] > s["nut"][2] + self.hover_dz if b else s["grip"][2] > self.carry_z - 0.01) and settled) or timed_out:
                self._go("align")

        elif self.phase == "align":  # 핸들(avoid_peg면 고른 박스) 바로 위 + yaw 정렬
            tgt = self._grasp_target(s)[0]
            if self._mode in ("infeasible", "give_up"):
                self.infeasible = self._mode == "infeasible"
                self._go("give_up")
                return action
            # 팔을 편 채 수직으로 먼저 오르게 하면 팔꿈치가 한계(완전히 편 자세)에 갇혔다(time/demo_24) — 대각선 그대로, 높이만 올린다
            if self.regrasp:  # 접근 축 반대쪽으로 hover_dz 떨어진 점(수직이면 기존과 같다)
                tgt = tgt - self._approach_vec() * self.hover_dz - np.array([0, 0, self.hover_dz if b else 0.0])
                # 관절 경로 목표는 손끝 경로와 같은 hover 점(blend면 위로 hover_dz 더) — 잡을 점 자체로 두면 관절 보간이 너트를 쓸고 내려갔다
                hover = tgt + np.array([0.0, 0.0, self.hover_dz if b else 0.0])
                if (self.joint_align or self._grasp_gid in self._plan_sol) and self._align_joint(s, hover, action):
                    return action
            z = self._approach_z(s, tgt[:2], tgt[2] + self.hover_dz if b else self.carry_z)
            action[:3] = self._move(s["grip"], [tgt[0], tgt[1], z])
            action[3:6], rot_err = self._rot(s)
            xy_err = np.linalg.norm(s["grip"][:2] - tgt[:2])
            if self.regrasp:
                timed_out = self._overdue(timed_out, s["grip"])
            if self.regrasp and self._stuck(timed_out, xy_err):
                return action
            if (xy_err < (0.015 if b else 0.005) and rot_err < (0.1 if b else 0.05)) or timed_out:
                self._go("descend")

        elif self.phase == "descend":  # 핸들 높이까지 하강(정렬은 계속 유지)
            tgt = self._grasp_target(s)[0]
            n = -self._approach_vec() if self.regrasp else np.array([0.0, 0.0, 1.0])
            if self.plan and self._grasp_gid in self._plan_sol:
                self._ctrl.initial_joint = self._plan_sol[self._grasp_gid][2].copy()
            action[:3] = self._move(s["grip"], tgt + n * self.grasp_dz)
            action[3:6], _ = self._rot(s)
            # grip site는 손가락 끝보다 ~1.2cm 위라 핸들 높이까지 완전히 내려가진 못한다 —
            # 목표를 못 맞추고 타임아웃을 다 쓰는 걸 막으려고 여유를 두고 끊는다(2026-09-17).
            if self.regrasp:
                timed_out = self._overdue(timed_out, s["grip"])
            if self.regrasp and self._stuck(timed_out, float(np.linalg.norm(s["grip"] - (tgt + n * self.grasp_dz)))):
                return action
            if (s["grip"] - tgt) @ n < (self._plan_sol[self._grasp_gid][3] if self._grasp_gid in self._plan_sol else 0.015) or timed_out:
                self._go("grasp")

        elif self.phase == "grasp":
            action[6] = _GRIPPER_CLOSE
            if timed_out:
                self._go("lift")
                # 손잡이를 쥐고 들면 너트가 무게로 몇 도 처진다 — 그건 두고, 크게 기운 채 쥔 경우만 수평으로 되돌린다
                self._level = self.regrasp and self._nut_normal()[2] < np.cos(np.deg2rad(10))
                # 손잡이를 노렸는데 몸통이 잡혔다 — 그대로 꽂으면 손잡이 기준 실패다. 끌어오기로 쓰고 다시 잡는다(time/demo_21)
                if self.regrasp and self._mode == "direct" and not self._holding([_HANDLE_GEOM]) and self._holding():
                    self._mode = "pull"

        elif self.phase == "lift":
            action[:3] = self._move(s["grip"], [s["grip"][0], s["grip"][1], self.carry_z])
            action[6] = _GRIPPER_CLOSE
            # peg 윗면(0.95)보다 높이 떴다 = 제대로 쥐었다. blend면 확실히 들린(0.9) 뒤 수평 이동을 시작한다 —
            # over_peg도 carry_z로 계속 오르고, peg까지 가는 동안 윗면을 넘는다.
            # 바닥(너트 중심 0.83)에서 2cm 뜬 뒤에만 돌린다 — 닿은 채로 돌리면 너트를 바닥에 끌며 비튼다(2026-12-01 사용자)
            if self.align_peg and s["nut"][2] > _NUT_LIFTED_Z and self._mode != "pull":
                action[3:6], _ = self._rot_to_peg(s)
            # blend: 0.87(4cm)에서 peg 쪽으로 출발. 0.85에서 출발하면 덜 단단히 쥔 시드에서 수평 가속에 너트가 빠졌다(2026-12-01)
            if self._lift_z0 is None:
                self._lift_z0 = s["nut"][2]
            # regrasp: 기운 너트는 중심이 이미 0.87보다 높아 쥐지도 않은 채 넘어갔다(time/demo_49·55·60) — 쥐고, 2cm 넘게 들렸을 때만
            lifted = s["nut"][2] > (0.87 if b else 0.95) and (
                not self.regrasp or (self._holding() and (s["nut"][2] > self._lift_z0 + 0.02 or s["nut"][2] > _PEG_TOP_CLEAR_Z)))
            # 이미 peg 윗면보다 높이 쥔 채 넘겨받으면 2cm 더 들 일이 없다 — 예전엔 운반 높이에서 시간 초과 → release → 다시 lift를
            # 끝없이 되풀이했다(실패 상태 27/90, 2026-12-14)
            if lifted:
                self._ever_held = True
                self._lift_z0 = None
                self._go("pull_move" if self._mode == "pull" else "over_peg")
            elif timed_out:  # 못 쥐었거나 놓쳤다 → 처음부터 재시도
                self._lift_z0 = None
                self._go("release")

        elif self.phase in ("over_peg", "insert", "pull_move", "pull_down") and s["nut"][2] < _NUT_LIFTED_Z - 0.01 and s["grip"][2] > s["nut"][2] + 0.04:
            self._go("release")  # 옮기다 너트를 놓쳤다(바닥에 있고 그리퍼는 위) → 처음부터

        elif self.phase == "pull_move":  # 쥔 채 peg에서 떨어진 자리 위로(너트가 peg 윗면을 넘는 높이)
            spot = self._drop_spot(s)
            g = spot + (s["grip"][:2] - s["nut"][:2])
            # peg에 걸친 너트만 peg 윗면 위로 넘긴다 — 떨어져 있으면 바닥에서 살짝(1cm) 뜬 채 옮긴다
            near = np.linalg.norm(s["nut"][:2] - s["peg"][:2]) < _PEG_CLEAR_R or self._pulls >= 1
            nut_z = (max(_PEG_TOP_CLEAR_Z, s["nut"][2]) if near else _NUT_LIFTED_Z) if self.local_pull else _CARRY_NUT_Z
            action[:3] = self._move(s["grip"], [g[0], g[1], s["grip"][2] + (nut_z - s["nut"][2])])
            action[6] = _GRIPPER_CLOSE
            if np.linalg.norm(s["nut"][:2] - spot) < 0.02 or timed_out:
                self._go("pull_down")

        elif self.phase == "pull_down":  # 바닥 바로 위까지 내려놓는다(너트 중심 0.83 + 1.5cm)
            # 바닥(너트 중심 0.83)까지 — 1.5cm 띄운 채 놓으면 떨어지며 기운 너트가 손가락에 얹혔다(glitch)
            action[:3] = self._move(s["grip"], [s["grip"][0], s["grip"][1], s["grip"][2] + ((0.832 if self.local_pull else 0.845) - s["nut"][2])])
            action[6] = _GRIPPER_CLOSE
            if s["nut"][2] < (0.836 if self.local_pull else 0.85) or timed_out:
                self._pulls += 1
                self._blocked = set()  # 너트가 옮겨졌다 — 막힌 접근도 다시 본다
                self._go("open")
                self._from_pull = True

        elif self.phase == "over_peg":
            target_xy = self._drop_target_xy(s, clear=b)
            # blend: 운반 높이는 너트가 peg 윗면을 막 넘는 높이 — carry_z(1.02)로 높이 올렸다 내리는 아치를 없앤다
            z = s["grip"][2] + (_CARRY_NUT_Z - s["nut"][2]) if b else self.carry_z
            action[:3] = self._move(s["grip"], [target_xy[0], target_xy[1], z])
            action[6] = _GRIPPER_CLOSE
            yaw_ok = True
            if self.align_peg:
                action[3:6], yaw_err = self._rot_to_peg(s)
                yaw_ok = yaw_err < (0.1 if self._level else 0.05)  # _level이면 기울기까지 포함한 전체 각
            if (np.linalg.norm(s["nut"][:2] - s["peg"][:2]) < (0.01 if b else 0.005) and yaw_ok) or timed_out:
                self._go("insert")

        elif self.phase == "insert":  # xy는 계속 보정하면서 peg를 타고 내려간다
            target_xy = self._drop_target_xy(s)
            action[:3] = self._move(s["grip"], [target_xy[0], target_xy[1], self.insert_z])
            action[6] = _GRIPPER_CLOSE
            if self.align_peg:
                action[3:6], _ = self._rot_to_peg(s)
            if s["grip"][2] < self.insert_z + 0.01 or timed_out:
                self._go("open")

        elif self.phase == "open":
            if self._from_pull and self._t >= (_PULL_OPEN_STEPS if self.local_pull else _TIMEOUT["open"]):  # 놓고 바로 위로 조금만 비켜 다시 판정 — retreat(1.06m)까지 올랐다 내려오지 않는다
                self._from_pull = False
                self._go("release")
                self.attempts += 1
                self._go("clear")
            elif timed_out and not self._from_pull:
                self._go("retreat")

        elif self.phase == "retreat":  # 성공 판정(r_reach<0.6)에 필요 — 충분히 물러난다
            action[:3] = self._move(s["grip"], [s["grip"][0], s["grip"][1], self.retreat_z])
            if timed_out:
                self._go("release")  # 여기까지 왔는데 성공이 아니면 통째로 재시도

        return action


def restore_exact(env, state, actions=None):
    """저장된 sim 상태로 정확히 되돌린다 — scratch/oracle_smooth/classify.py restore()에서 옮김(2026-12-03).

    reset_to는 qpos/qvel만 되돌린다. 솔버 warmstart·ctrl·act, 그리퍼 명령 누적값, 컨트롤러 목표가 남으면
    앞 에피소드 영향이 이어진다(각 줄이 측정된 누출 하나를 막는다)."""
    raw = env.env
    sim = raw.sim
    obs = env.reset_to({"states": state})
    sim.data.qacc_warmstart[:] = 0
    sim.data.ctrl[:] = 0  # 마지막 토크도 상태 밖이라 forward 결과·warmstart를 바꾼다
    if sim.model.na:
        sim.data.act[:] = 0
    sim.forward()
    for r in raw.robots:
        for arm in r.arms:  # 그리퍼 명령 누적값은 기록된 액션의 마지막 열로 다시 적분한다 — 0이면 쥐던 손이 풀린다
            g = r.gripper[arm]
            g.current_action = np.zeros(g.dof)
            for a in ([] if actions is None else actions):
                g.format_action(a[-1:])
        for c in r.part_controllers.values():  # reset_goal은 낡은 ref_pos를 쓰므로 update(force) 먼저
            c.update(force=True)
            mode = getattr(c, "_goal_update_mode", None)
            c.reset_goal(**({"goal_update_mode": mode} if mode else {}))
    sim.forward()
    sim.data.qacc_warmstart[:] = 0
    return obs
