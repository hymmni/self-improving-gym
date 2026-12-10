"""ScriptedFailureIntervention 상태 머신 + 오라클 자세 정렬 계산 검증.

cv2/robosuite 없이 돌아야 한다 - render()의 그리기 로직과 오라클의 sim 읽기(_state)는
실제 시뮬레이터가 있어야 의미가 있으므로 여기선 빼고, 키 입력을 상태로 바꾸는
_handle_key()/__call__ 위임과, 오라클에서 유일하게 까다로운 계산인 _rot()만 검증한다.
(오라클 전체의 성공률은 서버에서 실측한다 - square_oracle.py 상단 참고.)
"""

import numpy as np

from square_assembly.runners.scripted_intervention import ScriptedFailureIntervention
from square_assembly.runners.square_oracle import SquareAssemblyOracle


class _StubOracle:
    """호출될 때마다 고정 액션을 돌려주는 가짜 오라클."""

    def __init__(self):
        self.calls = 0
        self.resets = 0
        self.phase = "stub"

    def reset(self):
        self.resets += 1

    def __call__(self, step, obs_raw):
        self.calls += 1
        return np.ones(7, dtype=np.float32)


def _make(**kwargs):
    oracle = _StubOracle()
    return ScriptedFailureIntervention(oracle, **kwargs), oracle


def test_no_trigger_means_policy_runs():
    interv, oracle = _make()
    for step in range(5):
        assert interv(step, {}) is None
    assert oracle.calls == 0


def test_trigger_hands_control_to_oracle_and_never_gives_it_back():
    interv, oracle = _make()
    interv.trigger()

    for step in range(10):
        action = interv(step, {})
        assert action is not None  # 정책에 돌려주지 않는다
    assert oracle.calls == 10
    assert interv.num_triggers == 1


def test_repeated_trigger_counts_once():
    interv, _ = _make()
    interv._handle_key(ord("s"))
    interv._handle_key(ord("s"))
    assert interv.num_triggers == 1


def test_reset_clears_state_and_resets_oracle():
    interv, oracle = _make()
    interv.trigger()
    interv._handle_key(ord("q"))
    assert interv.should_end()

    interv.reset()
    assert not interv.should_end()
    assert interv.num_triggers == 0
    assert interv(0, {}) is None  # 트리거도 풀린다
    assert oracle.resets == 1


def test_handle_key_ignores_unrelated_keys():
    interv, _ = _make(trigger_key="s", quit_key="q")
    interv._handle_key(ord("x"))
    assert interv(0, {}) is None
    assert not interv.should_end()


def _oracle():
    return SquareAssemblyOracle(env=object())


def _state(R, handle_dir=0.0):
    """핸들 막대가 handle_dir 방향인 상황. _rot()은 handle-nut 방향과 R만 본다."""
    return {"R": np.asarray(R, dtype=float),
            "nut": np.zeros(3),
            "handle": np.array([np.cos(handle_dir), np.sin(handle_dir), 0.0]) * 0.054}


# 열 = [손가락 축, y, 접근 축]. 수직 아래를 보고 손가락 축이 월드 x인 자세.
_DOWN_X = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
# 같은 자세에서 손가락 축만 월드 y로 돌린 것(= 핸들이 x 방향일 때의 정답 자세)
_DOWN_Y = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def test_rot_is_zero_when_already_perpendicular_to_handle():
    action, angle = _oracle()._rot(_state(_DOWN_Y, handle_dir=0.0))
    assert angle < 1e-6
    np.testing.assert_allclose(action, 0.0, atol=1e-9)


def test_rot_turns_90deg_about_z_when_fingers_are_parallel_to_handle():
    action, angle = _oracle()._rot(_state(_DOWN_X, handle_dir=0.0))
    assert abs(angle - np.pi / 2) < 1e-6
    np.testing.assert_allclose(action[:2], 0.0, atol=1e-9)  # z축 회전만
    assert abs(action[2]) == 0.4  # rot_cap으로 잘림


def test_rot_corrects_a_tilted_wrist_not_just_yaw():
    """정렬된 yaw라도 손목이 기울면 x/y 성분으로 세워야 한다 - 이걸 안 해서 잡기에
    실패했던 회귀(2026-09-17)."""
    t = np.deg2rad(30)
    tilt = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    action, angle = _oracle()._rot(_state(tilt @ _DOWN_Y, handle_dir=0.0))
    assert abs(angle - t) < 1e-6
    assert np.abs(action[:2]).max() > 0.05


def test_profile_ramps_setpoint_speed_and_stops_at_target():
    """모션 프로파일(2026-12-01): 기준점 속도가 a_max씩 오르고, v_max를 넘지 않고, 목표에서 멈춘다."""
    orc = SquareAssemblyOracle(env=object(), profile=(0.006, 0.0006))
    cur, target = np.zeros(3), np.array([0.0, 0.0, 0.1])
    sps = [orc._step_setpoint(cur, target).copy() for _ in range(60)]
    v = np.diff(np.vstack([cur, *sps])[:, 2])
    assert abs(v[0] - 0.0006) < 1e-9 and abs(v[1] - 0.0012) < 1e-9   # 가속 구간
    assert v.max() <= 0.006 + 1e-9 and np.all(np.abs(np.diff(v)) <= 0.0006 + 1e-9)
    np.testing.assert_allclose(sps[-1], target, atol=1e-6)              # 넘치지 않고 도착


def test_drop_target_keeps_low_nut_outside_peg_clearance():
    """blend 경로(2026-12-01): 너트가 peg 윗면보다 낮으면 peg 중심에서 _PEG_CLEAR_R 밖을 목표로, 높으면 peg 위로."""
    from square_assembly.runners.square_oracle import _PEG_CLEAR_R
    s = {"peg": np.array([0.2, 0.1, 0.85]), "nut": np.array([-0.1, 0.1, 0.9]), "grip": np.array([-0.05, 0.1, 0.92])}
    low = _oracle()._drop_target_xy(s, clear=True)
    np.testing.assert_allclose(low, [0.2 - _PEG_CLEAR_R + 0.05, 0.1])
    s["nut"][2] = 1.0
    np.testing.assert_allclose(_oracle()._drop_target_xy(s, clear=True), [0.25, 0.1])


def test_rot_to_peg_picks_handle_toward_robot_base():
    """peg 단면에 맞추는 90° 대칭 해 중, 90° 이내 회전으로 핸들이 로봇 베이스(-x) 쪽을 향하는 해를 고른다.
    핸들이 +x에서 30° 돌아 있으면 가까운 해(0°, 30° 회전)는 바깥을 향해 팔이 닿지 않으므로 90°(60° 회전)를 고른다."""
    class _Raw:
        peg1_body_id = 0
        robots = [type("R", (), {"base_pos": np.array([-0.56, 0.0, 0.9])})()]
        class sim:
            class data:
                body_xmat = np.eye(3).reshape(1, 9)
    a = np.deg2rad(30)
    s = {"R": _DOWN_X, "nut": np.zeros(3), "peg": np.array([0.2, 0.1, 0.85]),
         "handle": np.array([np.cos(a), np.sin(a), 0.0]) * 0.054, "wrist": np.array([0.0, -2.9, 2.9])}
    orc = SquareAssemblyOracle(env=_Raw())
    _, angle = orc._rot_to_peg(s)
    assert abs(orc._peg_yaw - np.pi / 2) < 1e-6 and abs(angle - np.deg2rad(60)) < 1e-6
    # 손목이 하한 근처라 +60° 회전(손목 -60°)이 한계를 넘으면 그 후보는 빠지고, 남는 0°는 바깥(+x)을 향하므로
    # 맞추지 않는다(회전 0, 오차 0으로 바로 꽂으러 간다)
    s["wrist"] = np.array([-1.9, -2.9, 2.9])
    orc = SquareAssemblyOracle(env=_Raw())
    action, err = orc._rot_to_peg(s)
    assert np.isnan(orc._peg_yaw) and err == 0.0
    np.testing.assert_allclose(action, 0.0)


def test_rot_to_peg_wrist_margin_admits_candidate_just_inside_limit():
    """손목 여유 _WRIST_MARGIN(2026-12-02): 회전 후 손목이 한계 0.19rad 안쪽이면 후보로 남는다(예전 0.2는 뺐다 -
    개입 시작 상태 12/135에서 바깥 후보만 남아 팔이 닿지 않았다)."""
    class _Raw:
        peg1_body_id = 0
        robots = [type("R", (), {"base_pos": np.array([-0.56, 0.0, 0.9])})()]
        class sim:
            class data:
                body_xmat = np.eye(3).reshape(1, 9)
    a = np.deg2rad(-22)                                   # 핸들 +x에서 -22°: 후보 0°(바깥)와 -90°(68° 회전)
    s = {"R": _DOWN_X, "nut": np.zeros(3), "peg": np.array([0.23, 0.1, 0.85]),
         "handle": np.array([np.cos(a), np.sin(a), 0.0]) * 0.054,
         "wrist": np.array([2.897 - 0.19 - np.deg2rad(68), -2.897, 2.897])}
    orc = SquareAssemblyOracle(env=_Raw())
    orc._rot_to_peg(s)
    assert abs((orc._peg_yaw + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi) < 1e-6   # -90° (= 270°)


def test_hand_peg_gap_depends_on_finger_axis():
    """avoid_peg(2026-12-03): 손 그림자는 손가락 축으로 ±11cm라, peg가 손가락 축 방향 9cm에 있으면 겹치고(음수)
    수직 방향 9cm면 떨어져 있다(양수)."""
    from square_assembly.runners.square_oracle import hand_peg_gap
    peg = np.array([[x, y] for x in (0.074, 0.106) for y in (-0.016, 0.016)])   # 중심 (0.09, 0), 반폭 1.6cm
    assert hand_peg_gap(np.zeros(2), 0.0, peg) < 0                      # 손가락 축 = x → peg 쪽
    assert abs(hand_peg_gap(np.zeros(2), np.pi / 2, peg) - (0.074 - 0.045)) < 1e-9   # 손가락 축 = y


def test_approach_z_lifts_only_when_path_passes_peg():
    """avoid_peg: 그리퍼→잡을 점 직선이 peg 가까이를 지나면 peg 윗면 + 손 아랫면 높이 위로, 아니면 그대로."""
    from square_assembly.runners.square_oracle import _HAND_BOTTOM_DZ, _PEG_TOP_Z
    orc = SquareAssemblyOracle(env=object(), avoid_peg=True)
    s = {"grip": np.array([0.28, 0.12, 0.92]), "peg": np.array([0.23, 0.1, 0.85])}
    assert orc._approach_z(s, [0.14, 0.12], 0.89) == _PEG_TOP_Z + _HAND_BOTTOM_DZ   # peg를 가로지른다
    s["grip"] = np.array([0.0, 0.4, 0.92])
    assert orc._approach_z(s, [0.0, 0.3], 0.89) == 0.89                             # peg에서 멀다


def test_rot_delta_to_turns_toward_any_target_frame():
    """regrasp(2026-12-04): 기운 접근·너트 수평 맞춤에 쓰는 일반 회전 — 같으면 0, 아니면 남은 각을 돌려준다."""
    from square_assembly.runners.square_oracle import rot_delta_to
    action, angle = rot_delta_to(_DOWN_X, _DOWN_X, 0.4)
    assert angle < 1e-6 and np.allclose(action, 0.0)
    t = np.deg2rad(20)   # 접근 축을 y축으로 20° 기울인 목표
    tilt = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    action, angle = rot_delta_to(_DOWN_X, tilt @ _DOWN_X, 1.0)
    assert abs(angle - t) < 1e-6
    np.testing.assert_allclose(action, [0, t / 0.5, 0], atol=1e-9)   # y축 회전, OSC 스케일 0.5rad


def test_random_delay_hands_over_at_drawn_step_and_records_it():
    interv, oracle = _make(random_delay=True, max_steps=100)
    for t in range(10):
        assert interv(t, {}) is None
    interv.trigger()                       # t_press = 10
    t0 = interv.delay_events[-1]["t0"]
    assert 10 <= t0 < 100
    for t in range(10, t0):
        assert interv(t, {}) is None       # 지연 중엔 정책이 몬다
    assert interv(t0, {}) is not None and oracle.calls == 1
    rec = interv.delay_record()
    assert (rec["t_press"], rec["t0"], rec["ended_during_delay"]) == (10, t0, False)


def test_random_delay_second_press_cancels():
    interv, _ = _make(random_delay=True, max_steps=100)
    interv(0, {})
    interv.trigger()
    interv.trigger()
    assert all(interv(t, {}) is None for t in range(1, 200))
    assert interv.delay_record()["t0"] == -1 and interv.delay_events[0]["status"] == "cancelled"


def test_oracle_step_cap_ends_episode():
    interv, _ = _make(oracle_max_steps=3)
    interv.trigger()
    for t in range(3):
        assert not interv.should_end()
        interv(t, {})
    assert interv.should_end()


def test_redo_needs_previous_episode_and_enter_confirmation():
    interv, _ = _make()
    interv._handle_key(ord("u"))
    assert not interv._confirm_redo            # 다시 모을 에피소드가 없다
    interv.redo_label = "demo_3 (success, 200 steps)"
    interv._handle_key(ord("u"))
    interv._handle_key(ord("x"))               # 다른 키 = 취소
    assert not interv.redo_requested and not interv._confirm_redo
    interv._handle_key(ord("u"))
    interv._handle_key(255)                    # 키 없음은 무시
    interv._handle_key(13)
    assert interv.redo_requested and interv.should_end()
    interv.reset()
    assert not interv.redo_requested


def test_retry_rewinds_to_press_and_redraws_delay():
    interv, oracle = _make(random_delay=True, max_steps=100)
    for t in range(10):
        interv(t, {})
    interv.trigger()                       # t_press = 10
    t0 = interv.delay_events[-1]["t0"]
    for t in range(10, t0 + 5):
        interv(t, {})                      # 오라클이 넘겨받아 몇 스텝 몬다
    interv._handle_key(ord("r"))
    assert interv.pop_rewind(t0 + 5) == 10 and oracle.resets == 1
    assert interv.pop_rewind(10) is None   # 요청은 한 번만
    assert interv.delay_events[0]["status"] == "retried"
    new = interv.delay_events[-1]
    assert (new["t_press"], new["status"]) == (10, "pending")
    assert interv(10, {}) is None or new["t0"] == 10   # 정책 구간부터 다시
    assert interv.delay_record()["t_press"] == 10


def test_retry_without_press_does_nothing():
    interv, _ = _make(random_delay=True, max_steps=100)
    interv(0, {})
    interv._handle_key(ord("r"))
    assert interv.pop_rewind(5) is None


def test_fast_forward_only_while_takeover_pending():
    interv, _ = _make(random_delay=True, max_steps=100)
    interv(0, {})
    assert not interv.fast_forward
    interv.trigger()
    assert interv.fast_forward
    t0 = interv.delay_events[-1]["t0"]
    for t in range(1, t0 + 1):
        interv(t, {})
    assert not interv.fast_forward          # 넘겨받은 뒤엔 다시 실시간


def test_retry_ignored_while_takeover_pending():
    interv, _ = _make(random_delay=True, max_steps=100)
    for t in range(10):
        interv(t, {})
    interv.trigger()
    interv._handle_key(ord("r"))
    assert interv.pop_rewind(11) is None and interv.delay_events[-1]["status"] == "pending"
