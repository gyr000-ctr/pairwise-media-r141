"""题面硬约束测试：帧表解析式、三策略、帧事件（每帧一次）、
缓动混合权重和为 1、策略切换不跳变、乒乓回折不越界、性能 400ms、
非法帧数 / 非法策略可区分报错。

这些用例与 README 题面的每条约束一一对应；下游验收脚本也可按
``pytest tests/test_subuv_constraints.py -q`` 单独运行。
"""

import ast
import math
import os
import sys
import time

import pytest

import subuv
from subuv import (
    SubUv,
    InvalidFrameCountError,
    InvalidModeError,
    InvalidFrameIndexError,
    InvalidTimeError,
    InvalidEasingError,
    ease_curve,
    EASINGS,
    MODES,
)

FPS = 10.0


# ---------------------------------------------------------------------- #
# 独立参考公式（测试侧自己写一遍，不调用实现的 map_frame）
# ---------------------------------------------------------------------- #
def ref_loop(k, n):
    return k % n


def ref_pingpong(k, n):
    if n <= 1:
        return 0
    period = 2 * (n - 1)
    q = k % period
    return q if q < n else period - q


def ref_once(k, n):
    if k <= 0:
        return 0
    if k >= n - 1:
        return n - 1
    return k


# ---------------------------------------------------------------------- #
# 1. 帧表索引子 UV 矩形，与解析式 <= 1e-12
# ---------------------------------------------------------------------- #
GRIDS = [(4, 4), (3, 4), (5, 1), (1, 7), (2, 3), (1, 1), (7, 5), (13, 2)]


@pytest.mark.parametrize("cols,rows", GRIDS)
def test_rect_index_matches_analytical_formula(cols, rows):
    s = SubUv(cols, rows, "loop")
    n = cols * rows
    assert s.frame_count == n and s.n == n
    table = s.rect_table()
    assert isinstance(table, tuple) and len(table) == n
    for i in range(n):
        c, r = i % cols, i // cols
        expect = (c / cols, r / rows, (c + 1) / cols, (r + 1) / rows)
        got = s.rect(i)
        assert isinstance(got, tuple) and len(got) == 4
        assert all(type(x) is float for x in got)
        for g, e in zip(got, expect):
            assert abs(g - e) <= 1e-12, (cols, rows, i, got, expect)
        # 帧表项与同一解析表达式逐位一致
        assert got == expect
        assert table[i] is got or table[i] == got


def test_rect_atlas_edges_and_tiling():
    s = SubUv(4, 4, "loop")
    assert s.rect(0) == (0.0, 0.0, 0.25, 0.25)
    assert s.rect(15) == (0.75, 0.75, 1.0, 1.0)
    for i in range(16):
        u0, v0, u1, v1 = s.rect(i)
        assert 0.0 <= u0 < u1 <= 1.0
        assert 0.0 <= v0 < v1 <= 1.0
    # 同行相邻帧左右边重合
    assert s.rect(0)[2] == s.rect(1)[0] == 0.25
    assert s.rect(2)[2] == s.rect(3)[0] == 0.75
    # 同列相邻行上下边重合
    assert s.rect(0)[3] == s.rect(4)[1] == 0.25
    assert s.rect(8)[3] == s.rect(12)[1] == 0.75
    assert s.rect(12)[3] == 1.0


def test_rect_is_deterministic_and_immutable_style():
    assert SubUv(4, 4).rect(1) == SubUv(4, 4).rect(1)
    r = SubUv(4, 4).rect(0)
    assert isinstance(r, tuple)
    with pytest.raises(TypeError):
        r[0] = 9.0  # tuple 不可变


@pytest.mark.parametrize("bad", [-1, 16, 99, 10 ** 9])
def test_rect_out_of_range_raises_distinct_index_error(bad):
    s = SubUv(4, 4, "loop")
    with pytest.raises(InvalidFrameIndexError):
        s.rect(bad)
    with pytest.raises(ValueError):  # 兼容只捕获 ValueError 的调用方
        s.rect(bad)


@pytest.mark.parametrize("bad", [1.0, 1.5, "0", True, False, None, [0]])
def test_rect_bad_type_raises(bad):
    s = SubUv(4, 4)
    with pytest.raises(ValueError):
        s.rect(bad)


# ---------------------------------------------------------------------- #
# 2. 非法帧数与非法策略可区分报错
# ---------------------------------------------------------------------- #
def test_bad_frame_count_and_bad_mode_are_distinguishable():
    for bad_cols, bad_rows in [(0, 4), (4, 0), (-1, 4), (4, -2),
                               (1.5, 4), (2.0, 4), ("4", 4), (True, 4),
                               (4, False), (None, 4)]:
        with pytest.raises(InvalidFrameCountError):
            SubUv(bad_cols, bad_rows, "loop")

    for bad_mode in ("bogus", "LOOP", "Loop", "", None, 1, ["loop"]):
        with pytest.raises(InvalidModeError):
            SubUv(4, 4, bad_mode)

    # 两类异常彼此独立、且都是 ValueError 子类（既有 _raises 仍成立）
    assert issubclass(InvalidFrameCountError, ValueError)
    assert issubclass(InvalidModeError, ValueError)
    assert not issubclass(InvalidModeError, InvalidFrameCountError)
    assert not issubclass(InvalidFrameCountError, InvalidModeError)

    with pytest.raises(InvalidFrameCountError, match="cols|帧数"):
        SubUv(0, 4, "loop")
    with pytest.raises(InvalidModeError, match="mode|策略"):
        SubUv(4, 4, "bogus")


def test_bad_easing_is_value_error_too():
    with pytest.raises(InvalidEasingError):
        SubUv(4, 4, "loop", easing="not-a-curve")
    s = SubUv(4, 4)
    with pytest.raises(InvalidEasingError):
        s.set_easing("nope")


@pytest.mark.parametrize("bad_t", [float("nan"), float("inf"), float("-inf")])
def test_frame_rejects_non_finite_time(bad_t):
    s = SubUv(4, 4, "loop")
    with pytest.raises(InvalidTimeError):
        s.frame(bad_t, FPS)
    with pytest.raises(InvalidTimeError):
        s.blend(bad_t, FPS)
    with pytest.raises(InvalidTimeError):
        s.update(bad_t, FPS)


@pytest.mark.parametrize("bad_fps", [0.0, -1.0, -0.5, float("nan"),
                                     float("inf"), "10", None])
def test_frame_rejects_bad_fps(bad_fps):
    s = SubUv(4, 4, "loop")
    with pytest.raises(InvalidTimeError):
        s.frame(0.5, bad_fps)


# ---------------------------------------------------------------------- #
# 3. 三种策略的帧序号与独立解析式一致
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("cols,rows", GRIDS)
@pytest.mark.parametrize("fps", [10.0, 3.0, 7.0])
def test_loop_sequence_matches_analytic(cols, rows, fps):
    n = cols * rows
    s = SubUv(cols, rows, "loop")
    for k in range(80):
        assert s.frame(k / fps, fps) == ref_loop(k, n)          # 帧边界
        assert s.frame((k + 0.5) / fps, fps) == ref_loop(k, n)  # 帧中段
        assert isinstance(s.frame(k / fps, fps), int)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 12, 16, 17, 31, 64, 100])
def test_pingpong_fold_never_out_of_bounds_and_matches_formula(n):
    s = SubUv(n, 1, "pingpong")  # 任意帧数都可用 cols=n, rows=1
    assert s.n == n
    period = 2 * (n - 1) if n > 1 else 1
    max_k = 4 * period + 5
    seq = []
    for k in range(max_k):
        f = s.frame(k / FPS, FPS)
        assert isinstance(f, int)
        assert 0 <= f < n, (n, k, f)
        assert f == ref_pingpong(k, n), (n, k, f, ref_pingpong(k, n))
        seq.append(f)
    # 回折确实发生：到达末帧后沿下行支严格递减回折到 1
    if n >= 3:
        top = seq.index(n - 1)
        assert seq[top + 1] == n - 2
        assert seq[top:top + n - 1] == list(range(n - 1, 0, -1))
    # 大量分数时刻（帧数不整除相位）同样不越界
    for k in range(300):
        f = s.frame((k + 0.371) / FPS, FPS)
        assert 0 <= f < n


def test_pingpong_known_sequence_n5():
    s = SubUv(5, 1, "pingpong")
    got = [s.frame(k / FPS, FPS) for k in range(9)]
    assert got == [0, 1, 2, 3, 4, 3, 2, 1, 0]


def test_once_clamps_and_holds_last_frame():
    s = SubUv(4, 4, "once")
    n = 16
    for k in range(-5, n + 12):
        assert s.frame(k / FPS, FPS) == ref_once(k, n)
    # 题面 smoke 中的两个标志性调用
    assert isinstance(SubUv(4, 4, "once").frame(99.0, 10.0), int)
    assert SubUv(4, 4, "once").frame(99.0, 10.0) == n - 1
    assert SubUv(4, 4, "once").frame(-10.0, 10.0) == 0
    assert s.frame(5.0, 10.0) == n - 1  # p=50，早已播完


def test_smoke_canonical_values():
    assert SubUv(4, 4, "loop").frame(0.0, 10.0) == 0
    assert SubUv(4, 4, "pingpong").frame(1.0, 10.0) == 10
    assert SubUv(4, 4, "once").frame(99.0, 10.0) == 15
    assert len(SubUv(4, 4).rect(0)) == 4
    assert isinstance(SubUv(4, 4).blend(0.5, 10.0), list)


# ---------------------------------------------------------------------- #
# 4. 帧事件：跨帧派发、每帧每跨一次、可测
# ---------------------------------------------------------------------- #
def test_global_listener_fires_once_per_frame_over_one_loop_cycle():
    s = SubUv(2, 2, "loop")  # n=4
    events = []
    s.on_frame(lambda f: events.append(f))

    s.update(0.0, FPS)                 # 起点帧，不产生跨越事件
    for k in range(1, 5):              # 恰好跨过 k=1..4（一个完整循环）
        s.update(k / FPS, FPS)
    assert events == [1, 2, 3, 0]      # 四个帧各触发一次，顺序正确

    # 同一时刻重复求值 / 重复 update：不重复触发
    for _ in range(5):
        s.update(0.4, FPS)              # 与 k=4 同一时刻
    assert events == [1, 2, 3, 0]
    assert s.current_frame() == 0


def test_registered_frame_event_fires_once_per_visit():
    s = SubUv(2, 2, "loop")
    hits = []
    s.register_frame_event(2, lambda f: hits.append(f))

    s.update(0.0, FPS)
    for k in range(1, 9):              # 两个循环：帧 2 在 k=2、k=6 各进入一次
        s.update(k / FPS, FPS)
    assert hits == [2, 2]

    # 单圈：注册帧恰好一次
    s2 = SubUv(2, 2, "loop")
    h2 = []
    s2.register_frame_event(2, h2.append)
    s2.update(0.0, FPS)
    for k in range(1, 5):
        s2.update(k / FPS, FPS)
    assert h2 == [2]


def test_pingpong_forward_leg_each_frame_event_exactly_once():
    n = 5
    s = SubUv(n, 1, "pingpong")
    counts = [0] * n

    def make_cb(i):
        def cb(f):
            assert f == i
            counts[i] += 1
        return cb

    for i in range(n):
        s.register_frame_event(i, make_cb(i))

    s.update(0.0, FPS)
    for k in range(1, n):              # 上行支跨过帧 1..n-1 各一次
        s.update(k / FPS, FPS)
    assert counts == [0, 1, 1, 1, 1]


def test_update_jump_dispatches_every_crossed_boundary_once_in_order():
    s = SubUv(4, 1, "loop")
    seq = []
    s.on_frame(seq.append)
    s.update(0.0, FPS)
    s.update(3.0, FPS)                 # p=30：一次跨过 k=1..30
    assert seq == [ref_loop(k, 4) for k in range(1, 31)]
    assert len(seq) == 30               # 无遗漏、无重复


def test_update_backward_seek_dispatches_reverse_order():
    s = SubUv(4, 1, "loop")
    seq = []
    s.on_frame(seq.append)
    s.update(0.0, FPS)
    s.update(0.1, FPS)                  # k=1 -> [1]
    s.update(0.0, FPS)                  # 回到 k=0 -> [1, 0]
    assert seq == [1, 0]


def test_pure_frame_query_does_not_fire_events():
    s = SubUv(2, 2, "loop")
    hits = []
    s.on_frame(lambda f: hits.append(f))
    for k in range(10):
        s.frame(k / FPS, FPS)
    assert hits == []                    # 纯查询不驱动事件


def test_event_registration_validation_and_removal():
    s = SubUv(4, 4)
    with pytest.raises(InvalidFrameIndexError):
        s.register_frame_event(99, lambda f: None)
    with pytest.raises(InvalidFrameIndexError):
        s.register_frame_event(-1, lambda f: None)
    with pytest.raises(TypeError):
        s.on_frame(123)

    hits = []
    cb = lambda f: hits.append(f)
    s.on_frame(cb)
    s.update(0.0, FPS)
    s.update(0.1, FPS)
    assert hits == [1]
    s.off_frame(cb)
    s.update(0.2, FPS)
    assert hits == [1]                   # 移除后不再触发

    fh = []
    fcb = lambda f: fh.append(f)
    s.register_frame_event(2, fcb)
    s.update(0.3, FPS)                   # k=3 -> 帧 3
    s.update(0.2, FPS)                   # 回 k=2 -> 帧 2
    assert fh == [2]
    s.unregister_frame_event(2, fcb)
    s.update(0.3, FPS)
    s.update(0.2, FPS)
    assert fh == [2]
    s.clear_events()


# ---------------------------------------------------------------------- #
# 5. 策略切换后帧序号不得跳变
# ---------------------------------------------------------------------- #
PAIR_TYPES = [("loop", "pingpong"), ("loop", "once"),
              ("pingpong", "loop"), ("pingpong", "once"),
              ("once", "loop"), ("once", "pingpong")]
SWITCH_TIMES = [(0.0, 10.0), (0.37, 10.0), (1.0, 10.0), (2.0, 10.0),
                (5.3, 7.0), (9.9, 10.0), (0.125, 8.0)]


@pytest.mark.parametrize("old,new", PAIR_TYPES)
@pytest.mark.parametrize("t,fps", SWITCH_TIMES)
def test_set_mode_switch_same_time_frame_unchanged(old, new, t, fps):
    s = SubUv(4, 4, old)                # n=16
    before = s.frame(t, fps)
    s.set_mode(new)
    after = s.frame(t, fps)
    assert after == before, (old, new, t, fps, before, after)
    assert isinstance(after, int) and 0 <= after < 16

    # 属性赋值入口同样保证不跳变
    s2 = SubUv(4, 4, old)
    g_before = s2.frame(t, fps)
    s2.mode = new
    g_after = s2.frame(t, fps)
    assert g_after == g_before


def test_mode_switch_via_driver_has_no_jump_and_no_event_burst():
    s = SubUv(4, 4, "loop")
    events = []
    s.on_frame(events.append)
    for k in range(0, 21):              # 推进到 t=2.0s（p=20 -> 帧 4）
        s.update(k / FPS, FPS)
    before = s.current_frame()
    assert before == 4
    event_count = len(events)

    s.set_mode("pingpong")
    s.update(2.0, FPS)                   # 同一时刻重估
    assert s.current_frame() == before
    assert len(events) == event_count     # 重锚本身不派发事件

    # 之后继续推进：从锚定帧 4 沿乒乓上行到 5（k=21）
    s.update(2.1, FPS)
    assert s.current_frame() == 5
    assert events[-1] == 5


def test_invalid_mode_switch_leaves_state_untouched():
    s = SubUv(4, 4, "loop")
    assert s.frame(1.0, FPS) == 10
    with pytest.raises(InvalidModeError):
        s.set_mode("bogus")
    assert s.mode == "loop"
    with pytest.raises(InvalidModeError):
        s.mode = "xx"
    assert s.mode == "loop"


def test_switch_then_time_advances_under_new_strategy():
    # loop 在 k=20 时帧为 4；切 once 并锚定到 4，之后应 5,6,... 到 15 钳制
    s = SubUv(4, 4, "loop")
    assert s.frame(2.0, FPS) == 4
    s.set_mode("once")
    assert s.frame(2.0, FPS) == 4
    assert s.frame(2.1, FPS) == 5       # p=21 -> 锚定有效步 5
    assert s.frame(3.0, FPS) == 14       # p=30 -> 有效步 14
    assert s.frame(3.2, FPS) == 15      # p=32 -> 钳制 15
    assert s.frame(99.0, FPS) == 15


# ---------------------------------------------------------------------- #
# 6. 缓动混合：权重按曲线、和为 1（<=1e-12）、两帧来自帧表
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("easing_name", sorted(EASINGS.keys()))
def test_blend_weights_sum_one_and_follow_easing(easing_name):
    s = SubUv(4, 4, "loop", easing=easing_name)
    for k in range(15):
        alpha = 0.25 + 0.5 * ((k * 37 % 100) / 100.0)  # 确定性相位 ∈[.25,.745]
        t = (k + alpha) / FPS
        k0, alpha_got, fa, fb, wa, wb = s._evaluate(t, FPS)

        blended = s.blend(t, FPS)
        assert isinstance(blended, list) and len(blended) == 2
        (ra, w_a), (rb, w_b) = blended
        assert isinstance(ra, tuple) and len(ra) == 4
        assert isinstance(rb, tuple) and len(rb) == 4

        assert abs(w_a + w_b - 1.0) <= 1e-12
        assert abs(wa + wb - 1.0) <= 1e-12
        assert 0.0 <= w_a <= 1.0 and 0.0 <= w_b <= 1.0

        expected_wb = ease_curve(easing_name, alpha_got)
        assert abs(w_b - expected_wb) <= 1e-12
        assert abs(w_a - (1.0 - expected_wb)) <= 1e-12

        assert ra == s.rect(fa) and rb == s.rect(fb)
        assert (fa, fb) == s.blend_frames(t, FPS)
        assert (wa, wb) == s.blend_weights(t, FPS)


def test_default_easing_is_smoothstep():
    s = SubUv(4, 4, "loop")
    assert s.easing_name() == "smoothstep"
    _k, alpha, _a, _b, wa, wb = s._evaluate(0.25 / FPS, FPS)
    assert abs(alpha - 0.25) <= 1e-12
    assert abs(wb - 0.15625) <= 1e-12     # smoothstep(0.25) = 3x²-2x³
    assert abs(wa - 0.84375) <= 1e-12
    assert wb != 0.25                     # 确为非线性缓动


def test_linear_easing_gives_raw_phase():
    s = SubUv(4, 4, "loop", easing="linear")
    # alpha ∈ [0,1)；alpha=1 属于下一帧边界（相位归 0，由端点测试覆盖）
    for alpha in (0.0, 0.1, 0.25, 0.5, 0.9, 0.999):
        _k, alpha_got, _a, _b, wa, wb = s._evaluate(alpha / FPS, FPS)
        assert abs(wb - alpha_got) <= 1e-12
        assert abs(wa - (1.0 - alpha_got)) <= 1e-12
        assert abs(wb - alpha) <= 1e-12   # 时间往返浮点误差远小于容差


def test_blend_at_frame_boundary_weights_are_endpoints():
    s = SubUv(4, 4, "loop", easing="smoothstep")
    wa, wb = s.blend_weights(0.0, FPS)
    assert (wa, wb) == (1.0, 0.0)
    for name in EASINGS:
        assert ease_curve(name, 0.0) == 0.0
        assert ease_curve(name, 1.0) == 1.0


@pytest.mark.parametrize("name", ["linear", "ease_in", "ease_out",
                                  "ease_in_out", "smoothstep", "sine_in_out"])
def test_easing_curves_monotonic_in_unit_interval(name):
    xs = [i / 2000.0 for i in range(2001)]
    ys = [ease_curve(name, x) for x in xs]
    assert all(0.0 <= y <= 1.0 for y in ys)
    assert all(ys[i + 1] >= ys[i] - 1e-15 for i in range(len(ys) - 1))


def test_custom_easing_callable_supported():
    s = SubUv(2, 2, "loop", easing=lambda x: x * x)
    assert s.easing_name() == "custom"
    _k, _a, _fa, _fb, wa, wb = s._evaluate(0.5 / FPS, FPS)
    assert abs(wb - 0.25) <= 1e-12
    assert abs(wa + wb - 1.0) <= 1e-12
    s.set_easing("linear")
    assert s.easing_name() == "linear"


def test_blend_uses_playback_adjacent_frames_at_pingpong_turn():
    s = SubUv(5, 1, "pingpong", easing="linear")
    # k=3 区间：a=3 上行，b=4（末帧）
    b = s.blend((3 + 0.5) / FPS, FPS)
    assert b[0][0] == s.rect(3) and b[1][0] == s.rect(4)
    assert abs(b[0][1] - 0.5) <= 1e-12 and abs(b[1][1] - 0.5) <= 1e-12
    # k=4 区间：在末帧回折，a=4，b=3
    b2 = s.blend((4 + 0.5) / FPS, FPS)
    assert b2[0][0] == s.rect(4) and b2[1][0] == s.rect(3)
    assert abs(b2[0][1] + b2[1][1] - 1.0) <= 1e-12


def test_mixed_rect_is_weighted_lerp_of_table_rects():
    s = SubUv(4, 4, "loop", easing="linear")
    t = 0.5 / FPS  # k=0, alpha=0.5 -> rect0 -> rect1
    mr = s.mixed_rect(t, FPS)
    r0, r1 = s.rect(0), s.rect(1)
    expect = tuple(0.5 * a + 0.5 * b for a, b in zip(r0, r1))
    assert isinstance(mr, tuple) and len(mr) == 4
    assert all(abs(x - y) <= 1e-12 for x, y in zip(mr, expect))


# ---------------------------------------------------------------------- #
# 7. 性能：1 万次求值 <= 400 ms（best-of-3，留足机器抖动余量）
# ---------------------------------------------------------------------- #
def test_10k_evaluations_under_400ms():
    s = SubUv(8, 8, "loop", easing="smoothstep")
    n = 10_000
    for i in range(300):  # 预热
        s.frame(i * 0.01, FPS)

    best_ms = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        sink = 0.0
        for i in range(n):
            t = (i % 1000) * 0.0137 + 0.003
            f = s.frame(t, FPS)
            r = s.rect(f % s.n)
            b = s.blend(t + 0.007, FPS)
            sink += r[0] + b[0][1]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best_ms = min(best_ms, elapsed_ms)
        assert sink >= 0.0  # 防止优化掉
    assert best_ms < 400.0, "10k 求值 best=%.1f ms，超过 400 ms" % best_ms


def test_10k_plain_frame_calls_under_400ms():
    s = SubUv(16, 16, "pingpong")
    n = 10_000
    t0 = time.perf_counter()
    total = 0
    for i in range(n):
        total += s.frame((i * 0.0013) % 50.0, FPS)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert total >= 0
    assert elapsed_ms < 400.0, "10k frame 用时 %.1f ms" % elapsed_ms


# ---------------------------------------------------------------------- #
# 8. 工程约束：仅标准库 + 公开 API 导出完整
# ---------------------------------------------------------------------- #
def test_core_uses_stdlib_only():
    core_path = os.path.join(os.path.dirname(__file__), "..", "subuv", "core.py")
    tree = ast.parse(open(core_path, encoding="utf-8").read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    assert mods, "core.py 应当至少 import math"
    assert mods <= set(sys.stdlib_module_names), mods


def test_public_api_exported_from_package():
    for name in ("SubUv", "InvalidFrameCountError", "InvalidModeError",
                 "InvalidFrameIndexError", "InvalidTimeError",
                 "InvalidEasingError", "ease_curve", "map_frame",
                 "EASINGS", "MODES"):
        assert hasattr(subuv, name), name
    assert MODES == ("loop", "pingpong", "once")
