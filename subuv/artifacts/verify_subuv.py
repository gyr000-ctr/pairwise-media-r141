#!/usr/bin/env python3
"""subuv 题面硬约束独立验收脚本（仅标准库）。

运行方式（在 subuv/ 目录下）：
    python3 artifacts/verify_subuv.py

覆盖：帧表解析式 <=1e-12、三策略、帧事件每帧一次、缓动权重和为 1、
策略切换不跳变、乒乓回折不越界、1 万次求值 < 400 ms、
非法帧数 / 非法策略可区分报错。全部通过退出码 0，否则 1。
"""

import math
import os
import sys
import time

# 允许从任意 cwd 运行：把 subuv/ 包目录加入 sys.path。
HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from subuv import (  # noqa: E402
    SubUv,
    InvalidFrameCountError,
    InvalidModeError,
    InvalidFrameIndexError,
    InvalidTimeError,
    InvalidEasingError,
    ease_curve,
    EASINGS,
)

PASS = 0
FAIL = 0
FAILURES = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("[PASS] %s%s" % (name, ("  -- " + detail) if detail else ""))
    else:
        FAIL += 1
        FAILURES.append(name)
        print("[FAIL] %s%s" % (name, ("  -- " + detail) if detail else ""))


def info(msg):
    print("[INFO] " + msg)


def ref_pingpong(k, n):
    if n <= 1:
        return 0
    period = 2 * (n - 1)
    q = k % period
    return q if q < n else period - q


def main():
    print("=" * 78)
    print("subuv 约束验收：帧表 / 三策略 / 帧事件 / 缓动混合 / 切换不跳变 /")
    print("                  乒乓回折 / 性能 400ms / 报错可区分（仅标准库）")
    print("=" * 78)

    # ---- 1. 帧表矩形与解析式 <=1e-12 ----------------------------------
    worst = 0.0
    for cols, rows in [(4, 4), (3, 4), (5, 1), (1, 7), (1, 1), (13, 2)]:
        s = SubUv(cols, rows, "loop")
        n = cols * rows
        check("frame table size cols=%d rows=%d" % (cols, rows),
              len(s.rect_table()) == n, "n=%d" % n)
        for i in range(n):
            c, r = i % cols, i // cols
            expect = (c / cols, r / rows, (c + 1) / cols, (r + 1) / rows)
            got = s.rect(i)
            if not (isinstance(got, tuple) and len(got) == 4
                    and all(isinstance(x, float) for x in got)):
                check("rect type i=%d" % i, False, repr(got))
                continue
            d = max(abs(g - e) for g, e in zip(got, expect))
            worst = max(worst, d)
            if d > 1e-12 or got != expect:
                check("rect analytical i=%d grid=%dx%d" % (i, cols, rows),
                      False, "got=%s expect=%s d=%.2e" % (got, expect, d))
    check("all rects match analytical formula (<=1e-12, bit-equal)",
          worst <= 1e-12, "worst diff=%.2e" % worst)
    check("rect(0) / rect(15) canonical",
          SubUv(4, 4).rect(0) == (0.0, 0.0, 0.25, 0.25)
          and SubUv(4, 4).rect(15) == (0.75, 0.75, 1.0, 1.0))

    # ---- 2. 非法帧数 / 非法策略可区分 ----------------------------------
    for bad in (0, -1, -3, 1.5, 2.0, "4", True):
        try:
            SubUv(bad, 4, "loop")
            check("bad frame count cols=%r" % bad, False, "未报错")
        except InvalidFrameCountError as e:
            check("bad frame count cols=%r -> InvalidFrameCountError" % bad,
                  isinstance(e, ValueError), str(e)[:80])
        except ValueError as e:
            check("bad frame count cols=%r -> ValueError" % bad, False,
                  "类型错误: %r" % type(e).__name__)
    for bad in ("bogus", "LOOP", None, 1):
        try:
            SubUv(4, 4, bad)
            check("bad mode %r" % bad, False, "未报错")
        except InvalidModeError as e:
            check("bad mode %r -> InvalidModeError" % bad,
                  isinstance(e, ValueError), str(e)[:80])
    check("error types distinguishable",
          issubclass(InvalidFrameCountError, ValueError)
          and issubclass(InvalidModeError, ValueError)
          and not issubclass(InvalidModeError, InvalidFrameCountError)
          and not issubclass(InvalidFrameCountError, InvalidModeError))
    try:
        SubUv(0, 4, "loop")
    except InvalidFrameCountError as e:
        info("InvalidFrameCountError: %s" % e)
    try:
        SubUv(4, 4, "bogus")
    except InvalidModeError as e:
        info("InvalidModeError: %s" % e)
    try:
        SubUv(4, 4).frame(float("nan"), 10.0)
        check("nan time rejected", False)
    except InvalidTimeError as e:
        check("nan time -> InvalidTimeError", True, str(e)[:60])
    try:
        SubUv(4, 4).frame(0.5, 0.0)
        check("fps=0 rejected", False)
    except InvalidTimeError:
        check("fps=0 -> InvalidTimeError", True)
    try:
        SubUv(4, 4, easing="nope")
        check("bad easing rejected", False)
    except InvalidEasingError:
        check("bad easing -> InvalidEasingError", True)

    # ---- 3. 三策略解析式 ------------------------------------------------
    ok = True
    for cols, rows in [(4, 4), (3, 4), (5, 1), (2, 7)]:
        n = cols * rows
        s = SubUv(cols, rows, "loop")
        for k in range(60):
            if s.frame(k / 10.0, 10.0) != k % n:
                ok = False
    check("loop frame(k/fps) == k mod n", ok)

    s = SubUv(5, 1, "pingpong")
    seq = [s.frame(k / 10.0, 10.0) for k in range(9)]
    check("pingpong n=5 known sequence",
          seq == [0, 1, 2, 3, 4, 3, 2, 1, 0], str(seq))

    bounds_ok = True
    fold_ok = True
    for n in [1, 2, 3, 4, 5, 7, 8, 12, 16, 17, 31, 100]:
        sp = SubUv(n, 1, "pingpong")
        period = 2 * (n - 1) if n > 1 else 1
        for k in range(4 * period + 5):
            f = sp.frame(k / 10.0, 10.0)
            if not (isinstance(f, int) and 0 <= f < n and f == ref_pingpong(k, n)):
                bounds_ok = False
        for k in range(300):  # 分数相位（不整除）
            f = sp.frame((k + 0.371) / 10.0, 10.0)
            if not (0 <= f < n):
                bounds_ok = False
        if n >= 3:
            raw = [sp.frame(k / 10.0, 10.0) for k in range(2 * n)]
            top = raw.index(n - 1)
            if raw[top:top + n - 1] != list(range(n - 1, 0, -1)):
                fold_ok = False
    check("pingpong arbitrary n: formula + never out of bounds", bounds_ok)
    check("pingpong folds back strictly (non-divisible counts)", fold_ok)

    so = SubUv(4, 4, "once")
    check("once clamps to last frame",
          so.frame(99.0, 10.0) == 15 and so.frame(-10.0, 10.0) == 0
          and so.frame(5.0, 10.0) == 15)

    # ---- 4. 帧事件：每帧每跨一次 ----------------------------------------
    s = SubUv(2, 2, "loop")
    events = []
    s.on_frame(lambda f: events.append(f))
    s.update(0.0, 10.0)
    for k in range(1, 5):
        s.update(k / 10.0, 10.0)
    check("global events over one loop cycle == [1,2,3,0]",
          events == [1, 2, 3, 0], str(events))
    for _ in range(5):
        s.update(0.4, 10.0)
    check("repeated update at same time does not re-fire",
          events == [1, 2, 3, 0], str(events))

    hits = []
    s2 = SubUv(2, 2, "loop")
    s2.register_frame_event(2, lambda f: hits.append(f))
    s2.update(0.0, 10.0)
    for k in range(1, 5):
        s2.update(k / 10.0, 10.0)
    check("registered frame event fires exactly once per visit",
          hits == [2], str(hits))

    counts = [0] * 5
    s3 = SubUv(5, 1, "pingpong")
    for i in range(5):
        s3.register_frame_event(i, lambda f, i=i: counts.__setitem__(i, counts[i] + 1))
    s3.update(0.0, 10.0)
    for k in range(1, 5):
        s3.update(k / 10.0, 10.0)
    check("pingpong forward leg: each frame event once",
          counts == [0, 1, 1, 1, 1], str(counts))

    jump = []
    s4 = SubUv(4, 1, "loop")
    s4.on_frame(jump.append)
    s4.update(0.0, 10.0)
    s4.update(3.0, 10.0)
    check("jump update dispatches every boundary in order (30)",
          jump == [k % 4 for k in range(1, 31)] and len(jump) == 30,
          "len=%d" % len(jump))

    pure = []
    s5 = SubUv(2, 2, "loop")
    s5.on_frame(lambda f: pure.append(f))
    for k in range(10):
        s5.frame(k / 10.0, 10.0)
    check("pure frame() query does not fire events", pure == [])

    # ---- 5. 策略切换不跳变 ----------------------------------------------
    jump_free = True
    for old, new in [("loop", "pingpong"), ("loop", "once"),
                     ("pingpong", "loop"), ("pingpong", "once"),
                     ("once", "loop"), ("once", "pingpong")]:
        for t, fps in [(0.0, 10.0), (0.37, 10.0), (1.0, 10.0),
                       (2.0, 10.0), (5.3, 7.0), (9.9, 10.0)]:
            sx = SubUv(4, 4, old)
            before = sx.frame(t, fps)
            sx.set_mode(new)
            after = sx.frame(t, fps)
            if before != after:
                jump_free = False
                info("JUMP %s->%s t=%s: %d -> %d" % (old, new, t, before, after))
    check("mode switch keeps frame index identical (all pairs/times)", jump_free)

    sd = SubUv(4, 4, "loop")
    evs = []
    sd.on_frame(evs.append)
    for k in range(0, 21):
        sd.update(k / 10.0, 10.0)
    before = sd.current_frame()
    n_ev = len(evs)
    sd.set_mode("pingpong")
    sd.update(2.0, 10.0)
    check("driver switch at same time: no jump and no event burst",
          sd.current_frame() == before == 4 and len(evs) == n_ev,
          "frame=%d events=%d" % (sd.current_frame(), len(evs)))

    # ---- 6. 缓动混合权重 ------------------------------------------------
    sum_ok = True
    curve_ok = True
    worst_sum = 0.0
    for name in EASINGS:
        sb = SubUv(4, 4, "loop", easing=name)
        for k in range(20):
            alpha = 0.1 + 0.8 * ((k * 53 % 100) / 100.0)
            t = (k + alpha) / 10.0
            _k, ag, fa, fb, wa, wb = sb._evaluate(t, 10.0)
            b = sb.blend(t, 10.0)
            worst_sum = max(worst_sum, abs(b[0][1] + b[1][1] - 1.0))
            if abs(b[0][1] + b[1][1] - 1.0) > 1e-12:
                sum_ok = False
            if abs(b[1][1] - ease_curve(name, ag)) > 1e-12:
                curve_ok = False
            if b[0][0] != sb.rect(fa) or b[1][0] != sb.rect(fb):
                curve_ok = False
    check("blend weight sum == 1 (<=1e-12) across all easings",
          sum_ok and worst_sum <= 1e-12, "worst |w0+w1-1|=%.2e" % worst_sum)
    check("blend weights follow easing curve and rects are table frames",
          curve_ok)
    ss = SubUv(4, 4, "loop")
    _k, ag, _a, _b, wa, wb = ss._evaluate(0.25 / 10.0, 10.0)
    check("default easing smoothstep(0.25)=0.15625",
          abs(wb - 0.15625) <= 1e-12 and ss.easing_name() == "smoothstep",
          "wb=%.6f" % wb)
    sl = SubUv(4, 4, "loop", easing="linear")
    _k, ag, _a, _b, wa, wb = sl._evaluate(0.5 / 10.0, 10.0)
    check("linear easing weight == phase", abs(wb - 0.5) <= 1e-12)
    check("easing endpoints e(0)=0 e(1)=1",
          all(ease_curve(n, 0.0) == 0.0 and ease_curve(n, 1.0) == 1.0
              for n in EASINGS))

    # ---- 7. 性能：1 万次求值 < 400 ms -----------------------------------
    sp = SubUv(8, 8, "loop", easing="smoothstep")
    for i in range(300):
        sp.frame(i * 0.01, 10.0)
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        sink = 0.0
        for i in range(10_000):
            t = (i % 1000) * 0.0137 + 0.003
            f = sp.frame(t, 10.0)
            r = sp.rect(f % sp.n)
            b = sp.blend(t + 0.007, 10.0)
            sink += r[0] + b[0][1]
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    check("10k evaluation rounds (frame+rect+blend) < 400 ms",
          best < 400.0, "best=%.1f ms (limit 400 ms, sink=%.1f)" % (best, sink))

    # ---- 8. 标准库 -------------------------------------------------------
    import ast
    core_path = os.path.join(PKG_ROOT, "subuv", "core.py")
    tree = ast.parse(open(core_path, encoding="utf-8").read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    check("implementation imports stdlib only",
          mods <= set(sys.stdlib_module_names), "imports=%s" % sorted(mods))

    print("=" * 78)
    print("合计 %d 项检查，通过 %d，失败 %d。" % (PASS + FAIL, PASS, FAIL))
    if FAIL:
        print("失败项：%s" % FAILURES)
        print("全部约束验收未通过。")
        return 1
    print("全部约束验收通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
