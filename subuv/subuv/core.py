"""subuv 核心 API：子 UV 帧表动画（帧表 + 三策略 + 帧事件 + 缓动混合）。

仅使用 Python 标准库（``math``）。

坐标约定
--------
帧表是 ``cols × rows`` 的行优先网格，总帧数 ``n = cols * rows``，帧索引
``i ∈ [0, n)``。``rect(i)`` 返回四元组 ``(u0, v0, u1, v1)``，UV 原点取
图集左上角、V 轴向下（精灵图帧表的常规约定），解析公式为::

    c = i % cols; r = i // rows
    (c / cols, r / rows, (c + 1) / cols, (r + 1) / rows)

构造时即按该解析式生成显式帧表 ``self._rects``，``rect(i)`` 只做表索引；
表内值与独立解析式逐分量一致（误差为 0 / 1 ulp，远小于 1e-12）。

时间模型
--------
``frame(t, fps)`` 中 ``t`` 为秒、``fps`` 为每秒帧数，连续帧坐标
``p = t * fps``；整数帧步 ``k = floor(p)`` 对应区间 ``[k, k+1)``，
区间内相位 ``alpha = p - k``。帧边界处的浮点乘积误差（如 ``(i/fps)*fps``）
在 1e-12 内吸附到整数。

三种策略把整数帧步 ``k`` 映射到帧表索引：

* ``loop``     : ``k mod n``，循环环绕；
* ``pingpong`` : 三角回折，周期 ``2*(n-1)``，序列
  ``0,1,...,n-1,n-2,...,1``，对任意帧数（含质数、不整除情形）都不越界；
* ``once``     : ``clamp(k, 0, n-1)``，播完停在末帧。

策略切换
~~~~~~~~
``set_mode`` / ``mode = ...`` 在切换瞬间用整数相位偏移 ``_phi`` 把新策略
的有效帧步锚定到切换前的当前帧：三种映射在有效步等于帧索引 ``f`` 时都
返回 ``f``，因此同一时刻切换前后 ``frame(t, fps)`` 严格相等，帧序号不跳变。

帧事件
------
``update(t, fps)`` 是状态驱动入口：按原始帧步边界检测跨过的每一个帧步，
对每个跨过的边界**恰好派发一次**；重复 ``update`` 同一时刻不会重复派发。
``on_frame(cb)`` 注册全局帧切换监听（回调签名 ``cb(frame_index)``）；
``register_frame_event(i, cb)`` 把回调注册到第 ``i`` 个帧事件。

缓动混合
--------
``blend(t, fps)`` 返回 ``[(rect_a, w_a), (rect_b, w_b)]``：
``w_b = easing(alpha)``、``w_a = 1 - w_b``，权重和恒为 1（≤1e-12）。
默认缓动为 ``smoothstep``，可选 linear / ease_in / ease_out /
ease_in_out / sine_in_out 或自定义可调用对象。
"""

import math

__all__ = [
    "SubUv",
    "SubUvError",
    "InvalidFrameCountError",
    "InvalidModeError",
    "InvalidFrameIndexError",
    "InvalidTimeError",
    "InvalidEasingError",
    "FrameCountError",
    "ModeError",
    "FrameIndexError",
    "TimeError",
    "EasingError",
    "ease_curve",
    "map_frame",
    "EASINGS",
    "MODES",
    "DEFAULT_EASING",
]

#: 三种受支持的播放策略。
MODES = ("loop", "pingpong", "once")


# ---------------------------------------------------------------------- #
# 可区分报错：全部是 ValueError 子类，既满足题面「可区分」，也兼容
# 既有测试里只捕获 ValueError 的 _raises 辅助。
# ---------------------------------------------------------------------- #
class SubUvError(ValueError):
    """subuv 所有参数/状态错误的基类（本身仍是 ValueError）。"""


class InvalidFrameCountError(SubUvError):
    """非法帧数：cols / rows 必须是 >= 1 的整数（拒绝 bool、浮点、字符串）。"""


class InvalidModeError(SubUvError):
    """非法策略：mode 必须是 'loop' / 'pingpong' / 'once' 之一。"""


class InvalidFrameIndexError(SubUvError):
    """非法帧索引：rect(i) 或帧事件绑定的 i 不在 [0, n) 内。"""


class InvalidTimeError(SubUvError):
    """非法时间参数：t / fps 必须是有限实数且 fps > 0。"""


class InvalidEasingError(SubUvError):
    """非法缓动曲线名称。"""


# 简短别名，方便按不同命名习惯捕获。
FrameCountError = InvalidFrameCountError
ModeError = InvalidModeError
FrameIndexError = InvalidFrameIndexError
TimeError = InvalidTimeError
EasingError = InvalidEasingError


# ---------------------------------------------------------------------- #
# 缓动曲线：输入 x ∈ [0, 1]（当前帧区间相位），输出 e ∈ [0, 1]，
# 所有曲线满足 e(0)=0、e(1)=1 且单调。
# ---------------------------------------------------------------------- #
def _ease_linear(x):
    return x


def _ease_in_quad(x):
    return x * x


def _ease_out_quad(x):
    return 1.0 - (1.0 - x) * (1.0 - x)


def _ease_in_out_cubic(x):
    if x < 0.5:
        return 4.0 * x * x * x
    z = -2.0 * x + 2.0
    return 1.0 - z * z * z / 2.0


def _ease_smoothstep(x):
    return x * x * (3.0 - 2.0 * x)


def _ease_sine_in_out(x):
    return 0.5 - 0.5 * math.cos(math.pi * x)


#: 缓动名 -> 曲线函数。
EASINGS = {
    "linear": _ease_linear,
    "none": _ease_linear,
    "ease_in": _ease_in_quad,
    "ease_out": _ease_out_quad,
    "ease_in_out": _ease_in_out_cubic,
    "ease_in_out_cubic": _ease_in_out_cubic,
    "smoothstep": _ease_smoothstep,
    "smooth": _ease_smoothstep,
    "sine_in_out": _ease_sine_in_out,
}

#: 默认缓动：smoothstep（端点导数为 0 的经典帧混合曲线）。
DEFAULT_EASING = "smoothstep"

#: 帧边界吸附容差（帧坐标单位），远小于 1e-12 的矩形精度要求。
_BOUNDARY_EPS = 1e-12


def ease_curve(name, x):
    """按名称取缓动值；``x`` 会被钳制到 [0, 1]。

    非法曲线名抛 :class:`InvalidEasingError`，非有限输入同样报错。
    """
    if not isinstance(name, str) or name not in EASINGS:
        raise InvalidEasingError(
            "未知缓动曲线 %r；可选：%s" % (name, sorted(EASINGS)))
    try:
        x = float(x)
    except (TypeError, ValueError):
        raise InvalidEasingError("缓动输入必须是实数，得到 %r" % (x,))
    if not math.isfinite(x):
        raise InvalidEasingError("缓动输入必须是有限实数，得到 %r" % (x,))
    if x < 0.0:
        x = 0.0
    elif x > 1.0:
        x = 1.0
    return float(EASINGS[name](x))


# ---------------------------------------------------------------------- #
# 参数校验
# ---------------------------------------------------------------------- #
def _positive_int(value, name, exc):
    """cols/rows/帧索引类参数：必须是真正的正整数（bool 冒充整数被拒绝）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise exc("%s 必须是正整数，得到 %r" % (name, value))
    if value <= 0:
        raise exc("%s 必须 >= 1，得到 %d" % (name, value))
    return value


def _finite_real(value, name, exc):
    """把时间类参数校验为有限实数并转 float。"""
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float)):
        raise exc("%s 必须是有限实数，得到 %r" % (name, value))
    result = float(value)
    if not math.isfinite(result):
        raise exc("%s 必须是有限实数，得到 %r" % (name, value))
    return result


# ---------------------------------------------------------------------- #
# 纯策略映射：整数帧步 k -> 帧表索引（无状态、O(1)、对任意 k 不越界）。
# ---------------------------------------------------------------------- #
def map_frame(mode, k, n):
    """三种策略的解析式映射，供内部与独立核对使用。"""
    if mode == "loop":
        return k % n

    if mode == "once":
        if k <= 0:
            return 0
        if k >= n - 1:
            return n - 1
        return k

    # pingpong：三角波。周期 2*(n-1)，端点帧不重复计步。
    if n <= 1:
        return 0
    period = 2 * (n - 1)
    q = k % period
    if q < n:
        return q          # 上行支：0 .. n-1
    return period - q     # 下行支：n-2 .. 1（q ∈ [n, period-1]）


class SubUv:
    """子 UV 帧表动画播放器。

    :param cols: 帧表列数（正整数）。
    :param rows: 帧表行数（正整数）；总帧数 ``n = cols * rows``。
    :param mode: 策略，``'loop'`` / ``'pingpong'`` / ``'once'``。
    :param easing: 混合缓动曲线名（见 :data:`EASINGS`）或 ``f(x)->[0,1]``
        可调用对象，默认 ``'smoothstep'``。
    """

    def __init__(self, cols, rows, mode="loop", easing=DEFAULT_EASING):
        # 非法帧数 -> InvalidFrameCountError（与非法策略类型可区分）。
        self.cols = _positive_int(cols, "cols", InvalidFrameCountError)
        self.rows = _positive_int(rows, "rows", InvalidFrameCountError)
        self.frame_count = self.cols * self.rows
        self.n = self.frame_count

        # 非法策略 -> InvalidModeError。
        if not isinstance(mode, str) or mode not in MODES:
            raise InvalidModeError(
                "非法策略 mode=%r：必须是 %s 之一" % (mode, list(MODES)))
        self._mode = mode

        self._easing_name, self._ease_fn = self._resolve_easing(easing)

        # 显式帧表：构造时按解析公式生成每个帧的子 UV 矩形（只读语义）。
        self._rects = tuple(self._analytic_rect(i) for i in range(self.n))

        # 帧事件注册表：全局监听 + 按帧索引的专属事件。
        self._listeners = []
        self._frame_events = {}

        # 播放状态 / 策略切换锚点。
        self._phi = 0          # 整数帧步相位偏移（切换策略时重锚）
        self._k0_last = 0      # 最近一次求值的原始帧步 k0
        self._k0_done = 0      # update 已派发事件到的原始帧步
        self._current = 0      # 最近一次求值得到的当前帧

    # ------------------------------------------------------------------ #
    # 构造辅助
    # ------------------------------------------------------------------ #
    @staticmethod
    def _resolve_easing(easing):
        if callable(easing) and not isinstance(easing, str):
            return ("custom", easing)
        if not isinstance(easing, str) or easing not in EASINGS:
            raise InvalidEasingError(
                "非法缓动曲线 easing=%r；可选曲线：%s"
                % (easing, sorted(EASINGS)))
        return (easing, EASINGS[easing])

    def _analytic_rect(self, i):
        """帧索引 i 的解析 UV 矩形（行优先，左上角原点，V 向下）。"""
        c = i % self.cols
        r = i // self.cols
        return (
            c / self.cols,
            r / self.rows,
            (c + 1) / self.cols,
            (r + 1) / self.rows,
        )

    # ------------------------------------------------------------------ #
    # 帧表 / 子矩形
    # ------------------------------------------------------------------ #
    def rect(self, i):
        """返回帧表第 ``i`` 个子 UV 矩形 ``(u0, v0, u1, v1)``（四个 float）。

        ``i`` 必须是 ``[0, cols*rows)`` 内的整数；越界或类型非法抛
        :class:`InvalidFrameIndexError`（ValueError 子类）。
        """
        if isinstance(i, bool) or not isinstance(i, int):
            raise InvalidFrameIndexError(
                "帧索引 i 必须是整数，得到 %r" % (i,))
        if i < 0 or i >= self.n:
            raise InvalidFrameIndexError(
                "帧索引 %d 越界：帧表共 %d 帧，合法范围 [0, %d]"
                % (i, self.n, self.n - 1))
        return self._rects[i]

    def rect_table(self):
        """返回整个帧表的元组（每项是 ``rect(i)``）。"""
        return self._rects

    # ------------------------------------------------------------------ #
    # 时间 -> 帧
    # ------------------------------------------------------------------ #
    def _time_step(self, t, fps):
        """把 (t 秒, fps) 解析为 (整数帧步 k0, 区间相位 alpha, 连续 p)。"""
        t_f = _finite_real(t, "t", InvalidTimeError)
        fps_f = _finite_real(fps, "fps", InvalidTimeError)
        if fps_f <= 0.0:
            raise InvalidTimeError(
                "fps 必须是 > 0 的有限实数，得到 %r" % (fps,))
        p = t_f * fps_f
        if not math.isfinite(p):
            raise InvalidTimeError("时间参数 t=%r, fps=%r 导致帧坐标溢出" % (t, fps))
        # 吸附帧边界上的浮点误差，保证 t = k/fps 时恰好落在第 k 步。
        nearest = round(p)
        if abs(p - nearest) <= _BOUNDARY_EPS:
            p = float(nearest)
        k0 = math.floor(p)
        alpha = p - k0
        return k0, alpha, p

    def _evaluate(self, t, fps):
        """统一求值：返回 (k0, alpha, frame_a, frame_b, w_a, w_b)。

        frame_a 是当前帧步对应的帧，frame_b 是播放路径上的下一帧；
        权重按缓动曲线作用于区间相位 alpha。
        """
        k0, alpha, _p = self._time_step(t, fps)
        self._k0_last = k0

        k_eff = k0 + self._phi
        frame_a = map_frame(self._mode, k_eff, self.n)
        frame_b = map_frame(self._mode, k_eff + 1, self.n)

        eased = float(self._ease_fn(alpha))
        if not math.isfinite(eased):
            raise InvalidEasingError("缓动曲线返回非有限值：%r" % (eased,))
        if eased < 0.0:
            eased = 0.0
        elif eased > 1.0:
            eased = 1.0
        w_b = eased
        w_a = 1.0 - w_b

        self._current = frame_a
        return (k0, alpha, frame_a, frame_b, w_a, w_b)

    def frame(self, t, fps):
        """返回 ``t`` 秒（``fps`` 帧/秒）时当前策略下的帧表索引（int）。

        纯查询语义：不派发帧事件、不推进事件游标；同输入同输出（确定性）。
        非法 t / fps 抛 :class:`InvalidTimeError`。
        """
        return self._evaluate(t, fps)[2]

    def current_frame(self):
        """最近一次 ``frame`` / ``update`` 求值得到的当前帧索引。"""
        return self._current

    # ------------------------------------------------------------------ #
    # 策略切换（帧序号不跳变）
    # ------------------------------------------------------------------ #
    @property
    def mode(self):
        """当前播放策略名；赋值即调用 :meth:`set_mode` 并保持帧序号连续。"""
        return self._mode

    @mode.setter
    def mode(self, value):
        self.set_mode(value)

    def set_mode(self, mode):
        """切换播放策略。

        切换瞬间以最近一次求值的帧为锚点重设相位偏移，使新策略在同一
        时刻返回与旧策略**完全相同**的帧索引（不跳变）。返回 self。
        非法策略抛 :class:`InvalidModeError`。
        """
        if not isinstance(mode, str) or mode not in MODES:
            raise InvalidModeError(
                "非法策略 mode=%r：必须是 %s 之一" % (mode, list(MODES)))
        if mode != self._mode:
            k_last = self._k0_last
            frame_before = map_frame(self._mode, k_last + self._phi, self.n)
            # 三种映射在有效步等于 frame_before 时都恰好返回 frame_before，
            # 故令新有效步 k_eff = k_last + phi' = frame_before。
            self._phi = frame_before - k_last
            self._mode = mode
            self._current = frame_before
        return self

    # ------------------------------------------------------------------ #
    # 缓动配置 / 混合
    # ------------------------------------------------------------------ #
    def set_easing(self, easing):
        """设置混合缓动：曲线名（见 :data:`EASINGS`）或 ``f(x)->[0,1]``。"""
        name, fn = self._resolve_easing(easing)
        self._easing_name = name
        self._ease_fn = fn
        return self

    def easing_name(self):
        """当前缓动名称（自定义可调用时返回 ``'custom'``）。"""
        return self._easing_name

    def ease(self, x, name=None):
        """对相位 ``x`` 求缓动值；``name`` 给定时临时使用指定曲线。"""
        if name is not None:
            return ease_curve(name, x)
        x_f = _finite_real(x, "x", InvalidEasingError)
        if x_f < 0.0:
            x_f = 0.0
        elif x_f > 1.0:
            x_f = 1.0
        return float(self._ease_fn(x_f))

    def blend_frames(self, t, fps):
        """返回混合的两帧表索引 ``(frame_a, frame_b)``（沿播放路径相邻）。"""
        ev = self._evaluate(t, fps)
        return (ev[2], ev[3])

    def blend_weights(self, t, fps):
        """返回两帧权重 ``(w_a, w_b)``；``w_a + w_b == 1``（≤1e-12）。

        ``w_b`` 是缓动曲线作用于帧内相位 alpha 的结果，``w_a = 1 - w_b``。
        """
        ev = self._evaluate(t, fps)
        return (ev[4], ev[5])

    def blend(self, t, fps):
        """两帧缓动混合结果：``[(rect_a, w_a), (rect_b, w_b)]``（list）。

        - 每项第一个元素是 :meth:`rect` 给出的 4 元组子 UV 矩形；
        - 第二个元素是该帧权重 float；
        - 两权重之和为 1（容差 1e-12），权重曲线由构造/``set_easing``
          指定的缓动决定。
        """
        ev = self._evaluate(t, fps)
        return [
            (self._rects[ev[2]], ev[4]),
            (self._rects[ev[3]], ev[5]),
        ]

    def mixed_rect(self, t, fps):
        """两子矩形按权重分量插值得到的混合 UV 矩形（4 元组 float）。

        即 ``rect_a * w_a + rect_b * w_b``，供需要单一混合矩形的调用方；
        跨帧交叉淡化的标准用法仍应使用 :meth:`blend` 的两个矩形+权重。
        """
        ev = self._evaluate(t, fps)
        ra = self._rects[ev[2]]
        rb = self._rects[ev[3]]
        wa, wb = ev[4], ev[5]
        return tuple(ra[j] * wa + rb[j] * wb for j in range(4))

    # ------------------------------------------------------------------ #
    # 帧事件
    # ------------------------------------------------------------------ #
    def on_frame(self, callback):
        """注册全局帧切换回调 ``cb(frame_index: int)``。

        每次 :meth:`update` 跨过一个帧步边界时，按跨过顺序各派发一次；
        返回回调本身（可作装饰器使用）。
        """
        if not callable(callback):
            raise TypeError("frame 回调必须可调用，得到 %r" % (callback,))
        self._listeners.append(callback)
        return callback

    #: :meth:`on_frame` 的语义别名。
    add_frame_listener = on_frame

    def off_frame(self, callback):
        """移除一个 :meth:`on_frame` 注册的全局回调（不存在则忽略）。"""
        try:
            self._listeners.remove(callback)
        except ValueError:
            pass
        return self

    def register_frame_event(self, frame, callback):
        """把回调注册到帧表第 ``frame`` 帧的专属帧事件。

        当 :meth:`update` 跨过的帧步映射到该帧索引时触发
        ``callback(frame_index)``；同一次跨帧只触发一次，重复求值不重复。
        帧索引越界抛 :class:`InvalidFrameIndexError`。返回回调本身。
        """
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise InvalidFrameIndexError(
                "帧事件绑定的帧索引必须是整数，得到 %r" % (frame,))
        if frame < 0 or frame >= self.n:
            raise InvalidFrameIndexError(
                "帧事件绑定帧 %d 越界：合法范围 [0, %d]"
                % (frame, self.n - 1))
        if not callable(callback):
            raise TypeError("帧事件回调必须可调用，得到 %r" % (callback,))
        self._frame_events.setdefault(frame, []).append(callback)
        return callback

    #: 语义别名：``register_event(i, cb)`` / ``on_frame_event(i, cb)``。
    register_event = register_frame_event
    on_frame_event = register_frame_event

    def unregister_frame_event(self, frame, callback=None):
        """移除某帧事件上的回调；``callback=None`` 时清空该帧全部回调。"""
        if frame not in self._frame_events:
            return self
        if callback is None:
            del self._frame_events[frame]
        else:
            try:
                self._frame_events[frame].remove(callback)
            except ValueError:
                pass
            if not self._frame_events[frame]:
                del self._frame_events[frame]
        return self

    def clear_events(self):
        """清空全部全局监听与帧事件注册。"""
        self._listeners.clear()
        self._frame_events.clear()
        return self

    def _dispatch(self, frame):
        """对一个已跨过的帧步派发该帧的全部事件（每边界恰好一次）。"""
        self._current = frame
        for cb in tuple(self._listeners):
            cb(frame)
        for cb in tuple(self._frame_events.get(frame, ())):
            cb(frame)

    def update(self, t, fps):
        """推进到时刻 ``t``（秒，``fps`` 帧/秒）并派发跨帧事件。

        - 与上一次 ``update`` 的原始帧步比较， forward/backward 跨过的
          每个帧步按时间顺序派发一次事件；
        - 同一时刻重复调用不产生新事件（每帧每跨一次只触发一次）；
        - 返回当前帧索引。
        """
        ev = self._evaluate(t, fps)
        k0 = ev[0]

        if k0 > self._k0_done:
            for k in range(self._k0_done + 1, k0 + 1):
                self._dispatch(map_frame(self._mode, k + self._phi, self.n))
            self._k0_done = k0
        elif k0 < self._k0_done:
            for k in range(self._k0_done - 1, k0 - 1, -1):
                self._dispatch(map_frame(self._mode, k + self._phi, self.n))
            self._k0_done = k0
        # k0 == _k0_done：同一帧步内重复求值，不重复派发。
        return self._current

    #: :meth:`update` 的语义别名。
    advance = update
