"""trailstroke 核心 API（仅使用 Python 标准库）。

实现拖尾笔触的三段处理：

1. 样条重采样：把任意间距的拖尾点按弧长重采样为等距（间距 ``step``）样条，
   首尾样本严格取原始端点（误差为 0，满足 <=1e-9）。
2. 宽度包络：``width(age)`` 关于年龄单调递减且恒非负，寿命处衰减到 0。
3. 时间衰减：``stroke(now)`` 剔除年龄超过寿命 ``life`` 的点，再对存活点
   重采样并按各自时间戳计算衰减宽度。

整个实现只用列表与浮点运算，无随机量、无哈希遍历，同输入结果确定一致。
"""

import math

__all__ = [
    "TrailStroke",
    "TrailStrokeError",
    "InvalidLifeError",
    "InvalidStepError",
    "LifeError",
    "StepError",
]

# 构造参数不含基础宽度，宽度包络统一以 1.0 为满宽。
BASE_WIDTH = 1.0


class TrailStrokeError(ValueError):
    """trailstroke 参数错误基类（仍是 ValueError）。"""


class InvalidLifeError(TrailStrokeError):
    """非法寿命：life 必须为正的有限实数。"""


class InvalidStepError(TrailStrokeError):
    """非法采样步长：step 必须为正的有限实数。"""


# 简短别名，便于按不同命名习惯区分两类报错。
LifeError = InvalidLifeError
StepError = InvalidStepError


def _finite_real(value, name, exc):
    """把 value 校验为有限实数并转 float，否则抛 exc。"""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise exc("%s 必须为有限实数，得到 %r" % (name, value))
    return float(value)


class TrailStroke:
    def __init__(self, life, step):
        """寿命 life 与等距采样步长 step 都必须为正的有限实数。

        两类非法参数抛出可区分的异常类型：
        ``InvalidLifeError`` 与 ``InvalidStepError``（均为 ValueError 子类）。
        """
        life = _finite_real(life, "life", InvalidLifeError)
        if life <= 0.0:
            raise InvalidLifeError("life 必须为正数，得到 %r" % life)
        step = _finite_real(step, "step", InvalidStepError)
        if step <= 0.0:
            raise InvalidStepError("step 必须为正数，得到 %r" % step)

        self.life = life
        self.step = step
        # 每条记录为 (x, y, t)，按 push 顺序保存。
        self._points = []

    def push(self, p, t):
        """追加一个拖尾点 p=(x, y) 与时间戳 t，成功返回 True。

        点必须是恰好两个有限实数分量的序列；NaN/Inf 或维度不符抛 ValueError。
        """
        if not isinstance(p, (tuple, list)) or len(p) != 2:
            raise ValueError("p 必须是恰好含两个分量的 (x, y) 序列，得到 %r" % (p,))
        x = _finite_real(p[0], "x", ValueError)
        y = _finite_real(p[1], "y", ValueError)
        t = _finite_real(t, "t", ValueError)
        self._points.append((x, y, t))
        return True

    def width(self, age):
        """宽度包络：关于年龄 age 单调递减、恒非负的 float。

        - age <= 0       -> 满宽 BASE_WIDTH
        - 0 < age < life -> 线性衰减 BASE_WIDTH * (1 - age/life)
        - age >= life    -> 0.0
        """
        age = _finite_real(age, "age", ValueError)
        if age <= 0.0:
            return BASE_WIDTH
        if age >= self.life:
            return 0.0
        return BASE_WIDTH * (1.0 - age / self.life)

    def _resample(self, pts):
        """把 pts（(x, y, t) 列表）按弧长等距重采样。

        返回 (x, y, t) 列表：首样本严格等于原始首点、尾样本严格等于原始尾点，
        内部样本落在弧长 k*step 处，时间戳按同一插值比线性插值。
        """
        n = len(pts)
        if n == 0:
            return []
        if n == 1:
            return [pts[0]]

        # 累积弧长。
        cum = [0.0] * n
        for i in range(1, n):
            dx = pts[i][0] - pts[i - 1][0]
            dy = pts[i][1] - pts[i - 1][1]
            cum[i] = cum[i - 1] + math.hypot(dx, dy)
        total = cum[-1]

        # 所有点位置重合，无法沿弧长排布样本：退化为单点。
        if total == 0.0:
            return [pts[0]]

        step = self.step
        out = [pts[0]]  # 端点原样保留，误差严格为 0。
        seg = 0
        d = step
        while d < total:
            # 推进到包含弧长 d 的线段（d < total 保证 seg+1 不越界）。
            while cum[seg + 1] < d:
                seg += 1
            d0 = cum[seg]
            seg_len = cum[seg + 1] - d0
            if seg_len == 0.0:
                ratio = 0.0  # 重合点，坐标相同，比例取 0 即可。
            else:
                ratio = (d - d0) / seg_len
            a = pts[seg]
            b = pts[seg + 1]
            out.append((
                a[0] + (b[0] - a[0]) * ratio,
                a[1] + (b[1] - a[1]) * ratio,
                a[2] + (b[2] - a[2]) * ratio,
            ))
            d += step

        out.append(pts[-1])  # 尾端点原样保留，误差严格为 0。
        return out

    def resample(self):
        """对当前全部拖尾点做等距重采样，返回 (x, y) 位置列表。"""
        return [(x, y) for x, y, _t in self._resample(self._points)]

    def stroke(self, now):
        """返回 now 时刻的笔触：[(x, y, width), ...]。

        先剔除年龄超过寿命的点（now - t > life），存活点等距重采样后，
        按每个样本的时间戳计算时间衰减宽度。全部过期时返回空列表。
        """
        now = _finite_real(now, "now", ValueError)
        survivors = [p for p in self._points if now - p[2] <= self.life]
        if not survivors:
            return []

        result = []
        for x, y, pt in self._resample(survivors):
            age = now - pt
            if age <= 0.0:
                w = BASE_WIDTH
            elif age >= self.life:
                w = 0.0
            else:
                w = BASE_WIDTH * (1.0 - age / self.life)
            result.append((x, y, w))
        return result
