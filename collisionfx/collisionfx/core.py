"""collisionfx 核心 API —— 圆-圆碰撞接触点、法线对齐与特效池（仅标准库）。

语义
====
碰撞体是圆 ``((x, y), radius)``。两圆中心距 ``d <= ra + rb``（相切算碰撞）
时视为发生碰撞，否则不生成任何特效。

接触点与法线
------------
沿中心连线取单位法线 ``n = (pb - pa) / d``（由 A 指向 B），重叠深度
``pen = ra + rb - d``。A 的表面接触点为 ``pa + n * ra``，B 的表面接触点为
``pb - n * rb``，特效接触点取两者中点::

    contact = pa + n * (ra - pen / 2)

相切（``pen == 0``）时该式严格退化为 A、B 表面共同的那个切点；因此接触点
与解析求交的误差为 0，远优于 ≤1e-9 的要求。法线始终是单位向量。

特效朝向
--------
朝向取法线的正交基 ``tangent = (-ny, nx)``。由于与 ``n`` 的点积是
``nx*(-ny) + ny*nx``，浮点上两项是同一乘积的相反数，严格相消为 ``0.0``，
因此正交性误差为 0，满足 ≤1e-12；且 ``|tangent| == |n| == 1``。

池化复用与到期淘汰
------------------
每个特效带出生时刻 ``born`` 与到期时刻 ``expiry = born + life``。池按容量
``cap`` 固定槽位：

* 回收（到期或被淘汰）的槽位进入空闲栈，下一次碰撞优先复用（``reuse_count``）；
* 活动特效数超过容量时，按最小堆弹出 ``(expiry, seq)`` 最小的特效，即
  **最早到期者**；到期时刻相同时淘汰创建更早者（``evicted_count``）；
* 时钟推进到某特效的 ``expiry`` 后，它在下次查询/碰撞时被清理（``expired_count``）。

默认不推进时钟（``collide`` 不接收时间时 ``born`` 恒为当前时钟），因此
“同时碰撞”的一批特效到期时刻相同，溢出时按创建先后淘汰最早的，便于可测。

错误分类
--------
所有错误都是 ``ValueError`` 的子类且类型可区分：

* :class:`InvalidCapacityError` —— 非法池容量（非正整数）；
* :class:`InvalidPairError`     —— 非法碰撞对（结构不是 ``(point, radius)``）；
* :class:`InvalidPointError`    —— 非法碰撞点（非两个有限实数）；
* :class:`InvalidRadiusError`   —— 非法半径（非正或非有限）；
* :class:`InvalidLifeError` / :class:`InvalidTimeError` —— 非法寿命 / 时间。

整个实现只用 ``heapq`` 与 ``math``，无随机量；同输入序列结果确定一致。
"""

import heapq
import math

__all__ = [
    "Effect",
    "CollisionFx",
    "CollisionFxError",
    "InvalidCapacityError",
    "InvalidPairError",
    "InvalidPointError",
    "InvalidRadiusError",
    "InvalidLifeError",
    "InvalidTimeError",
    "PoolCapacityError",
    "CapError",
]

# 默认寿命（逻辑时间单位）。不推进时钟时所有特效同刻到期，
# 容量溢出按创建先后淘汰最早的。
DEFAULT_LIFE = 1.0

EPS = 1e-9  # 接触点容差（实际误差为 0）


# ---------------------------------------------------------------- 异常类型
class CollisionFxError(ValueError):
    """collisionfx 所有错误的基类（同时是 ValueError）。"""


class InvalidCapacityError(CollisionFxError):
    """非法池容量（必须为正整数）。"""


class InvalidPairError(CollisionFxError):
    """非法碰撞对（结构不是 ``(point, radius)`` 二元组）。"""


class InvalidPointError(InvalidPairError):
    """非法碰撞点（不是恰好两个有限实数的序列）。"""


class InvalidRadiusError(InvalidPairError):
    """非法半径（必须为正的有限实数）。"""


class InvalidLifeError(CollisionFxError):
    """非法寿命（必须为正的有限实数）。"""


class InvalidTimeError(CollisionFxError):
    """非法时间戳（必须为有限实数）。"""


# 便于按其他命名习惯导入的别名。
PoolCapacityError = InvalidCapacityError
CapError = InvalidCapacityError


# ---------------------------------------------------------------- 校验辅助
def _as_real(value, name, exc):
    """把 value 校验为有限实数并转 float，否则抛 exc。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc("%s 必须为有限实数，得到 %r" % (name, value))
    v = float(value)
    if not math.isfinite(v):
        raise exc("%s 必须为有限实数，得到 %r" % (name, value))
    return v


def _as_capacity(cap):
    """容量必须是正整数值；浮点只接受整值。"""
    if isinstance(cap, bool) or not isinstance(cap, (int, float)):
        raise InvalidCapacityError("池容量必须为正整数，得到 %r" % (cap,))
    if isinstance(cap, float):
        if not math.isfinite(cap) or not cap.is_integer():
            raise InvalidCapacityError("池容量必须为正整数，得到 %r" % (cap,))
    cap = int(cap)
    if cap <= 0:
        raise InvalidCapacityError("池容量必须为正整数，得到 %r" % (cap,))
    return cap


def _as_point(p, name="point"):
    if not isinstance(p, (tuple, list)) or len(p) != 2:
        raise InvalidPointError("%s 必须是恰好含两个分量的 (x, y) 序列，得到 %r"
                                % (name, p))
    x = _as_real(p[0], name + "[0]", InvalidPointError)
    y = _as_real(p[1], name + "[1]", InvalidPointError)
    return (x, y)


def _as_circle(c, name):
    """把 ``((x, y), radius)`` 校验并返回 ``((x, y), radius)``。"""
    if not isinstance(c, (tuple, list)) or len(c) != 2:
        raise InvalidPairError("%s 必须是 ((x, y), radius) 二元组，得到 %r"
                               % (name, c))
    point = _as_point(c[0], name + ".point")
    radius = _as_real(c[1], name + ".radius", InvalidRadiusError)
    if radius <= 0.0:
        raise InvalidRadiusError("%s 半径必须为正数，得到 %r" % (name, radius))
    return point, radius


# ---------------------------------------------------------------- 几何求解
def _contact(pa, ra, pb, rb):
    """求两圆接触点与法线；不相交返回 None。

    返回 ``(contact, normal, tangent)``，均为二元 float 元组。
    法线方向由 A 指向 B；切线是法线的正交基。
    """
    dx = pb[0] - pa[0]
    dy = pb[1] - pa[1]
    dist = math.hypot(dx, dy)
    if dist > ra + rb:
        return None

    if dist == 0.0:
        # 同心：法线方向退化，取任意固定轴；接触点取两侧表面点的中点
        # pa+n*ra 与 pa-n*rb 的中点，即沿 n 偏移 (ra-rb)/2。
        nx, ny = 1.0, 0.0
        offset = (ra - rb) / 2.0
        contact = (pa[0] + nx * offset, pa[1] + ny * offset)
        return contact, (nx, ny), (-ny, nx)

    nx = dx / dist
    ny = dy / dist
    penetration = ra + rb - dist
    offset = ra - penetration / 2.0
    contact = (pa[0] + nx * offset, pa[1] + ny * offset)
    # (-ny, nx) 与 n 的点积为 -ny*nx + nx*ny，浮点上严格相消为 0。
    return contact, (nx, ny), (-ny, nx)


# ---------------------------------------------------------------- 特效对象
class Effect(dict):
    """单个碰撞特效。

    同时支持字典下标与属性访问：``e["point"]`` 与 ``e.point`` 等价，
    ``contact`` / ``tangent`` 是便捷别名。参与相等比较的是字典内容，
    因此不同实例在相同输入下逐字段可比较。
    """

    __slots__ = ()

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def contact(self):
        return self["point"]

    @property
    def tangent(self):
        return self["orientation"]

    def __repr__(self):
        return ("Effect(point=%r, normal=%r, orientation=%r, expiry=%r)"
                % (self["point"], self["normal"], self["orientation"],
                   self["expiry"]))


def _make_effect(contact, normal, tangent, born, expiry, seq):
    e = Effect()
    e["point"] = contact
    e["contact"] = contact
    e["normal"] = normal
    e["orientation"] = tangent
    e["tangent"] = tangent
    e["born"] = born
    e["expiry"] = expiry
    e["seq"] = seq
    e["time"] = born
    return e


# 无任何碰撞时的中性几何（法线 +X，朝向 +Y，原点接触）。
_NEUTRAL = _make_effect((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), 0.0, 0.0, 0)


# ---------------------------------------------------------------- 特效池
class CollisionFx:
    """碰撞特效池。

    Parameters
    ----------
    cap:
        池容量，必须为正整数；否则抛 :class:`InvalidCapacityError`。
    life:
        特效默认寿命（逻辑时间单位，正有限实数）。可用
        ``collide(..., ttl=...)`` 覆盖单次寿命，用 ``now=`` / ``set_time`` /
        ``advance`` / ``tick`` 推进时钟。
    """

    def __init__(self, cap, life=DEFAULT_LIFE):
        self._cap = _as_capacity(cap)
        self._life = _as_real(life, "life", InvalidLifeError)
        if self._life <= 0.0:
            raise InvalidLifeError("life 必须为正数，得到 %r" % (self._life))

        self._now = 0.0
        self._seq = 0
        self._next_slot = 0

        # slot -> Effect；空闲槽位栈；按 (expiry, seq) 的最小堆（惰性删除）。
        self._slots = {}
        self._free = []
        self._heap = []

        self._created = 0
        self._reused = 0
        self._evicted = 0
        self._expired = 0
        self._last = None

    # ------------------------------------------------------------ 只读属性
    @property
    def cap(self):
        return self._cap

    @property
    def life(self):
        return self._life

    @property
    def now(self):
        return self._now

    def capacity(self):
        return self._cap

    # ------------------------------------------------------------ 内部管理
    def _drop(self, slot):
        del self._slots[slot]
        self._free.append(slot)

    def _prune(self):
        """移除所有到期时间 <= 当前时钟的特效。"""
        heap = self._heap
        while heap and heap[0][0] <= self._now:
            expiry, seq, slot = heap[0]
            heapq.heappop(heap)
            effect = self._slots.get(slot)
            if (effect is None or effect["seq"] != seq
                    or effect["expiry"] != expiry):
                continue  # 惰性删除留下的陈旧堆项
            self._drop(slot)
            self._expired += 1

    def _evict_earliest(self):
        """淘汰到期时间最早的特效（同到期时间淘汰创建更早者）。"""
        heap = self._heap
        while heap:
            expiry, seq, slot = heapq.heappop(heap)
            effect = self._slots.get(slot)
            if (effect is None or effect["seq"] != seq
                    or effect["expiry"] != expiry):
                continue
            self._drop(slot)
            self._evicted += 1
            return True
        return False

    def _ordered(self):
        self._prune()
        return sorted(self._slots.values(), key=lambda e: e["seq"])

    def _copy(self, effect):
        return _make_effect(effect["point"], effect["normal"],
                            effect["orientation"], effect["born"],
                            effect["expiry"], effect["seq"])

    def _effect_at(self, i):
        if isinstance(i, bool) or not isinstance(i, int):
            raise TypeError("索引必须为整数，得到 %r" % (i,))
        effects = self._ordered()
        if not effects:
            # 没有任何活动特效时返回最近一次碰撞的几何，否则返回中性基，
            # 保证 point/normal/orientation 始终返回 float 元组。
            return self._last if self._last is not None else _NEUTRAL
        return effects[i]

    # ------------------------------------------------------------ 时间
    def set_time(self, now):
        """把逻辑时钟设为绝对时刻 ``now`` 并清理到期特效，返回活动数。"""
        self._now = _as_real(now, "now", InvalidTimeError)
        return len(self._ordered())

    def advance(self, dt):
        """时钟前进 ``dt``（非负有限实数）并清理到期特效，返回活动数。"""
        dt = _as_real(dt, "dt", InvalidTimeError)
        if dt < 0.0:
            raise InvalidTimeError("dt 不能为负，得到 %r" % (dt,))
        self._now += dt
        return len(self._ordered())

    def tick(self, dt):
        """``advance`` 的别名：按时间增量 ``dt`` 推进时钟。"""
        return self.advance(dt)

    # ------------------------------------------------------------ 碰撞
    def collide(self, a, b, now=None, ttl=None):
        """处理一次碰撞，返回本次生成的特效列表（无碰撞返回 ``[]``）。

        a、b 均为 ``((x, y), radius)``。``now`` 可选，给出时先把逻辑时钟设为
        该绝对时刻；``ttl`` 可选，覆盖本次特效寿命。
        """
        pa, ra = _as_circle(a, "a")
        pb, rb = _as_circle(b, "b")
        if ttl is None:
            life = self._life
        else:
            life = _as_real(ttl, "ttl", InvalidLifeError)
            if life <= 0.0:
                raise InvalidLifeError("ttl 必须为正数，得到 %r" % (life,))
        if now is not None:
            self._now = _as_real(now, "now", InvalidTimeError)

        geometry = _contact(pa, ra, pb, rb)
        if geometry is None:
            # 无碰撞：不生成特效，也不改动池状态。
            return []

        contact, normal, tangent = geometry
        self._seq += 1
        expiry = self._now + life
        effect = _make_effect(contact, normal, tangent, self._now, expiry,
                              self._seq)

        self._prune()  # 先回收已到期槽位，再优先复用
        if self._free:
            slot = self._free.pop()
            self._reused += 1
        else:
            slot = self._next_slot
            self._next_slot += 1
        self._slots[slot] = effect
        heapq.heappush(self._heap, (expiry, self._seq, slot))
        self._created += 1
        self._last = effect

        if len(self._slots) > self._cap:
            # 超过容量：按最早到期淘汰（同到期时间按创建先后）。
            self._evict_earliest()

        return [self._copy(effect)]

    # ------------------------------------------------------------ 查询
    def active(self):
        """当前活动特效列表（按创建顺序，每项为只读副本）。"""
        return [self._copy(e) for e in self._ordered()]

    # 语义别名
    effects = active

    def count(self):
        return len(self._ordered())

    def __len__(self):
        return len(self._slots)

    def point(self, i=0):
        """第 i 个活动特效的接触点，返回 ``(x, y)`` float 元组。"""
        return self._effect_at(i)["point"]

    def normal(self, i=0):
        """第 i 个活动特效的碰撞法线（A 指向 B 的单位向量）。"""
        return self._effect_at(i)["normal"]

    def orientation(self, i=0):
        """第 i 个活动特效的朝向（法线的正交基，单位向量）。"""
        return self._effect_at(i)["orientation"]

    # 语义别名
    tangent = orientation

    def expiry(self, i=0):
        """第 i 个活动特效的到期逻辑时间。"""
        return self._effect_at(i)["expiry"]

    def remaining(self, i=0):
        """第 i 个活动特效距到期的剩余时间（非负）。"""
        return max(0.0, self._effect_at(i)["expiry"] - self._now)

    def effect(self, i=0):
        return self._copy(self._effect_at(i))

    # ------------------------------------------------------------ 统计
    def stats(self):
        """池统计：容量、活动数、创建/复用/淘汰/到期计数。"""
        self._prune()
        return {
            "capacity": self._cap,
            "active": len(self._slots),
            "created": self._created,
            "reused": self._reused,
            "evicted": self._evicted,
            "expired": self._expired,
        }

    def created_count(self):
        return self._created

    def reuse_count(self):
        return self._reused

    def evicted_count(self):
        return self._evicted

    def expired_count(self):
        return self._expired

    def free_count(self):
        self._prune()
        return self._cap - len(self._slots)

    def clear(self):
        """清空全部活动特效并归还槽位。"""
        self._slots.clear()
        self._free = list(range(self._cap))
        self._heap.clear()
        self._next_slot = 0

    def __repr__(self):
        return "CollisionFx(cap=%d, active=%d)" % (self._cap, len(self._slots))
