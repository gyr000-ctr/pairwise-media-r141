"""collisionfx 题面硬约束的数值化回归测试（仅标准库 + pytest）。

仓库自带的 ``tests/test_core.py`` 是题面原始的 15 条接口冒烟用例，覆盖
接口存在性；本文件把题面的六条硬约束逐条数值化断言，保证仓库自身的验收
命令就能重新核对它们：

1. 接触点与解析求交 ≤1e-9（含相切、内含、随机位姿）；
2. 特效朝向与法线正交 ≤1e-12（且法线/朝向均为单位向量）；
3. 同时碰撞超过池容量时按最早到期淘汰（可测）；
4. 无碰撞不生成特效（可测）；
5. 1 万次碰撞不超过 600 ms；
6. 非法碰撞对与非法池容量可区分报错。

另附池化复用、到期清理、确定性与输入不被修改等性质测试。
"""

import math
import time

import pytest

import collisionfx
from collisionfx import (
    CollisionFx,
    CollisionFxError,
    InvalidCapacityError,
    InvalidPairError,
    InvalidRadiusError,
    InvalidPointError,
)

CONTACT_EPS = 1e-9
ORTHO_EPS = 1e-12


def _analytic_contact(pa, ra, pb, rb):
    """独立实现的解析接触点。

    取 A 表面点 pa+n*ra 与 B 表面点 pb-n*rb 的中点，
    重叠深度 pen = ra+rb-d，n 为 A 指向 B 的单位向量。
    不相交返回 None。
    """
    dx, dy = pb[0] - pa[0], pb[1] - pa[1]
    d = math.hypot(dx, dy)
    if d > ra + rb:
        return None
    if d == 0.0:
        return (pa[0] + (ra - rb) / 2.0, pa[1])
    nx, ny = dx / d, dy / d
    pen = ra + rb - d
    return (pa[0] + nx * (ra - pen / 2.0), pa[1] + ny * (ra - pen / 2.0))


def _analytic_normal(pa, pb):
    dx, dy = pb[0] - pa[0], pb[1] - pa[1]
    d = math.hypot(dx, dy)
    if d == 0.0:
        return (1.0, 0.0)
    return (dx / d, dy / d)


def _collide_into(pool, a, b):
    """执行一次碰撞并返回 0 号特效（用于隔离读取本次几何）。"""
    out = pool.collide(a, b)
    assert out, "期望发生碰撞: %r vs %r" % (a, b)
    return out[0]


# ---------------------------------------------------------------- 1. 接触点
CASES_CONTACT = [
    # (pa, ra, pb, rb)
    ((0.0, 0.0), 1.0, (2.0, 0.0), 1.0),                 # 外切于原点连线中点
    ((0.0, 0.0), 3.0, (1.0, 0.0), 5.5),                 # 大圆套小圆、明显重叠
    ((0.0, 0.0), 1.0, (0.0, 2.0), 1.0),                 # 竖直相切
    ((1.5, -2.0), 0.5, (2.1, -1.3), 0.9),               # 任意位姿
    ((5.0, 5.0), 0.2, (5.3, 4.7), 0.3),                 # 小半径斜向
    ((-3.4, 7.2), 1.7, (0.1, 3.9), 3.4),                # 负坐标、斜向
    ((0.0, 0.0), 1.0, (1.5, 0.0), 1.0),                 # 深度重合
]


@pytest.mark.parametrize("pa,ra,pb,rb", CASES_CONTACT,
                         ids=[str(i) for i in range(len(CASES_CONTACT))])
def test_contact_matches_analytic(pa, ra, pb, rb):
    pool = CollisionFx(4)
    out = pool.collide((pa, ra), (pb, rb))
    got = out[0]["point"]
    want = _analytic_contact(pa, ra, pb, rb)
    assert math.dist(got, want) <= CONTACT_EPS
    # 接触点在中心连线上，沿法线的带符号投影等于 ra - pen/2（两侧表面点中点）。
    d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
    nx, ny = _analytic_normal(pa, pb)
    pen = ra + rb - d
    proj = (got[0] - pa[0]) * nx + (got[1] - pa[1]) * ny
    assert abs(proj - (ra - pen / 2.0)) <= CONTACT_EPS


def test_contact_analytic_over_grid():
    """网格扫描：每一组位姿的接触点都逐点落在解析解 1e-9 内。"""
    worst = 0.0
    for ix in range(-4, 5):
        for iy in range(-4, 5):
            for k in range(1, 4):
                pa = (0.0, 0.0)
                ra = 1.0
                pb = (ix * 0.5, iy * 0.5)
                rb = 0.5 * k
                want = _analytic_contact(pa, ra, pb, rb)
                if want is None:
                    continue
                pool = CollisionFx(1)
                out = pool.collide((pa, ra), (pb, rb))
                assert out
                worst = max(worst, math.dist(out[0]["point"], want))
    assert worst <= CONTACT_EPS


def test_contact_exact_at_tangency():
    """相切时接触点严格等于公共切点（误差为 0）。"""
    pool = CollisionFx(2)
    out = pool.collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0))
    assert out[0]["point"] == (1.0, 0.0)
    # 斜向相切也严格落在表面
    ang = math.radians(37.0)
    pb = (math.cos(ang) * 2.0, math.sin(ang) * 2.0)
    out = pool.collide(((0.0, 0.0), 0.75), (pb, 1.25))
    assert math.dist(out[0]["point"], (math.cos(ang) * 0.75,
                                       math.sin(ang) * 0.75)) <= CONTACT_EPS


def test_contact_no_displacement_outside_tangency():
    """未相切时不允许“吸入”接触点：距离 > 半径和必须不生成。"""
    pool = CollisionFx(2)
    assert pool.collide(((0.0, 0.0), 1.0), ((2.000001, 0.0), 1.0)) == []


# ---------------------------------------------------------------- 2. 法线/朝向
ALL_GEOMETRY = CASES_CONTACT


@pytest.mark.parametrize("pa,ra,pb,rb", ALL_GEOMETRY,
                         ids=[str(i) for i in range(len(ALL_GEOMETRY))])
def test_normal_unit_and_matches_analytic(pa, ra, pb, rb):
    pool = CollisionFx(4)
    e = _collide_into(pool, (pa, ra), (pb, rb))
    n = e["normal"]
    assert abs(math.hypot(n[0], n[1]) - 1.0) <= CONTACT_EPS
    want = _analytic_normal(pa, pb)
    # 法线与解析方向一致（同向，点积 = 1）
    assert abs((n[0] * want[0] + n[1] * want[1]) - 1.0) <= 1e-12


@pytest.mark.parametrize("k", range(1, 90))
def test_orientation_orthogonal_to_normal(k):
    ang = k * 0.07
    pb = (math.cos(ang) * 1.9, math.sin(ang) * 1.9)
    pool = CollisionFx(2)
    e = _collide_into(pool, ((0.0, 0.0), 1.0), (pb, 1.0))
    n, t = e["normal"], e["orientation"]
    dot = n[0] * t[0] + n[1] * t[1]
    assert abs(dot) <= ORTHO_EPS
    assert abs(math.hypot(t[0], t[1]) - 1.0) <= CONTACT_EPS


def test_orientation_is_perpendicular_rotation():
    pool = CollisionFx(2)
    e = _collide_into(pool, ((0.0, 0.0), 1.0), ((0.0, 2.0), 1.0))
    n, t = e["normal"], e["orientation"]
    assert n == (0.0, 1.0)
    assert t == (-1.0, 0.0)


def test_normal_and_point_accessors_agree_with_effect():
    pool = CollisionFx(4)
    e = _collide_into(pool, ((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0))
    # 活动特效按创建顺序，0 号即本次
    assert pool.point(0) == e["point"]
    assert pool.normal(0) == e["normal"]
    assert pool.orientation(0) == e["orientation"]
    assert isinstance(pool.point(0)[0], float)
    assert isinstance(pool.normal(0), tuple)
    assert isinstance(pool.active(), list)


# ---------------------------------------------------------------- 3. 池容量淘汰
def test_overflow_evicts_earliest_expiry():
    # 到期时间由 ttl 控制；最早到期的必须被淘汰，而不是最后创建的。
    pool = CollisionFx(2)
    pool.collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0), ttl=5.0)   # expiry 5
    pool.collide(((10.0, 0.0), 1.0), ((11.5, 0.0), 1.0), ttl=1.0)  # expiry 1
    pool.collide(((20.0, 0.0), 1.0), ((21.5, 0.0), 1.0), ttl=3.0)  # expiry 3
    # 容量 2，第三次碰撞后应淘汰 expiry=1 的那个
    assert pool.count() == 2
    assert pool.evicted_count() == 1
    expiries = sorted(e["expiry"] for e in pool.active())
    assert expiries == [3.0, 5.0]
    # 被淘汰者（expiry=1）不再出现在活动集
    assert all(e["expiry"] != 1.0 for e in pool.active())


def test_overflow_earliest_expiry_with_clock():
    pool = CollisionFx(3, life=10.0)
    pool.collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0), now=0.0)   # expiry 10
    pool.collide(((10.0, 0.0), 1.0), ((11.5, 0.0), 1.0), now=1.0)  # expiry 11
    pool.collide(((20.0, 0.0), 1.0), ((21.5, 0.0), 1.0), now=2.0)  # expiry 12
    pool.collide(((30.0, 0.0), 1.0), ((31.5, 0.0), 1.0), now=3.0)  # expiry 13
    assert pool.count() == 3
    assert sorted(e["expiry"] for e in pool.active()) == [11.0, 12.0, 13.0]
    # 淘汰的是 now=0 创建者（seq 最小）
    assert [e["seq"] for e in pool.active()] == [2, 3, 4]


def test_simultaneous_same_expiry_evicts_oldest_first():
    pool = CollisionFx(3)
    for i in range(6):
        pool.collide(((float(i), 0.0), 1.0), ((float(i) + 2.0, 0.0), 1.0))
    assert pool.count() == 3
    assert [e["seq"] for e in pool.active()] == [4, 5, 6]


def test_capacity_never_exceeded():
    pool = CollisionFx(5)
    for i in range(100):
        pool.collide(((float(i), 0.0), 1.0), ((float(i) + 1.5, 0.0), 1.0))
        assert len(pool.active()) <= 5


def test_eviction_counter_matches_overflow_count():
    cap = 4
    pool = CollisionFx(cap)
    n = 20
    for i in range(n):
        pool.collide(((float(i), 0.0), 1.0), ((float(i) + 1.5, 0.0), 1.0))
    assert pool.evicted_count() == n - cap


# ---------------------------------------------------------------- 4. 无碰撞
def test_no_collision_generates_nothing():
    pool = CollisionFx(8)
    assert pool.collide(((0.0, 0.0), 1.0), ((9.0, 0.0), 1.0)) == []
    assert pool.active() == []
    assert pool.count() == 0
    assert pool.created_count() == 0
    assert pool.stats()["active"] == 0
    # 后续真实碰撞不受此前 miss 影响
    out = pool.collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0))
    assert len(out) == 1
    assert pool.created_count() == 1


def test_miss_does_not_evict_or_mutate():
    pool = CollisionFx(1)
    pool.collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0))
    before = pool.active()
    pool.collide(((0.0, 0.0), 1.0), ((50.0, 0.0), 1.0))  # miss
    assert pool.active() == before
    assert pool.evicted_count() == 0


def test_far_and_tangent_boundary():
    pool = CollisionFx(4)
    assert pool.collide(((0.0, 0.0), 1.0), ((2.0000001, 0.0), 1.0)) == []
    assert len(pool.collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0))) == 1


# ---------------------------------------------------------------- 5. 性能
def test_ten_thousand_collisions_under_600ms():
    pool = CollisionFx(64)
    t0 = time.perf_counter()
    hits = 0
    for i in range(10000):
        x = float(i % 997)
        y = float(i % 331)
        out = pool.collide(((x, y), 1.0), ((x + 1.5, y + 0.5), 1.0))
        if out:
            hits += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert hits == 10000
    assert elapsed_ms <= 600.0, "1 万次碰撞耗时 %.1f ms" % elapsed_ms


def test_ten_thousand_misses_under_600ms():
    pool = CollisionFx(64)
    t0 = time.perf_counter()
    for i in range(10000):
        x = float(i)
        pool.collide(((x, 0.0), 1.0), ((x + 9.0, 0.0), 1.0))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert pool.count() == 0
    assert elapsed_ms <= 600.0


# ---------------------------------------------------------------- 6. 错误区分
def test_invalid_capacity_distinct_type():
    with pytest.raises(InvalidCapacityError) as info:
        CollisionFx(0)
    assert isinstance(info.value, ValueError)
    for bad in (-1, 1.5, "x", None, float("nan"), float("inf"), True):
        with pytest.raises(InvalidCapacityError):
            CollisionFx(bad)


def test_invalid_pair_distinct_from_capacity():
    pool = CollisionFx(4)
    bad_pairs = [
        (((0.0, 0.0),), ((1.0, 0.0), 1.0)),          # 1 元组
        (((0.0, 0.0), 1.0), ((1.0, 0.0),)),          # 1 元组（尾随逗号）
        (((0.0, 0.0, 0.0), 1.0), ((1.0, 0.0), 1.0)),  # 3 分量点
        ((0.0, 1.0), ((1.0, 0.0), 1.0)),              # 点/半径结构错位
        (((0.0, 0.0), 1.0), None),                    # None
    ]
    for a, b in bad_pairs:
        with pytest.raises(InvalidPairError):
            pool.collide(a, b)
    # 两类错误类型互不继承，可按类型区分捕获
    assert not issubclass(InvalidPairError, InvalidCapacityError)
    assert not issubclass(InvalidCapacityError, InvalidPairError)


def test_invalid_radius_type():
    pool = CollisionFx(4)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(InvalidRadiusError):
            pool.collide(((0.0, 0.0), bad), ((1.0, 0.0), 1.0))
    assert not issubclass(InvalidRadiusError, InvalidCapacityError)


def test_non_finite_point_raises():
    pool = CollisionFx(4)
    for bad in ((float("nan"), 0.0), (float("inf"), 0.0), ("a", 0.0), (0.0,)):
        with pytest.raises((InvalidPointError, InvalidPairError)):
            pool.collide((bad, 1.0), ((1.0, 0.0), 1.0))
    assert issubclass(InvalidPointError, InvalidPairError)


def test_error_classes_share_valueerror_base():
    for cls in (InvalidCapacityError, InvalidPairError, InvalidRadiusError,
                InvalidPointError, CollisionFxError):
        assert issubclass(cls, ValueError)


# ---------------------------------------------------------------- 复用/清理
def test_pool_reuses_slots_after_expiry():
    # ttl 指定的到期时间可精确控制：两个短期 + 一个长期，推进后短期到期。
    pool = CollisionFx(2, life=10.0)
    pool.collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0), ttl=1.0)   # expiry 1
    pool.collide(((5.0, 0.0), 1.0), ((7.0, 0.0), 1.0), ttl=1.0)   # expiry 1
    pool.advance(1.5)  # 两个都到期
    assert pool.count() == 0
    pool.collide(((9.0, 0.0), 1.0), ((11.0, 0.0), 1.0), ttl=5.0)
    assert pool.count() == 1
    assert pool.reuse_count() == 1
    assert pool.expired_count() == 2


def test_expiry_removes_effects():
    pool = CollisionFx(2, life=10.0)
    pool.collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0), ttl=1.0)  # expiry 1
    assert pool.count() == 1
    pool.set_time(0.999)
    assert pool.count() == 1
    pool.set_time(1.0)  # 恰好到期（<= 当前时钟即清理）
    assert pool.count() == 0
    assert pool.active() == []
    assert pool.free_count() == 2
    assert pool.expired_count() == 1


# ---------------------------------------------------------------- 性质
def test_input_not_mutated():
    a = ((0.0, 0.0), 1.0)
    b = ((2.0, 0.0), 1.0)
    sa, sb = repr(a), repr(b)
    pool = CollisionFx(4)
    pool.collide(a, b)
    assert repr(a) == sa and repr(b) == sb


def test_active_is_copy_not_internal_state():
    pool = CollisionFx(4)
    pool.collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0))
    out = pool.active()
    out[0]["point"] = (999.0, 999.0)
    assert pool.active()[0]["point"] != (999.0, 999.0)


def test_determinism_across_instances():
    def run():
        pool = CollisionFx(4)
        for i in range(12):
            pool.collide(((float(i), 0.0), 1.0), ((float(i) + 1.5, 0.0), 1.0))
        return [dict(e) for e in pool.active()]

    assert run() == run()


def test_active_ordered_by_creation():
    pool = CollisionFx(4)
    for i in range(3):
        pool.collide(((float(i), 0.0), 1.0), ((float(i) + 2.0, 0.0), 1.0))
    seqs = [e["seq"] for e in pool.active()]
    assert seqs == sorted(seqs)
    assert seqs == [1, 2, 3]
