"""particleribbon 题面硬约束的独立回归测试。

仓库自带的 ``test_core.py`` 是 15 条冒烟规格；本文件用一条独立展开的
几何参照预言机与链式状态模拟，逐条核验题面约束：

* 双向链表维护轨迹点，淘汰/合并后 ``linked()`` 与手工指针遍历一致；
* 带顶点与逐点法线偏移一致（独立解析式，<= 1e-12）；
* 超过 max_len 从最旧端（拖尾尾部）淘汰，存活点正是最新的一段且不断链；
* 间距小于 min_dist 合并，合并计数可测；
* width=0 退化为中心线；
* 1 万点 push + strip 不超过 600 ms；
* 非法带宽与非法最大长度抛出可区分的异常类型（均为 ValueError 子类）；
* 同输入结果确定。

仅使用 Python 标准库与 pytest。
"""

import math
import time

import pytest

import particleribbon
from particleribbon import (
    ParticleRibbon,
    RibbonNode,
    RibbonError,
    InvalidWidthError,
    InvalidMaxLengthError,
    InvalidMinDistError,
    InvalidPointError,
    WidthError,
    BadWidthError,
    InvalidMaxLenError,
    InvalidLengthError,
    LengthError,
    PointError,
)


# ---------------------------------------------------------------------------
# 独立参照预言机：刻意不调用 ParticleRibbon 的法线实现。
# ---------------------------------------------------------------------------


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def oracle_normals(pts):
    """中心差分切向 + 固定 Z 参考侧向法线的独立逐式实现。"""
    n = len(pts)
    out = []
    for i in range(n):
        if n == 1:
            t = (1.0, 0.0, 0.0)
        elif i == 0:
            t = _sub(pts[1], pts[0])
        elif i == n - 1:
            t = _sub(pts[n - 1], pts[n - 2])
        else:
            t = _sub(pts[i + 1], pts[i - 1])
        tl = _norm(t)
        if tl == 0.0:
            t = (1.0, 0.0, 0.0)
        else:
            t = (t[0] / tl, t[1] / tl, t[2] / tl)
        nv = (-t[1], t[0], 0.0)
        nl = math.hypot(nv[0], nv[1])
        if nl == 0.0:
            out.append((0.0, 1.0, 0.0))
        else:
            out.append((nv[0] / nl, nv[1] / nl, 0.0))
    return out


def oracle_clip(points, max_len):
    """用普通列表独立模拟「弧长超限时从最旧端整段淘汰」的结果。"""
    pts = list(points)
    while len(pts) >= 2:
        total = sum(
            math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)
        )
        if total <= max_len:
            break
        pts.pop(0)  # 淘汰最旧端
    return pts


# ---------------------------------------------------------------------------
# 构造参数与可区分报错
# ---------------------------------------------------------------------------


def test_package_exports_main_api():
    assert particleribbon.ParticleRibbon is ParticleRibbon
    assert isinstance(RibbonNode(0.0, 0.0, 0.0), RibbonNode)
    assert issubclass(RibbonError, ValueError)


@pytest.mark.parametrize("bad_width", [-1.0, -0.25, float("nan"), float("inf"), "wide", None])
def test_invalid_width_distinct_error(bad_width):
    with pytest.raises(InvalidWidthError) as exc:
        ParticleRibbon(bad_width, 16)
    assert isinstance(exc.value, ValueError)
    # 带宽错误不得被误归类为最大长度错误
    assert not isinstance(exc.value, InvalidMaxLengthError)


@pytest.mark.parametrize("bad_len", [0, -1, -0.5, float("nan"), float("inf"), "8"])
def test_invalid_max_len_distinct_error(bad_len):
    with pytest.raises(InvalidMaxLengthError) as exc:
        ParticleRibbon(0.5, bad_len)
    assert isinstance(exc.value, ValueError)
    assert not isinstance(exc.value, InvalidWidthError)


def test_error_types_are_distinct_and_aliased():
    assert InvalidWidthError is not InvalidMaxLengthError
    assert issubclass(InvalidWidthError, RibbonError)
    assert issubclass(InvalidMaxLengthError, RibbonError)
    # 同类别名指向同一个异常类
    assert WidthError is InvalidWidthError
    assert BadWidthError is InvalidWidthError
    assert InvalidMaxLenError is InvalidMaxLengthError
    assert InvalidLengthError is InvalidMaxLengthError
    assert LengthError is InvalidMaxLengthError
    assert PointError is InvalidPointError
    # 第三参数非法时也是可区分的类型
    with pytest.raises(InvalidMinDistError):
        ParticleRibbon(0.5, 16, min_dist=-0.1)
    with pytest.raises(InvalidMinDistError):
        ParticleRibbon(0.5, 16, min_spacing=float("nan"))


def test_width_zero_is_legal():
    assert ParticleRibbon(0.0, 8).width == 0.0
    assert ParticleRibbon(0.0, 8, min_spacing=0.1).min_dist == 0.1


# ---------------------------------------------------------------------------
# 点校验
# ---------------------------------------------------------------------------


def test_bad_points_raise_value_error():
    r = ParticleRibbon(0.5, 16)
    for bad in [
        (0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        (0.0, 0.0, float("-inf")),
        "abc",
        None,
        (1.0, "x", 0.0),
    ]:
        with pytest.raises(ValueError):
            r.push(bad)


def test_list_point_accepted_and_push_returns_bool():
    r = ParticleRibbon(0.5, 16)
    result = r.push([1.0, 2.0, 3.0])
    assert result is True
    assert isinstance(result, bool)
    assert r.points() == [(1.0, 2.0, 3.0)]


# ---------------------------------------------------------------------------
# 空带
# ---------------------------------------------------------------------------


def test_empty_ribbon_contract():
    r = ParticleRibbon(0.5, 16)
    assert r.size() == 0
    assert len(r) == 0
    assert r.merge_count() == 0
    assert r.length() == 0.0
    assert r.linked() is True
    assert r.strip() == []
    assert r.points() == []
    assert r.normals() == []
    assert r.pairs() == []
    assert r.nodes() == []
    assert r.head is None and r.tail is None
    assert r.max_offset_error() == 0.0
    assert r.check_offsets() is True


# ---------------------------------------------------------------------------
# 双向链表与尾部淘汰
# ---------------------------------------------------------------------------


def test_eviction_from_oldest_keeps_chain_intact():
    r = ParticleRibbon(0.5, 16)
    for i in range(30):
        assert r.push((float(i), 0.0, 0.0)) is True

    # 30 个等距单位点总长 29；上限 16 恰好保留 x=13..29（17 个点，长 16）。
    assert r.size() == 17
    assert len(r) == 17
    assert r.linked() is True
    assert r.length() == pytest.approx(16.0, abs=1e-12)

    xs = [p[0] for p in r.points()]
    assert xs == [float(i) for i in range(13, 30)]
    assert r.head.point == (13.0, 0.0, 0.0)
    assert r.tail.point == (29.0, 0.0, 0.0)

    nodes = r.nodes()
    assert all(isinstance(n, RibbonNode) for n in nodes)
    assert len(nodes) == r.size()
    assert nodes[0].prev is None
    assert nodes[-1].next is None
    for a, b in zip(nodes, nodes[1:]):
        assert a.next is b
        assert b.prev is a
    # 反向遍历同样成立（linked() 已覆盖，这里再手工核对计数）
    cur = nodes[-1]
    back = 0
    while cur is not None:
        back += 1
        cur = cur.prev
    assert back == 17


def test_eviction_after_each_push_with_big_jumps():
    r = ParticleRibbon(0.5, 15)
    for x in (0.0, 10.0, 20.0, 30.0):
        r.push((x, 0.0, 0.0))
    # 每次追加后都可能触发淘汰；最终存活最新一段 [20, 30]，边长 10 <= 15。
    assert r.linked() is True
    assert r.points() == [(20.0, 0.0, 0.0), (30.0, 0.0, 0.0)]
    assert r.size() == 2
    assert r.length() == pytest.approx(10.0, abs=1e-12)


def test_single_edge_longer_than_max_keeps_only_newest():
    r = ParticleRibbon(0.5, 16)
    r.push((0.0, 0.0, 0.0))
    r.push((100.0, 0.0, 0.0))
    assert r.size() == 1
    assert r.points() == [(100.0, 0.0, 0.0)]
    assert r.linked() is True
    assert r.length() == 0.0
    assert r.head is r.tail


def test_clipping_matches_independent_list_oracle():
    points = [
        (0.0, 0.0, 0.0),
        (1.0, 0.2, 0.0),
        (2.2, -0.3, 0.1),
        (3.0, 0.4, 0.2),
        (4.7, 0.1, 0.0),
        (5.5, -0.5, -0.1),
        (7.0, 0.0, 0.0),
        (8.3, 0.6, 0.2),
    ]
    max_len = 6.0
    r = ParticleRibbon(0.5, max_len)
    for p in points:
        r.push(p)
    expected = oracle_clip(points, max_len)
    assert r.linked() is True
    actual = r.points()
    assert len(actual) == len(expected)
    for got, exp in zip(actual, expected):
        assert math.dist(got, exp) <= 1e-12
    assert r.length() <= max_len + 1e-9


# ---------------------------------------------------------------------------
# 近距合并
# ---------------------------------------------------------------------------


def test_merge_close_points_count_and_semantics():
    r = ParticleRibbon(0.5, 100, min_dist=0.5)
    assert r.push((0.0, 0.0, 0.0)) is True
    assert r.push((0.4, 0.0, 0.0)) is False  # 间距 0.4 < 0.5 -> 合并
    assert r.merge_count() == 1
    assert r.merges() == 1
    assert r.size() == 1
    assert r.points() == [(0.4, 0.0, 0.0)]  # 合并以最新采样更新尾节点
    assert r.linked() is True

    assert r.push((1.0, 0.0, 0.0)) is True  # 距尾 0.6 >= 0.5 -> 新增
    assert r.merge_count() == 1
    assert r.size() == 2
    assert r.points() == [(0.4, 0.0, 0.0), (1.0, 0.0, 0.0)]


def test_merge_keyword_alias_and_dense_stream():
    r = ParticleRibbon(0.5, 1000, min_spacing=0.1)
    n = 100
    returns = [r.push((i * 0.01, 0.0, 0.0)) for i in range(n)]
    assert returns[0] is True
    assert all(ret is False for ret in returns[1:])
    assert r.merge_count() == n - 1
    assert r.size() == 1
    assert r.points()[-1] == (99 * 0.01, 0.0, 0.0)
    assert r.linked() is True


def test_set_min_dist_takes_effect():
    r = ParticleRibbon(0.5, 100)
    r.push((0.0, 0.0, 0.0))
    r.push((0.2, 0.0, 0.0))
    assert r.merge_count() == 0  # 默认不合并
    r.set_min_dist(0.5)
    assert r.min_dist == 0.5
    r.push((0.3, 0.0, 0.0))  # 距当前尾 (0.2) 为 0.1 -> 合并进尾节点
    assert r.merge_count() == 1
    # 合并只把新采样并入最新节点；先前的 (0,0) 节点仍在链上。
    assert r.size() == 2
    assert r.points() == [(0.0, 0.0, 0.0), (0.3, 0.0, 0.0)]
    assert r.linked() is True


# ---------------------------------------------------------------------------
# 法线与带顶点一致性（独立预言机，<= 1e-12）
# ---------------------------------------------------------------------------


CURVED_PATHS = [
    [(float(i), 0.0, 0.0) for i in range(20)],
    [(i * 0.5, math.sin(i * 0.7), 0.3 * math.cos(i * 0.3)) for i in range(50)],
    [(math.cos(i * 0.35), math.sin(i * 0.35), 0.0) for i in range(40)],
    [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)],
]


@pytest.mark.parametrize("pts", CURVED_PATHS, ids=["straight", "sine3d", "circle", "corner"])
def test_strip_vertices_match_independent_normals(pts):
    width = 0.7
    half = width / 2.0
    r = ParticleRibbon(width, 1e9)
    for p in pts:
        r.push(p)

    normals_oracle = oracle_normals(pts)
    assert len(r.normals()) == len(pts)
    for got, exp in zip(r.normals(), normals_oracle):
        assert math.dist(got, exp) <= 1e-12
        assert abs(_norm(got) - 1.0) <= 1e-12

    verts = r.strip()
    assert isinstance(verts, list)
    assert len(verts) == 2 * len(pts)
    for i, point in enumerate(pts):
        n = normals_oracle[i]
        exp_left = (
            point[0] + n[0] * half,
            point[1] + n[1] * half,
            point[2] + n[2] * half,
        )
        exp_right = (
            point[0] - n[0] * half,
            point[1] - n[1] * half,
            point[2] - n[2] * half,
        )
        assert math.dist(verts[2 * i], exp_left) <= 1e-12
        assert math.dist(verts[2 * i + 1], exp_right) <= 1e-12
        # 同一截面左右顶点间距恰为带宽
        assert math.dist(verts[2 * i], verts[2 * i + 1]) == pytest.approx(
            width, abs=1e-12
        )

    assert r.check_offsets(1e-12) is True
    assert r.max_offset_error() <= 1e-12
    assert r.strip() == r.strip()  # 重复生成确定性一致
    assert all(
        isinstance(v, tuple) and len(v) == 3 and all(isinstance(c, float) for c in v)
        for v in verts
    )


def test_straight_line_known_sign_and_half_width():
    r = ParticleRibbon(0.5, 10)
    r.push((0.0, 0.0, 0.0))
    r.push((1.0, 0.0, 0.0))
    v = r.strip()
    # 行进方向 +X 的左法线为 +Y，半宽 0.25。
    assert math.dist(v[0], (0.0, 0.25, 0.0)) < 1e-15
    assert math.dist(v[1], (0.0, -0.25, 0.0)) < 1e-15
    assert math.dist(v[2], (1.0, 0.25, 0.0)) < 1e-15
    assert math.dist(v[3], (1.0, -0.25, 0.0)) < 1e-15


def test_single_point_default_normal():
    r = ParticleRibbon(0.4, 8)
    r.push((2.0, 3.0, 0.0))
    v = r.strip()
    assert len(v) == 2
    assert math.dist(v[0], (2.0, 3.2, 0.0)) < 1e-15
    assert math.dist(v[1], (2.0, 2.8, 0.0)) < 1e-15


def test_width_zero_degenerates_to_centerline():
    pts = [(0.0, 0.0, 0.0), (1.0, 0.5, 0.0), (2.0, -0.3, 0.2)]
    r = ParticleRibbon(0.0, 100)
    for p in pts:
        r.push(p)
    v = r.strip()
    assert len(v) == 2 * len(pts)
    for i, p in enumerate(pts):
        assert v[2 * i] == p
        assert v[2 * i + 1] == p
    assert r.centerline() == r.points() == [tuple(map(float, p)) for p in pts]
    for left, right in r.pairs():
        assert left == right
        assert left == (left[0], left[1], left[2])
    assert r.check_offsets(1e-12) is True


# ---------------------------------------------------------------------------
# 混合流不变量（合并 + 裁剪 + 几何一致性）
# ---------------------------------------------------------------------------


def test_mixed_stream_invariants():
    r = ParticleRibbon(0.3, 12.0, min_dist=0.2)
    state = 20261205
    for _ in range(500):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        x = (state / 0x7FFFFFFF) * 40.0 - 20.0
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        y = (state / 0x7FFFFFFF) * 40.0 - 20.0
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        z = (state / 0x7FFFFFFF) * 10.0 - 5.0
        r.push((x, y, z))

        assert r.linked() is True
        assert r.size() == len(r.nodes())
        assert r.length() <= r.max_len + 1e-9
        assert len(r.normals()) == r.size()
        assert len(r.strip()) == 2 * r.size()
        assert r.check_offsets(1e-12) is True
    assert r.merge_count() >= 0
    stats = r.stats()
    assert stats["linked"] is True
    assert stats["size"] == r.size()


# ---------------------------------------------------------------------------
# 确定性
# ---------------------------------------------------------------------------


def test_same_input_same_output():
    path = [
        (0.0, 0.0, 0.0),
        (1.3, 0.7, 0.1),
        (2.5, -0.4, 0.2),
        (4.0, 0.2, 0.3),
        (0.1, 0.05, 0.0),
    ]

    def build():
        r = ParticleRibbon(0.5, 16, min_dist=0.05)
        for p in path:
            r.push(p)
        return r.strip(), r.normals(), r.points(), r.merge_count(), r.size()

    assert build() == build()


def test_indexed_accessors_and_extra_aliases():
    from particleribbon import InvalidBandWidthError, BandwidthError

    assert InvalidBandWidthError is InvalidWidthError
    assert BandwidthError is InvalidWidthError

    r = ParticleRibbon(0.5, 10)
    r.push((0.0, 0.0, 0.0))
    r.push((1.0, 0.0, 0.0))
    assert r.point(1) == (1.0, 0.0, 0.0)
    assert r.normal(0) == (0.0, 1.0, 0.0)
    assert isinstance(r.node(0), RibbonNode)
    assert r.node(1) is r.tail
    assert r.vertex(0) == (0.0, 0.25, 0.0)
    assert r.vertex(1) == (0.0, -0.25, 0.0)


# ---------------------------------------------------------------------------
# 性能：1 万点 <= 600 ms
# ---------------------------------------------------------------------------


def test_ten_thousand_points_under_600ms():
    r = ParticleRibbon(0.5, 1e9)
    n = 10000
    t0 = time.perf_counter()
    for i in range(n):
        r.push((i * 0.01, math.sin(i * 0.1), 0.0))
    t_push = time.perf_counter() - t0
    vertices = r.strip()
    t_total = time.perf_counter() - t0

    assert r.size() == n
    assert len(vertices) == 2 * n
    assert r.linked() is True
    assert r.check_offsets(1e-12) is True
    assert t_total < 0.6, "10k push+strip took %.1f ms" % (t_total * 1000)
    # 分项也打印出来便于人工观察（-s 时可见）
    print(
        "\n10k ribbon: push %.1f ms, total(push+strip) %.1f ms"
        % (t_push * 1000, t_total * 1000)
    )


def test_ten_thousand_clipped_stream_under_600ms():
    r = ParticleRibbon(0.5, 16.0, min_dist=0.0)
    n = 10000
    t0 = time.perf_counter()
    for i in range(n):
        r.push((float(i), 0.0, 0.0))
    t_push = time.perf_counter() - t0
    r.strip()
    t_total = time.perf_counter() - t0
    assert r.size() <= 17
    assert r.linked() is True
    assert t_total < 0.6, "10k clipped push+strip took %.1f ms" % (t_total * 1000)
    print(
        "\n10k clipped ribbon: push %.1f ms, survivors=%d, total %.1f ms"
        % (t_push * 1000, r.size(), t_total * 1000)
    )
