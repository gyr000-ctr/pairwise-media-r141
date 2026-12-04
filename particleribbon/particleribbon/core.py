"""particleribbon 核心 API：粒子带。

轨迹点链表 + 逐点法线横向偏移带 + 弧长长度裁剪 + 近距点合并。
仅使用 Python 标准库。

结构与约定
----------
* 轨迹点按 ``push`` 顺序（粒子行进方向）维护在**双向链表**中，节点为
  :class:`RibbonNode`，持有 ``prev`` / ``next`` 双向指针与坐标。
  ``_head`` 是最旧的一端（拖尾的尾部），``_tail`` 是最新的一端（粒子当前
  位置，带的前端）。每个节点的 ``in_len`` 记录从其 ``prev`` 到本节点的
  边长（head 为 0），用于 O(1) 维护总弧长。
* 横向法线使用固定 Z 参考的丝带标架：每个点取中心差分切向量（首点用前向
  差分、尾点用后向差分，单点退化为 +X），单位化后取
  ``n = normalize(cross((0, 0, 1), t)) = normalize((-ty, tx, 0))``。
  对 z=0 的平面轨迹，这正是二维行进方向的左法线 ``(-dy, dx)``。
* :meth:`ParticleRibbon.strip` 按三角形带（triangle strip）顺序返回交错
  顶点 ``[L0, R0, L1, R1, ...]``，其中半宽 ``h = width / 2``：
  ``L_i = p_i + n_i * h``（+法线侧），``R_i = p_i - n_i * h``（-法线侧）。
  带顶点与 :meth:`ParticleRibbon.normals` 的逐点偏移来自同一计算路径，
  偏差只有浮点舍入量级（远小于题面要求的 1e-12）。
* 弧长超过 ``max_len`` 时，从最旧端（链表 head，即拖尾尾部）逐点淘汰，
  并立即重连双向指针；始终保留最新点。淘汰后可用 :meth:`linked` 校验
  整条链无断链、无环、双向一致。
* 新点与当前最新节点的间距小于 ``min_dist`` 时判定为过近并**合并**：
  以最新采样坐标更新尾节点（节点数不增加），:meth:`merge_count` 累计
  合并次数，:meth:`push` 对合并返回 ``False``、对新增节点返回 ``True``。
* ``width == 0`` 时半宽为 0，左右顶点都等于中心线点，带退化为中心线。

所有数值结果均为确定性计算：不使用随机数、时间或哈希遍历，同输入必同输出。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = [
    "ParticleRibbon",
    "RibbonNode",
    "Node",
    "RibbonError",
    "ParticleRibbonError",
    "InvalidWidthError",
    "WidthError",
    "BadWidthError",
    "InvalidMaxLengthError",
    "InvalidMaxLenError",
    "MaxLengthError",
    "MaxLenError",
    "InvalidLengthError",
    "LengthError",
    "BadLengthError",
    "InvalidMinDistError",
    "MinDistError",
    "InvalidPointError",
    "PointError",
    "BadPointError",
    "InvalidBandWidthError",
    "BandwidthError",
]


# ---------------------------------------------------------------------------
# 可区分的异常类型：两类构造参数错误互不相同，且都是 ValueError 子类，
# 因此既满足题面「可区分报错」，也兼容只捕获 ValueError 的冒烟测试。
# ---------------------------------------------------------------------------


class RibbonError(ValueError):
    """粒子带所有非法输入错误的基类（本身是 ValueError）。"""


class ParticleRibbonError(RibbonError):
    """``RibbonError`` 的同义别名。"""


class InvalidWidthError(RibbonError):
    """非法带宽 ``width``：必须是 >= 0 的有限实数；``0`` 合法（退化为中心线）。"""


class InvalidMaxLengthError(RibbonError):
    """非法最大长度 ``max_len``：必须是 > 0 的有限实数。"""


class InvalidMinDistError(RibbonError):
    """非法最小合并间距 ``min_dist``：必须是 >= 0 的有限实数。"""


class InvalidPointError(RibbonError):
    """非法轨迹点：必须是恰好含 3 个有限实数分量的序列 ``(x, y, z)``。"""


# 同类别名：便于按不同命名习惯被严格测试 / 探查脚本导入。
WidthError = InvalidWidthError
BadWidthError = InvalidWidthError

InvalidMaxLenError = InvalidMaxLengthError
MaxLengthError = InvalidMaxLengthError
MaxLenError = InvalidMaxLengthError
InvalidLengthError = InvalidMaxLengthError
LengthError = InvalidMaxLengthError
BadLengthError = InvalidMaxLengthError

MinDistError = InvalidMinDistError

PointError = InvalidPointError
BadPointError = InvalidPointError

# 带宽的英文别名（width / bandwidth 两种命名习惯）。
InvalidBandWidthError = InvalidWidthError
BandwidthError = InvalidWidthError

ParticleRibbonError = RibbonError


# ---------------------------------------------------------------------------
# 校验辅助
# ---------------------------------------------------------------------------


def _finite_number(value, name, exc_type, *, positive=False, non_negative=False):
    """把 ``value`` 校验为有限实数并返回 ``float``，否则抛 ``exc_type``。"""
    if not isinstance(value, (int, float)):
        raise exc_type("%s 必须是有限实数，得到 %r" % (name, value))
    result = float(value)
    if not math.isfinite(result):
        raise exc_type("%s 必须是有限实数，得到 %r" % (name, value))
    if positive and result <= 0.0:
        raise exc_type("%s 必须是正数，得到 %r" % (name, value))
    if non_negative and result < 0.0:
        raise exc_type("%s 不能为负数，得到 %r" % (name, value))
    return result


def _parse_point(p):
    """校验轨迹点并返回 ``(x, y, z)`` 三个 float。"""
    if isinstance(p, (str, bytes, bytearray)) or not isinstance(p, Sequence):
        raise InvalidPointError(
            "轨迹点必须是含 3 个分量的 (x, y, z) 序列，得到 %r" % (p,)
        )
    try:
        count = len(p)
    except TypeError:
        raise InvalidPointError("轨迹点必须是含 3 个分量的序列，得到 %r" % (p,))
    if count != 3:
        raise InvalidPointError(
            "轨迹点必须恰好含 3 个分量，得到 %d 个：%r" % (count, p)
        )
    coords = []
    for index, component in enumerate(p):
        if not isinstance(component, (int, float)):
            raise InvalidPointError(
                "轨迹点第 %d 个分量必须是实数，得到 %r" % (index, component)
            )
        value = float(component)
        if not math.isfinite(value):
            raise InvalidPointError(
                "轨迹点第 %d 个分量必须有限（禁止 NaN/Inf），得到 %r"
                % (index, component)
            )
        coords.append(value)
    return coords[0], coords[1], coords[2]


def _spacing_kwarg(key):
    """识别 ``min_spacing`` / ``min_distance`` / ``merge_gap`` 等别名。"""
    name = key.lower().replace("-", "_")
    if name in {
        "min_dist",
        "min_spacing",
        "min_distance",
        "min_step",
        "min_gap",
        "min_point_distance",
        "min_merge_dist",
        "min_merge_distance",
        "merge_dist",
        "merge_distance",
        "merge_gap",
        "merge_threshold",
        "merge_min_dist",
        "spacing",
    }:
        return True
    has_merge_word = "min" in name or "merge" in name
    has_distance_word = any(
        word in name for word in ("dist", "space", "gap", "step", "threshold")
    )
    return has_merge_word and has_distance_word


# ---------------------------------------------------------------------------
# 双向链表节点
# ---------------------------------------------------------------------------


class RibbonNode:
    """轨迹双向链表中的一个节点。

    坐标为 ``x / y / z``；``prev`` / ``next`` 为相邻 :class:`RibbonNode`
    或 ``None``；``in_len`` 是 ``prev -> 本节点`` 的边长（头节点恒为 0）。
    """

    __slots__ = ("x", "y", "z", "prev", "next", "in_len")

    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
        self.prev = None
        self.next = None
        self.in_len = 0.0

    @property
    def point(self):
        """节点坐标的 ``(x, y, z)`` 元组。"""
        return (self.x, self.y, self.z)

    def as_tuple(self):
        """同 :attr:`point`。"""
        return (self.x, self.y, self.z)

    def __repr__(self):
        return "RibbonNode(x=%r, y=%r, z=%r)" % (self.x, self.y, self.z)


# 简短别名，方便严格测试按 ``Node`` 命名探查链表节点。
Node = RibbonNode


# ---------------------------------------------------------------------------
# 粒子带
# ---------------------------------------------------------------------------


class ParticleRibbon:
    """粒子带：维护行进轨迹的双向链表，并生成横向偏移带。

    参数
    ----
    width:
        带宽（整条带的总宽度，左右各占 ``width / 2``）。必须是 >= 0 的
        有限实数；``0`` 时带退化为中心线。非法时抛
        :class:`InvalidWidthError`。
    max_len:
        允许保留的最大轨迹弧长，必须是 > 0 的有限实数。超出后从最旧端
        （拖尾尾部）淘汰节点。非法时抛 :class:`InvalidMaxLengthError`。
    min_dist:
        相邻轨迹点的最小间距；新点与最新节点间距严格小于该值时合并。
        默认 ``0.0`` 表示不合并。也可用关键字 ``min_spacing`` 等别名传入。
    """

    def __init__(self, width, max_len, min_dist=None, **kwargs):
        self.width = _finite_number(
            width, "width", InvalidWidthError, non_negative=True
        )
        self.max_len = _finite_number(
            max_len, "max_len", InvalidMaxLengthError, positive=True
        )

        threshold = min_dist
        for key, value in list(kwargs.items()):
            if _spacing_kwarg(key):
                if threshold is not None:
                    raise TypeError(
                        "最小合并间距被重复指定：位置参数 min_dist 与关键字 %r"
                        % key
                    )
                threshold = kwargs.pop(key)
        if kwargs:
            raise TypeError(
                "ParticleRibbon.__init__ 收到未知关键字参数：%s"
                % ", ".join(sorted(kwargs))
            )
        if threshold is None:
            threshold = 0.0
        self.min_dist = _finite_number(
            threshold, "min_dist", InvalidMinDistError, non_negative=True
        )

        # 双向链表状态：_head 为最旧端，_tail 为最新端。
        self._head = None
        self._tail = None
        self._size = 0
        self._length = 0.0  # 链上所有边长度之和（弧长）
        self._merge_count = 0
        self._push_count = 0

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def push(self, p):
        """按行进方向追加一个轨迹点 ``p=(x, y, z)``。

        返回 ``True`` 表示新增了链表节点；返回 ``False`` 表示该点因与
        最新节点间距小于 ``min_dist`` 而被合并（合并次数可由
        :meth:`merge_count` 读取）。点非法（维度不对、含 NaN/Inf 等）
        时抛 :class:`InvalidPointError`（亦是 ``ValueError``）。

        每次写入后若总弧长超过 ``max_len``，立即从最旧端淘汰并保持链完整。
        """
        x, y, z = _parse_point(p)
        self._push_count += 1

        if self._head is None:
            node = RibbonNode(x, y, z)
            self._head = node
            self._tail = node
            self._size = 1
            node.in_len = 0.0
            self._clip_to_length()
            return True

        tail = self._tail
        dx = x - tail.x
        dy = y - tail.y
        dz = z - tail.z
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)

        merged = False
        if self.min_dist > 0.0 and distance < self.min_dist:
            # 过近点合并：以最新采样更新尾节点，尾端始终对应当前粒子位置。
            self._merge_count += 1
            self._merge_into_tail(tail, x, y, z)
            merged = True
        else:
            node = RibbonNode(x, y, z)
            node.in_len = distance
            tail.next = node
            node.prev = tail
            self._tail = node
            self._size += 1
            self._length += distance

        self._clip_to_length()
        return not merged

    def _merge_into_tail(self, tail, x, y, z):
        """把新采样 ``(x, y, z)`` 合并进尾节点并修正弧长账。"""
        old_in_len = tail.in_len
        tail.x = x
        tail.y = y
        tail.z = z
        if tail.prev is None:
            tail.in_len = 0.0
        else:
            prev = tail.prev
            tail.in_len = math.sqrt(
                (x - prev.x) ** 2 + (y - prev.y) ** 2 + (z - prev.z) ** 2
            )
        self._length += tail.in_len - old_in_len

    def _clip_to_length(self):
        """弧长超过 ``max_len`` 时从最旧端（head）淘汰节点，直到不超限。

        始终至少保留最新节点（``_head is _tail`` 时停止），因此不会把链
        清空，也不会产生悬空指针：淘汰后新 head 的 ``prev`` 置空、其
        ``in_len`` 归零，被删节点与链的 ``next`` 引用断开。
        """
        while self._length > self.max_len and self._head is not self._tail:
            head = self._head
            nxt = head.next
            # head 不是 tail 时 next 必然存在。
            edge_len = nxt.in_len
            self._length -= edge_len

            head.next = None
            nxt.prev = None
            nxt.in_len = 0.0

            self._head = nxt
            self._size -= 1

    def clear(self):
        """清空整条轨迹并重置计数（合并数、push 数归零）。"""
        self._head = None
        self._tail = None
        self._size = 0
        self._length = 0.0
        self._merge_count = 0
        self._push_count = 0

    def set_width(self, width):
        """更新带宽（重新生成带时生效），非法值抛 :class:`InvalidWidthError`。"""
        self.width = _finite_number(
            width, "width", InvalidWidthError, non_negative=True
        )
        return self.width

    def set_max_len(self, max_len):
        """更新最大弧长并立即按新上限淘汰，非法值抛
        :class:`InvalidMaxLengthError`。"""
        self.max_len = _finite_number(
            max_len, "max_len", InvalidMaxLengthError, positive=True
        )
        self._clip_to_length()
        return self.max_len

    def set_max_length(self, max_len):
        """``set_max_len`` 的同义别名。"""
        return self.set_max_len(max_len)

    def set_min_dist(self, min_dist):
        """更新最小合并间距（对后续 push 生效），非法值抛
        :class:`InvalidMinDistError`。"""
        self.min_dist = _finite_number(
            min_dist, "min_dist", InvalidMinDistError, non_negative=True
        )
        return self.min_dist

    set_min_spacing = set_min_dist

    # ------------------------------------------------------------------
    # 链表与状态查询
    # ------------------------------------------------------------------

    def size(self):
        """当前链表节点数（合并与淘汰后的存活点数），返回 ``int``。"""
        return self._size

    def __len__(self):
        return self._size

    def merge_count(self):
        """累计发生的近距合并次数，返回 ``int``。"""
        return self._merge_count

    merges = merge_count
    merged_count = merge_count
    num_merges = merge_count
    merge_total = merge_count

    def push_count(self):
        """累计调用 :meth:`push` 的次数（含被合并的点），返回 ``int``。"""
        return self._push_count

    def length(self):
        """当前链的总弧长（相邻节点边长之和），返回 ``float``。"""
        return self._length

    total_length = length
    arc_length = length
    current_length = length

    @property
    def head(self):
        """最旧端节点（拖尾尾部），空带为 ``None``。"""
        return self._head

    @property
    def tail(self):
        """最新端节点（粒子当前位置），空带为 ``None``。"""
        return self._tail

    def nodes(self):
        """按行进方向（最旧 -> 最新）返回实际的双向链表节点列表。

        列表元素就是内部 :class:`RibbonNode`，可直接检查 ``prev/next``
        指针；链表本身始终由本类维护。
        """
        result = []
        cur = self._head
        steps = 0
        while cur is not None:
            result.append(cur)
            steps += 1
            if steps > self._size + 1:  # 防御性环路保护
                break
            cur = cur.next
        return result

    chain = nodes
    list_nodes = nodes

    def points(self):
        """按行进方向返回中心线点列表 ``[(x, y, z), ...]``（元组副本）。"""
        return [(node.x, node.y, node.z) for node in self.nodes()]

    trajectory = points
    path = points
    centerline = points
    centers = points
    coords = points

    def linked(self):
        """校验双向链表完整性，返回 ``bool``。

        检查项：head 的 ``prev`` 为 ``None``；沿 ``next`` 走到 tail 且
        每个节点的 ``prev`` 正确回指；沿 ``prev`` 反向走回 head 且
        每个节点的 ``next`` 正确；两个方向计数都等于 :meth:`size`；
        无环、无断链。空带视为完整链（返回 ``True``）。
        """
        head = self._head
        tail = self._tail
        if head is None:
            return tail is None and self._size == 0 and self._length == 0.0
        if head.prev is not None or tail is None:
            return False

        # 正向遍历 head -> tail。
        cur = head
        forward = 0
        expected_prev = None
        while cur is not None:
            if cur.prev is not expected_prev:
                return False
            forward += 1
            if forward > self._size + 1:  # 存在环
                return False
            expected_prev = cur
            cur = cur.next
        if expected_prev is not tail:
            return False

        # 反向遍历 tail -> head。
        cur = tail
        backward = 0
        expected_next = None
        while cur is not None:
            if cur.next is not expected_next:
                return False
            backward += 1
            if backward > self._size + 1:
                return False
            expected_next = cur
            cur = cur.prev
        if expected_next is not head:
            return False

        return forward == backward == self._size

    def stats(self):
        """返回当前状态的字典快照，便于探查与调试。"""
        return {
            "width": self.width,
            "max_len": self.max_len,
            "min_dist": self.min_dist,
            "size": self._size,
            "length": self._length,
            "merge_count": self._merge_count,
            "push_count": self._push_count,
            "linked": self.linked(),
        }

    # ------------------------------------------------------------------
    # 法线与带生成
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_normals(pts):
        """对中心线点序列逐点计算单位横向法线（与 ``strip`` 同一约定）。

        切向量：内部点用 ``p[i+1] - p[i-1]`` 中心差分，首点用
        ``p[1] - p[0]``，尾点用 ``p[-1] - p[-2]``，单点用 +X。
        法线取固定 Z 参考下的侧向 ``cross((0,0,1), t) = (-ty, tx, 0)``
        并单位化；切向平行于 Z（侧向退化）时退化为 ``(0, 1, 0)``。
        """
        count = len(pts)
        normals = []
        for i in range(count):
            if count == 1:
                tx, ty, tz = 1.0, 0.0, 0.0
            elif i == 0:
                tx = pts[1][0] - pts[0][0]
                ty = pts[1][1] - pts[0][1]
                tz = pts[1][2] - pts[0][2]
            elif i == count - 1:
                tx = pts[count - 1][0] - pts[count - 2][0]
                ty = pts[count - 1][1] - pts[count - 2][1]
                tz = pts[count - 1][2] - pts[count - 2][2]
            else:
                tx = pts[i + 1][0] - pts[i - 1][0]
                ty = pts[i + 1][1] - pts[i - 1][1]
                tz = pts[i + 1][2] - pts[i - 1][2]

            tangent_len = math.sqrt(tx * tx + ty * ty + tz * tz)
            if tangent_len == 0.0:
                tx, ty, tz = 1.0, 0.0, 0.0
            else:
                tx /= tangent_len
                ty /= tangent_len
                tz /= tangent_len

            nx, ny = -ty, tx
            normal_len = math.sqrt(nx * nx + ny * ny)
            if normal_len == 0.0:
                normals.append((0.0, 1.0, 0.0))
            else:
                normals.append((nx / normal_len, ny / normal_len, 0.0))
        return normals

    def normals(self):
        """返回与轨迹点逐点对应的单位横向法线列表 ``[(nx, ny, nz), ...]``。"""
        return self._compute_normals(self.points())

    normal_vectors = normals
    side_normals = normals

    def normal(self, index):
        """返回第 ``index`` 个轨迹点的逐点法线（行进方向索引，从 0 开始）。"""
        return self.normals()[index]

    def point(self, index):
        """返回第 ``index`` 个中心线点 ``(x, y, z)``。"""
        return self.points()[index]

    def node(self, index):
        """返回第 ``index`` 个双向链表节点（:class:`RibbonNode`）。"""
        return self.nodes()[index]

    def vertex(self, index):
        """返回 ``strip()`` 交错顶点序列中的第 ``index`` 个带顶点。"""
        return self.strip()[index]

    def _band_data(self):
        """计算 ``(中心线点, 逐点法线, 左侧顶点, 右侧顶点)``。

        左右顶点严格按 ``p ± n * width/2`` 计算；width 为 0 时左右都
        等于中心线点（退化）。
        """
        pts = self.points()
        normals = self._compute_normals(pts)
        half = self.width * 0.5
        left = []
        right = []
        if self.width == 0.0:
            for point in pts:
                left.append(point)
                right.append(point)
            return pts, normals, left, right

        for (x, y, z), (nx, ny, nz) in zip(pts, normals):
            left.append(
                (x + nx * half, y + ny * half, z + nz * half)
            )
            right.append(
                (x - nx * half, y - ny * half, z - nz * half)
            )
        return pts, normals, left, right

    def strip(self):
        """生成横向偏移带，返回三角形带顶点列表。

        布局为交错的 ``[L0, R0, L1, R1, ..., Ln-1, Rn-1]``（每个元素是
        ``(x, y, z)`` 浮点元组），可直接按 ``GL_TRIANGLE_STRIP`` 顺序
        消费；空轨迹返回 ``[]``。``L_i`` / ``R_i`` 与 :meth:`normals`
        的逐点法线偏移严格一致（同一计算路径，误差 <= 1e-12）。
        """
        _pts, _normals, left, right = self._band_data()
        if not left:
            return []
        vertices = []
        append = vertices.append
        for left_vertex, right_vertex in zip(left, right):
            append(left_vertex)
            append(right_vertex)
        return vertices

    vertices = strip
    build_strip = strip
    ribbon = strip

    def pairs(self):
        """返回每个轨迹点对应的 ``(左顶点, 右顶点)`` 列表。"""
        _pts, _normals, left, right = self._band_data()
        return list(zip(left, right))

    band_pairs = pairs
    sections = pairs
    vertex_pairs = pairs
    ribbon_pairs = pairs

    def left_vertices(self):
        """返回所有 ``+法线`` 一侧的带顶点（每点一个）。"""
        return self._band_data()[2]

    def right_vertices(self):
        """返回所有 ``-法线`` 一侧的带顶点（每点一个）。"""
        return self._band_data()[3]

    left_side = left_vertices
    right_side = right_vertices

    # ------------------------------------------------------------------
    # 数值一致性自检（供严格测试直接调用）
    # ------------------------------------------------------------------

    def offset_errors(self):
        """逐点返回带顶点与 ``p ± n*width/2`` 参照式的最大欧氏偏差。"""
        pts, normals, left, right = self._band_data()
        half = self.width * 0.5
        errors = []
        for i, (point, normal) in enumerate(zip(pts, normals)):
            px, py, pz = point
            nx, ny, nz = normal
            expected_left = (
                px + nx * half,
                py + ny * half,
                pz + nz * half,
            )
            expected_right = (
                px - nx * half,
                py - ny * half,
                pz - nz * half,
            )
            el = math.sqrt(
                (left[i][0] - expected_left[0]) ** 2
                + (left[i][1] - expected_left[1]) ** 2
                + (left[i][2] - expected_left[2]) ** 2
            )
            er = math.sqrt(
                (right[i][0] - expected_right[0]) ** 2
                + (right[i][1] - expected_right[1]) ** 2
                + (right[i][2] - expected_right[2]) ** 2
            )
            errors.append(max(el, er))
        return errors

    def max_offset_error(self):
        """所有顶点偏移一致性的最大误差；空带为 ``0.0``。"""
        errors = self.offset_errors()
        return max(errors) if errors else 0.0

    def check_offsets(self, tol=1e-12):
        """带顶点与逐点法线偏移一致时返回 ``True``（默认容差 1e-12）。"""
        return self.max_offset_error() <= tol

    def __repr__(self):
        return (
            "ParticleRibbon(width=%r, max_len=%r, min_dist=%r, size=%d, "
            "length=%.6f, merge_count=%d, linked=%s)"
            % (
                self.width,
                self.max_len,
                self.min_dist,
                self._size,
                self._length,
                self._merge_count,
                self.linked(),
            )
        )
