"""emitterpool 核心 API —— 分桶发射器池（仅标准库）。

设计要点
--------
1. 按粒子类型（ptype）分桶，每个桶拥有独立的槽位数组与空闲栈（LIFO list），
   发射 / 回收均为 O(1)。
2. 对外句柄是单个 ``int``，按混合基数编码三元组 ``(桶, 槽位, 世代)``::

       h = (bucket * cap + slot) * GEN_BASE + generation      # GEN_BASE = 2**64

   因此句柄可无损解码回三元组；世代计数器永不溢出。
3. 跨桶迁移只搬动两个桶的数组下标（出源桶、入目标桶空闲栈顶），O(1)；
   目标槽位沿用自身单调递增的世代，返回的新句柄立即生效，旧句柄随即失效，
   且不会出现世代 ABA（旧句柄永远不会被"复活"）。
4. 单个回收是幂等清理操作：存活返回 True，已死亡/从未使用返回 False，
   不抛错；批量回收严格校验——批内重复、批前已死亡的句柄都会报错，
   且整批原子提交（报错时不回收任何元素）。
5. 池满返回 -1，绝不抛错；非法桶号与非法世代使用可区分的异常类型。
6. 快照深拷贝全部桶状态，恢复后所有存活句柄依旧有效。
"""

from copy import deepcopy

# 世代基数：句柄中低 64 位存放世代。Python int 无宽度限制，世代永不溢出。
GEN_BASE = 1 << 64


class EmitterPoolError(ValueError):
    """发射器池所有错误的基类（同时是 ValueError 子类）。"""


class BucketError(EmitterPoolError):
    """非法桶号 / 非法粒子类型。"""


class HandleError(EmitterPoolError):
    """非法句柄（编码损坏、槽位越界）。"""


class GenerationError(EmitterPoolError):
    """非法世代（句柄属于已被回收并重新发射的旧世代，或槽位已死亡）。"""


class PoolFullError(EmitterPoolError):
    """池满（正常路径下 spawn/migrate 返回 -1，不抛出此异常；保留以备显式调用）。"""


class PoolSnapshot:
    """``EmitterPool.snapshot`` 返回的不透明快照，仅可用于恢复。"""

    __slots__ = ("_data",)

    def __init__(self, data):
        self._data = data

    def __repr__(self):
        cap, buckets, *_ = self._data
        return f"PoolSnapshot(cap={cap}, buckets={buckets})"


class EmitterPool:
    """分桶发射器池。

    Parameters
    ----------
    cap:
        每个桶的槽位容量（正整数）；总容量为 ``cap * buckets``。
    buckets:
        桶数量，即粒子类型数（正整数，默认 1）。
    """

    def __init__(self, cap, buckets=1):
        if not isinstance(cap, int) or isinstance(cap, bool) or cap <= 0:
            raise ValueError("cap 必须为正整数")
        if not isinstance(buckets, int) or isinstance(buckets, bool) or buckets <= 0:
            raise ValueError("buckets 必须为正整数")
        self._cap = cap
        self._nb = buckets
        # 每个桶一组并行数组，槽位下标对齐；空闲槽位用 LIFO 栈管理（pop/append O(1)）
        self._gens = [[0] * cap for _ in range(buckets)]
        self._alive = [[False] * cap for _ in range(buckets)]
        self._points = [[None] * cap for _ in range(buckets)]
        self._free = [list(range(cap)) for _ in range(buckets)]
        # 槽位进入空闲态那一刻的世代：空闲槽位上的句柄世代与之相等才是合法幂等回收
        self._free_gen = [[0] * cap for _ in range(buckets)]

    # ------------------------------------------------------------------ #
    # 句柄编码 / 解码（桶, 槽位, 世代）
    # ------------------------------------------------------------------ #
    def encode(self, bucket, slot, generation):
        """把 ``(桶, 槽位, 世代)`` 三元组编码为整数句柄。"""
        self._check_bucket(bucket)
        if not isinstance(slot, int) or isinstance(slot, bool) or not (0 <= slot < self._cap):
            raise HandleError(f"非法槽位: {slot!r}")
        if (
            not isinstance(generation, int)
            or isinstance(generation, bool)
            or generation < 0
            or generation >= GEN_BASE
        ):
            raise GenerationError(f"非法世代: {generation!r}")
        return (bucket * self._cap + slot) * GEN_BASE + generation

    def decode(self, h):
        """把整数句柄解码为 ``(桶, 槽位, 世代)`` 三元组（不校验存活状态）。"""
        if not isinstance(h, int) or isinstance(h, bool) or h < 0:
            raise HandleError(f"非法句柄: {h!r}")
        q, g = divmod(h, GEN_BASE)
        b, s = divmod(q, self._cap)
        if b >= self._nb:
            # 句柄编码出来的桶越界属于句柄损坏；显式传入的桶号才是 BucketError
            raise HandleError(f"句柄桶号越界: {b}")
        return b, s, g

    # ------------------------------------------------------------------ #
    # 发射 / 回收
    # ------------------------------------------------------------------ #
    def spawn(self, point, ptype=0):
        """在 ``ptype`` 桶发射一个粒子，返回整数句柄；该桶池满时返回 -1。"""
        self._check_bucket(ptype)
        point = _check_point(point)
        free = self._free[ptype]
        if not free:
            return -1
        slot = free.pop()
        self._alive[ptype][slot] = True
        self._points[ptype][slot] = point
        gen = self._gens[ptype][slot]
        return self.encode(ptype, slot, gen)

    def recycle(self, h):
        """回收单个句柄（幂等）。

        - 存活且世代匹配 → 回收并返回 ``True``；
        - 槽位当前空闲且句柄世代与槽位世代一致（从未使用 / 本世代已回收）
          → 幂等空操作，返回 ``False``；
        - 句柄结构合法但世代与槽位当前世代不符（陈旧句柄 / 伪造句柄）
          → 抛出 :class:`GenerationError`；
        - 句柄本身非法（非整数、编码越界）→ 抛出
          :class:`HandleError`。

        因此同一有效句柄的重复回收不会抛错；需要批量严格语义（重复即报错）
        时使用 :meth:`recycle_batch`。
        """
        b, s, g = self._resolve(h)
        if self._alive[b][s]:
            if self._gens[b][s] != g:
                raise GenerationError(f"句柄世代不匹配: {h}")
            self._release(b, s)
            return True
        # 槽位空闲：世代等于"进入空闲态时的世代"才是同一死亡句柄的幂等回收，
        # 否则是更旧的陈旧句柄或凭空伪造的句柄
        if g != self._free_gen[b][s]:
            raise GenerationError(f"句柄已失效（世代不匹配）: {h}")
        return False

    def recycle_batch(self, handles):
        """批量回收（原子、幂等）。

        - 批内出现重复句柄 → :class:`EmitterPoolError`，整批不执行；
        - 任一句柄在批前已死亡 / 世代过期 → 对应异常，整批不执行；
        - 全部有效时一次性回收，返回回收数量。
        """
        hs = list(handles)
        if len(set(hs)) != len(hs):
            raise EmitterPoolError("批量回收存在重复句柄")
        resolved = [self._resolve(h) for h in hs]  # 任一非法即抛错，且尚未改动状态
        # 批量严格语义：每个句柄都必须当前存活且世代匹配（死亡/陈旧一律报错）
        for b, s, g in resolved:
            if not self._alive[b][s] or self._gens[b][s] != g:
                raise GenerationError("批量回收中存在已失效或世代不匹配的句柄")
        for b, s, _g in resolved:
            self._release(b, s)
        return len(hs)

    # 语义别名
    def recycle_many(self, handles):
        """``recycle_batch`` 的别名。"""
        return self.recycle_batch(handles)

    # ------------------------------------------------------------------ #
    # 跨桶迁移（O(1)，迁移后返回有效新句柄）
    # ------------------------------------------------------------------ #
    def migrate(self, h, ptype):
        """把句柄对应粒子迁移到 ``ptype`` 桶。

        O(1)：仅从源桶栈顶摘下槽位、从目标桶空闲栈顶取槽位。目标槽位沿用
        自身单调递增的世代并编码进新句柄，因此迁移后新句柄立即有效、
        旧句柄立即失效，且任何历史旧句柄都不会因世代碰撞被"复活"（无 ABA）。
        目标桶满时返回 -1（源粒子保持不动）。
        """
        self._check_bucket(ptype)
        b, s, g = self._resolve(h)
        if not self._alive[b][s] or self._gens[b][s] != g:
            raise GenerationError(f"句柄已失效，无法迁移: {h}")
        if b == ptype:
            return h  # 同桶迁移：句柄本身仍有效
        free = self._free[ptype]
        if not free:
            return -1
        point = self._points[b][s]
        # 1) 从源桶摘下，源槽位世代 +1（旧句柄作废）
        self._release(b, s)
        # 2) 落入目标桶空闲槽位；目标槽位沿用自身世代，杜绝 ABA
        ns = free.pop()
        self._alive[ptype][ns] = True
        self._points[ptype][ns] = point
        return self.encode(ptype, ns, self._gens[ptype][ns])

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def alive(self):
        """返回全部存活粒子的坐标列表，按 ``(桶, 槽位)`` 确定顺序排列。"""
        out = []
        for b in range(self._nb):
            pts = self._points[b]
            alive = self._alive[b]
            for s in range(self._cap):
                if alive[s]:
                    out.append(pts[s])
        return out

    def alive_handles(self):
        """返回全部存活句柄，顺序与 :meth:`alive` 一致。"""
        out = []
        for b in range(self._nb):
            gens = self._gens[b]
            alive = self._alive[b]
            for s in range(self._cap):
                if alive[s]:
                    out.append(self.encode(b, s, gens[s]))
        return out

    def iter_alive(self):
        """迭代 ``(句柄, 坐标, 粒子类型)``。"""
        for b in range(self._nb):
            gens = self._gens[b]
            pts = self._points[b]
            alive = self._alive[b]
            for s in range(self._cap):
                if alive[s]:
                    yield self.encode(b, s, gens[s]), pts[s], b

    def is_alive(self, h):
        """句柄当前是否有效（存活且世代匹配）；非法句柄返回 ``False``。"""
        try:
            b, s, g = self._resolve(h)
        except EmitterPoolError:
            return False
        return self._alive[b][s] and self._gens[b][s] == g

    def generation(self, h):
        """返回句柄编码中的世代值。"""
        _b, _s, g = self._resolve(h)
        return g

    def point(self, h):
        """返回句柄对应粒子的坐标；失效句柄抛出 :class:`GenerationError`。"""
        b, s, g = self._resolve(h)
        if self._gens[b][s] != g or not self._alive[b][s]:
            raise GenerationError(f"句柄已失效: {h}")
        return self._points[b][s]

    def ptype(self, h):
        """返回句柄对应粒子所在桶（粒子类型）。"""
        b, s, g = self._resolve(h)
        if self._gens[b][s] != g or not self._alive[b][s]:
            raise GenerationError(f"句柄已失效: {h}")
        return b

    def free_count(self, ptype=None):
        """空闲槽位数。``ptype=None`` 时返回全池总和，否则返回指定桶的值。"""
        if ptype is None:
            return sum(len(f) for f in self._free)
        self._check_bucket(ptype)
        return len(self._free[ptype])

    def used_count(self, ptype=None):
        """已占用槽位数。``ptype=None`` 时返回全池总和。"""
        if ptype is None:
            return self._cap * self._nb - self.free_count()
        self._check_bucket(ptype)
        return self._cap - len(self._free[ptype])

    def capacity(self):
        """全池总槽位数。"""
        return self._cap * self._nb

    def bucket_count(self):
        """桶数量（粒子类型数）。"""
        return self._nb

    def __len__(self):
        return self.used_count()

    # ------------------------------------------------------------------ #
    # 快照 / 恢复
    # ------------------------------------------------------------------ #
    def snapshot(self):
        """对全池状态做深拷贝快照。"""
        return PoolSnapshot((
            self._cap,
            self._nb,
            deepcopy(self._gens),
            deepcopy(self._alive),
            deepcopy(self._points),
            deepcopy([list(f) for f in self._free]),
            deepcopy(self._free_gen),
        ))

    def restore(self, snap):
        """从快照恢复；恢复后所有存活句柄全部保持有效。

        快照结构与本池（容量、桶数）不匹配时抛出 :class:`ValueError`。
        """
        if not isinstance(snap, PoolSnapshot):
            raise ValueError("restore 参数必须是 PoolSnapshot")
        cap, nb, gens, alive, points, free, free_gen = snap._data
        if cap != self._cap or nb != self._nb:
            raise ValueError("快照与当前池的容量/桶数不匹配，无法恢复")
        self._gens = deepcopy(gens)
        self._alive = deepcopy(alive)
        self._points = deepcopy(points)
        self._free = deepcopy(free)
        self._free_gen = deepcopy(free_gen)
        return True

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    def _release(self, b, s):
        """回收一个已确认存活的槽位：记录被回收句柄的世代，世代 +1，归还空闲栈。"""
        self._alive[b][s] = False
        self._points[b][s] = None
        self._free_gen[b][s] = self._gens[b][s]  # 被回收句柄的世代（+1 之前）
        self._gens[b][s] += 1
        self._free[b].append(s)

    def _resolve(self, h):
        """解码句柄并做结构校验，返回 ``(桶, 槽位, 世代)``。"""
        if not isinstance(h, int) or isinstance(h, bool) or h < 0:
            raise HandleError(f"非法句柄: {h!r}")
        q, g = divmod(h, GEN_BASE)
        b, s = divmod(q, self._cap)
        if b >= self._nb:
            raise HandleError(f"句柄桶号越界: {b}")
        if g >= GEN_BASE:
            raise GenerationError(f"非法世代: {g}")
        return b, s, g

    def _check_bucket(self, b):
        if not isinstance(b, int) or isinstance(b, bool) or not (0 <= b < self._nb):
            raise BucketError(f"非法桶号: {b!r}")


def _check_point(p):
    """校验二维坐标，返回规范化后的 ``(float, float)`` 元组。"""
    if not isinstance(p, (tuple, list)) or len(p) != 2:
        raise ValueError("粒子坐标必须是长度为 2 的 (x, y) 元组")
    x, y = p
    if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) \
            or not isinstance(y, (int, float)):
        raise ValueError("粒子坐标分量必须是数值")
    xf, yf = float(x), float(y)
    if xf != xf or yf != yf or xf in (float("inf"), float("-inf")) \
            or yf in (float("inf"), float("-inf")):
        raise ValueError("粒子坐标不能为 NaN 或无穷大")
    return (xf, yf)
