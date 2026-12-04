"""emitterpool 完整验收测试：分桶、句柄、迁移、幂等回收、池满、快照、性能、错误区分。"""

import math
import time

import pytest

import emitterpool
from emitterpool import (
    BucketError,
    EmitterPool,
    EmitterPoolError,
    GenerationError,
    HandleError,
)

GEN_BASE = 1 << 64


# --------------------------------------------------------------------- #
# 句柄编码 / 世代
# --------------------------------------------------------------------- #
def test_spawn_returns_int_handle_and_decodes():
    pool = EmitterPool(8, buckets=3)
    h = pool.spawn((1.0, 2.0), ptype=2)
    assert isinstance(h, int)
    b, s, g = pool.decode(h)
    assert b == 2
    assert 0 <= s < 8
    assert g == 0
    assert pool.encode(b, s, g) == h


def test_encode_decode_roundtrip_all_buckets():
    pool = EmitterPool(16, buckets=4)
    for b in range(4):
        for s in (0, 1, 7, 15):
            for g in (0, 1, 42, 2 ** 40, 2 ** 64 - 1):
                assert pool.decode(pool.encode(b, s, g)) == (b, s, g)


def test_generation_bumps_after_recycle_and_reuse():
    pool = EmitterPool(4)
    h0 = pool.spawn((0.0, 0.0))
    assert pool.generation(h0) == 0
    assert pool.recycle(h0) is True
    h1 = pool.spawn((1.0, 1.0))
    # LIFO 复用同一槽位，世代 +1，旧句柄失效
    assert pool.decode(h1)[:2] == pool.decode(h0)[:2]
    assert pool.generation(h1) == 1
    assert pool.is_alive(h1)
    assert not pool.is_alive(h0)


def test_single_recycle_is_idempotent_no_raise():
    # 场景一：同一有效句柄的重复回收是幂等空操作
    pool = EmitterPool(4)
    h = pool.spawn((0.0, 0.0))
    assert pool.recycle(h) is True
    assert pool.recycle(h) is False
    assert pool.recycle(h) is False
    # 从未使用过、世代匹配的合法句柄同样返回 False 而非抛错
    assert pool.recycle(pool.encode(0, 3, 0)) is False

    # 场景二：槽位被重新发射后，旧世代句柄变成陈旧句柄，回收报 GenerationError
    h2 = pool.spawn((1.0, 1.0))
    with pytest.raises(GenerationError):
        pool.recycle(h)
    assert pool.is_alive(h2)

    # 结构损坏的句柄报 HandleError，与世代错误可区分
    with pytest.raises(HandleError):
        pool.recycle(-1)


# --------------------------------------------------------------------- #
# 分桶存活集合与暴力扫描一致（≤1e-12）
# --------------------------------------------------------------------- #
def test_alive_matches_brute_force_scan():
    """独立暴力参考：自行维护存活表与世代表，不依赖池的存活判定。"""
    cap, nb = 32, 4
    pool = EmitterPool(cap, buckets=nb)
    rng_state = 12345

    def rng():
        nonlocal rng_state
        rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
        return rng_state

    # 参考侧独立状态
    live_ids = set()          # 当前存活的唯一 id
    rec_point = {}            # id -> point
    rec_handle = {}           # id -> 发射时返回的句柄
    ref_gen = [[0] * cap for _ in range(nb)]  # 参考侧独立世代表
    next_id = 0

    for _ in range(600):
        op = rng() % 3
        if op != 2 or not live_ids:
            ptype = rng() % nb
            h = pool.spawn((rng() / 1e6, rng() / 1e6), ptype)
            if h == -1:
                continue
            b, s, g = pool.decode(h)
            # 参考侧独立预言世代
            assert g == ref_gen[b][s]
            uid = next_id
            next_id += 1
            live_ids.add(uid)
            rec_point[uid] = pool.point(h)
            rec_handle[uid] = h
        else:
            uid = rng() % next_id
            if uid not in live_ids:
                continue
            h = rec_handle[uid]
            b, s, _g = pool.decode(h)
            assert pool.recycle(h) is True
            ref_gen[b][s] += 1          # 参考侧独立推进世代
            live_ids.remove(uid)

    # 暴力扫描参考结果
    brute_points = [rec_point[u] for u in live_ids]
    brute_handles = {rec_handle[u] for u in live_ids}

    actual_points = pool.alive()
    actual_handles = set(pool.alive_handles())

    # 存活句柄集合完全一致
    assert actual_handles == brute_handles
    assert len(actual_points) == len(brute_points) == pool.used_count()

    # 坐标多重集逐一匹配，容差 1e-12
    rest = list(actual_points)
    for p in brute_points:
        for j, q in enumerate(rest):
            if math.isclose(p[0], q[0], abs_tol=1e-12) and math.isclose(
                p[1], q[1], abs_tol=1e-12
            ):
                rest.pop(j)
                break
        else:
            pytest.fail(f"暴力扫描存活点 {p} 在池结果中缺失")
    assert rest == []

    # 所有已死亡 id 的旧句柄在池中一律失效（世代 ABA 防护）
    for uid, h in rec_handle.items():
        assert pool.is_alive(h) == (uid in live_ids)


def test_buckets_are_independent():
    pool = EmitterPool(4, buckets=3)
    hs = [pool.spawn((float(i), 0.0), ptype=i % 3) for i in range(9)]
    assert all(h >= 0 for h in hs)
    for b in range(3):
        assert pool.used_count(b) == 3
        assert pool.free_count(b) == 1
    assert pool.used_count() == 9
    assert pool.free_count() == 3
    assert {pool.ptype(h) for h in hs[:3]} == {0, 1, 2}


# --------------------------------------------------------------------- #
# 池满返回 -1，不抛错
# --------------------------------------------------------------------- #
def test_full_returns_minus_one_not_raise():
    pool = EmitterPool(4, buckets=2)
    for _ in range(4):
        assert pool.spawn((0.0, 0.0), ptype=0) >= 0
    assert pool.spawn((0.0, 0.0), ptype=0) == -1
    # 桶 1 仍有空位，分桶互不影响
    h = pool.spawn((0.0, 0.0), ptype=1)
    assert h >= 0
    # 迁移到满桶返回 -1 且源粒子不动
    assert pool.migrate(h, 0) == -1
    assert pool.is_alive(h)
    assert pool.ptype(h) == 1


def test_bad_capacity_raises():
    with pytest.raises(ValueError):
        EmitterPool(0)
    with pytest.raises(ValueError):
        EmitterPool(-3)
    with pytest.raises(ValueError):
        EmitterPool(8, buckets=0)


# --------------------------------------------------------------------- #
# 非法桶号与非法世代可区分报错
# --------------------------------------------------------------------- #
def test_distinct_bucket_vs_generation_errors():
    pool = EmitterPool(4, buckets=2)
    h = pool.spawn((1.0, 1.0), ptype=0)

    # 非法桶号
    with pytest.raises(BucketError):
        pool.spawn((0.0, 0.0), ptype=5)
    with pytest.raises(BucketError):
        pool.spawn((0.0, 0.0), ptype=-1)
    with pytest.raises(BucketError):
        pool.free_count(99)

    # 句柄中编码的桶号越界：属于损坏句柄，报 HandleError（与桶号参数错误区分）
    bad_bucket_handle = pool.bucket_count() * pool.capacity() * GEN_BASE
    with pytest.raises(HandleError):
        pool.decode(bad_bucket_handle)
    with pytest.raises(HandleError):
        pool.recycle(bad_bucket_handle)

    # 非法世代：旧世代句柄在严格操作（migrate / point / 批量回收）上报错
    pool.recycle(h)
    assert not pool.is_alive(h)
    with pytest.raises(GenerationError):
        pool.migrate(h, 1)
    with pytest.raises(GenerationError):
        pool.point(h)
    with pytest.raises(GenerationError):
        pool.recycle_batch([h])

    # 两类错误彼此可区分，且都是 ValueError 家族
    assert issubclass(BucketError, ValueError)
    assert issubclass(GenerationError, ValueError)
    assert not issubclass(BucketError, GenerationError)
    assert not issubclass(GenerationError, BucketError)


def test_handle_errors_are_separate_type():
    pool = EmitterPool(4)
    with pytest.raises(HandleError):
        pool.recycle(-1)
    with pytest.raises(HandleError):
        pool.recycle("not-an-int")
    assert issubclass(HandleError, EmitterPoolError)


def test_bad_point_raises():
    pool = EmitterPool(4)
    with pytest.raises(ValueError):
        pool.spawn((0.0,))
    with pytest.raises(ValueError):
        pool.spawn((1.0, 2.0, 3.0))
    with pytest.raises(ValueError):
        pool.spawn(("x", 2.0))
    with pytest.raises(ValueError):
        pool.spawn((float("nan"), 0.0))


# --------------------------------------------------------------------- #
# 跨桶迁移：O(1)，迁移后新句柄有效、旧句柄失效、无 ABA
# --------------------------------------------------------------------- #
def test_migrate_o1_and_handle_remains_valid():
    pool = EmitterPool(8, buckets=3)
    h = pool.spawn((3.0, 4.0), ptype=0)

    h2 = pool.migrate(h, ptype=2)

    # 新句柄有效，落在目标桶，坐标延续
    assert isinstance(h2, int)
    assert pool.is_alive(h2)
    b2, _s2, g2 = pool.decode(h2)
    assert b2 == 2
    assert g2 >= 0
    assert pool.point(h2) == (3.0, 4.0)
    assert pool.ptype(h2) == 2

    # 旧句柄失效（源槽位世代已推进）
    assert not pool.is_alive(h)
    with pytest.raises(GenerationError):
        pool.point(h)

    # 源桶槽位已回收可再分配
    assert pool.free_count(0) == 8
    assert pool.used_count(2) == 1


def test_migrate_no_aba_resurrection():
    """目标槽位曾有更高世代时，迁移不得让任何旧句柄复活。"""
    pool = EmitterPool(4, buckets=2)
    # 在桶 1 槽位上制造世代 2
    h1 = pool.spawn((9.0, 9.0), ptype=1)
    b1, s1, g1 = pool.decode(h1)
    pool.recycle(h1)
    h1b = pool.spawn((8.0, 8.0), ptype=1)
    pool.recycle(h1b)
    assert pool.decode(h1b)[:2] == (b1, s1)
    # 该槽位当前世代为 2，且处于空闲
    # 迁移一个桶 0 粒子进桶 1，可能落到该槽位
    h0 = pool.spawn((1.0, 1.0), ptype=0)
    hn = pool.migrate(h0, 1)
    bn, sn, gn = pool.decode(hn)
    if (bn, sn) == (b1, s1):
        assert gn == 2  # 沿用目标槽位世代，而非源槽位世代
    # 两个历史旧句柄都仍然死亡
    assert not pool.is_alive(h1)
    assert not pool.is_alive(h1b)
    assert not pool.is_alive(h0)
    assert pool.is_alive(hn)


def test_migrate_same_bucket_keeps_handle():
    pool = EmitterPool(4, buckets=2)
    h = pool.spawn((1.0, 1.0), ptype=0)
    assert pool.migrate(h, 0) == h
    assert pool.is_alive(h)


def test_migrate_dead_handle_raises():
    pool = EmitterPool(4, buckets=2)
    h = pool.spawn((0.0, 0.0))
    pool.recycle(h)
    with pytest.raises(GenerationError):
        pool.migrate(h, 1)


def test_migrate_is_constant_time_by_design():
    """迁移只做栈/数组下标操作：容量扩大 100 倍，单轮耗时不得线性恶化。"""
    timings = []
    for cap in (100, 10000):
        pool = EmitterPool(cap, buckets=2)
        handles = [pool.spawn((float(i), 0.0), ptype=0) for i in range(cap - 1)]
        start = time.perf_counter()
        for h in handles:
            assert pool.migrate(h, 1) >= 0
        timings.append(time.perf_counter() - start)
        assert pool.used_count(0) == 0
        assert pool.used_count(1) == cap - 1
    assert timings[1] < timings[0] * 10 + 0.2


# --------------------------------------------------------------------- #
# 批量回收：原子、严格幂等（重复回收报错）
# --------------------------------------------------------------------- #
def test_batch_recycle_basic():
    pool = EmitterPool(16, buckets=2)
    hs = [pool.spawn((float(i), 0.0), ptype=i % 2) for i in range(10)]
    assert pool.recycle_batch(hs) == 10
    assert pool.used_count() == 0
    assert all(not pool.is_alive(h) for h in hs)


def test_batch_recycle_duplicate_raises_atomically():
    pool = EmitterPool(16)
    hs = [pool.spawn((float(i), 0.0)) for i in range(5)]
    dup = hs[:3] + [hs[0]]  # 批内重复
    with pytest.raises(EmitterPoolError):
        pool.recycle_batch(dup)
    # 原子性：报错后一个都没回收
    assert pool.used_count() == 5
    assert all(pool.is_alive(h) for h in hs)


def test_batch_recycle_stale_handle_raises_atomically():
    pool = EmitterPool(16)
    hs = [pool.spawn((float(i), 0.0)) for i in range(5)]
    pool.recycle(hs[2])  # 预先死亡（单个回收幂等）
    with pytest.raises(GenerationError):
        pool.recycle_batch(hs)
    # 其余 4 个仍然存活
    assert pool.used_count() == 4
    assert all(pool.is_alive(h) for h in hs if h != hs[2])


def test_batch_recycle_idempotent_second_call_raises():
    pool = EmitterPool(16)
    hs = [pool.spawn((float(i), 0.0)) for i in range(4)]
    pool.recycle_batch(hs)
    with pytest.raises(GenerationError):
        pool.recycle_batch(hs)  # 整批重复回收 → 报错
    assert pool.used_count() == 0


def test_batch_recycle_empty_is_noop():
    pool = EmitterPool(4)
    assert pool.recycle_batch([]) == 0


# --------------------------------------------------------------------- #
# 快照与恢复：恢复后句柄全部有效
# --------------------------------------------------------------------- #
def test_snapshot_restore_keeps_all_handles_valid():
    pool = EmitterPool(32, buckets=3)
    hs = [pool.spawn((float(i), float(-i)), ptype=i % 3) for i in range(20)]
    snap = pool.snapshot()
    before = {h: pool.point(h) for h in hs}

    # 制造大量扰动：回收、再发射、迁移
    for h in hs[::3]:
        pool.recycle(h)
    for _ in range(10):
        pool.spawn((9.0, 9.0), ptype=1)
    pool.migrate(hs[1], 2)

    pool.restore(snap)

    # 恢复后快照时刻的存活句柄全部有效，坐标一致
    for h, pt in before.items():
        assert pool.is_alive(h)
        assert pool.point(h) == pt
    assert set(pool.alive_handles()) == set(hs)
    assert sorted(pool.alive()) == sorted(before.values())


def test_restore_then_operations_behave_normally():
    pool = EmitterPool(8, buckets=2)
    hs = [pool.spawn((float(i), 0.0), ptype=i % 2) for i in range(6)]
    snap = pool.snapshot()
    pool.recycle_batch(hs)
    pool.restore(snap)
    # 恢复后回收再发射，世代继续推进且句柄体系正常
    h = hs[0]
    old_gen = pool.generation(h)
    pool.recycle(h)
    nh = pool.spawn((7.0, 7.0), ptype=pool.decode(h)[0])
    assert pool.is_alive(nh)
    assert not pool.is_alive(h)
    assert pool.generation(nh) == old_gen + 1


def test_snapshot_is_deep_copied():
    pool = EmitterPool(4)
    h = pool.spawn((1.0, 2.0))
    snap = pool.snapshot()
    pool.recycle(h)
    pool.restore(snap)
    assert pool.is_alive(h)  # 快照未被后续修改污染


def test_restore_rejects_incompatible_snapshot():
    a = EmitterPool(8, buckets=2)
    b = EmitterPool(8, buckets=3)
    a.spawn((0.0, 0.0))
    with pytest.raises(ValueError):
        b.restore(a.snapshot())
    with pytest.raises(ValueError):
        a.restore("not a snapshot")


# --------------------------------------------------------------------- #
# 性能：10 万次操作 < 600 ms
# --------------------------------------------------------------------- #
def test_perf_100k_ops_under_600ms():
    pool = EmitterPool(2048, buckets=4)
    rng_state = 987654321

    def rng():
        nonlocal rng_state
        rng_state = (rng_state * 1103515245 + 12345) & 0x7FFFFFFF
        return rng_state

    live = []
    ops = 0
    start = time.perf_counter()
    while ops < 100_000:
        kind = rng() % 4
        if kind < 2:  # 50% 发射
            h = pool.spawn((rng() / 1e9, rng() / 1e9), ptype=rng() % 4)
            if h >= 0:
                live.append(h)
        elif kind == 2 and live:  # 25% 回收
            i = rng() % len(live)
            pool.recycle(live.pop(i))
        elif live:  # 25% 迁移
            i = rng() % len(live)
            nh = pool.migrate(live[i], rng() % 4)
            if nh >= 0:
                live[i] = nh
        ops += 1
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 600.0, f"10 万次操作耗时 {elapsed_ms:.1f} ms，超过 600 ms"
    # 账实相符
    assert pool.used_count() == len(live)
    assert len(pool.alive()) == len(live)


# --------------------------------------------------------------------- #
# 可见 smoke 风格 API 兼容性
# --------------------------------------------------------------------- #
def test_smoke_style_api_contract():
    pool = EmitterPool(8)
    h = pool.spawn((0.0, 0.0))
    assert isinstance(h, int)
    assert isinstance(pool.recycle(0), bool)
    assert isinstance(pool.alive(), list)
    p2 = EmitterPool(8)
    p2.spawn((0.0, 0.0))
    p2.recycle(0)
    assert p2.spawn((1.0, 1.0)) >= 0
    full = EmitterPool(8)
    assert all(full.spawn((float(i), 0.0)) >= 0 for i in range(8))
    assert full.spawn((0.0, 0.0)) == -1
    p3 = EmitterPool(8)
    g = p3.spawn((0.0, 0.0))
    assert isinstance(p3.generation(g), int)
    assert isinstance(p3.free_count(), int)
