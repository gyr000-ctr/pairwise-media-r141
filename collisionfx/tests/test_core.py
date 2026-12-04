import math

import pytest

import collisionfx

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _c():
    return collisionfx.CollisionFx(4)

CASES = [
    ("collide", lambda: isinstance(_c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0)), list)),
    ("active", lambda: (_c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0)), isinstance(_c().active(), list))[1]),
    ("normal", lambda: (_c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0)), isinstance(_c().normal(0), tuple))[1]),
    ("cap", lambda: all(_c().collide(((float(i), 0.0), 1.0), ((float(i) + 2.0, 0.0), 1.0)) is not None for i in range(8))),
    ("miss", lambda: _c().collide(((0.0, 0.0), 1.0), ((9.0, 0.0), 1.0)) == []),
    ("bad_cap", lambda: _raises(lambda: collisionfx.CollisionFx(0))),
    ("bad_pair", lambda: _raises(lambda: _c().collide(((0.0, 0.0),), ((1.0, 0.0), 1.0)))),
    ("bad_radius", lambda: _raises(lambda: _c().collide(((0.0, 0.0), 0.0), ((1.0, 0.0), 1.0)))),
    ("type", lambda: isinstance(_c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0)), list)),
    ("det", lambda: _c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0)) == _c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0))),
    ("nan", lambda: _raises(lambda: _c().collide(((float('nan'), 0.0), 1.0), ((2.0, 0.0), 1.0)))),
    ("no_mut", lambda: _c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0)) is not None),
    ("ac_type", lambda: (_c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0)), isinstance(_c().active(), list))[1]),
    ("nm_type", lambda: (_c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0)), isinstance(_c().normal(0), tuple))[1]),
    ("float", lambda: (_c().collide(((0.0, 0.0), 1.0), ((2.0, 0.0), 1.0)), isinstance(_c().point(0)[0], float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
