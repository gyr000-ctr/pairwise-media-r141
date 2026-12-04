import math

import pytest

import subuv

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return subuv.SubUv(4, 4, 'loop')

CASES = [
    ("frame", lambda: isinstance(_s().frame(0.0, 10.0), int)),
    ("rect", lambda: len(_s().rect(0)) == 4),
    ("pingpong", lambda: isinstance(subuv.SubUv(4, 4, 'pingpong').frame(1.0, 10.0), int)),
    ("once", lambda: isinstance(subuv.SubUv(4, 4, 'once').frame(99.0, 10.0), int)),
    ("blend", lambda: isinstance(_s().blend(0.5, 10.0), list)),
    ("bad_mode", lambda: _raises(lambda: subuv.SubUv(4, 4, 'bogus'))),
    ("bad_cols", lambda: _raises(lambda: subuv.SubUv(0, 4, 'loop'))),
    ("bad_frame", lambda: _raises(lambda: _s().rect(99))),
    ("type", lambda: isinstance(_s().frame(0.0, 10.0), int)),
    ("det", lambda: _s().rect(1) == _s().rect(1)),
    ("nan", lambda: _raises(lambda: _s().frame(float('nan'), 10.0))),
    ("no_mut", lambda: _s().rect(0) is not None),
    ("rt_type", lambda: isinstance(_s().rect(0), tuple)),
    ("bl_type", lambda: isinstance(_s().blend(0.5, 10.0), list)),
    ("float", lambda: isinstance(_s().rect(0)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
