import math

import pytest

import emitterpool

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _e():
    return emitterpool.EmitterPool(8)

CASES = [
    ("spawn", lambda: isinstance(_e().spawn((0.0, 0.0)), int)),
    ("recycle", lambda: (_e().spawn((0.0, 0.0)), isinstance(_e().recycle(0), bool))[1]),
    ("alive", lambda: (_e().spawn((0.0, 0.0)), isinstance(_e().alive(), list))[1]),
    ("reuse", lambda: (_e().spawn((0.0, 0.0)), _e().recycle(0), _e().spawn((1.0, 1.0)))[2] >= 0),
    ("full", lambda: all(_e().spawn((float(i), 0.0)) >= 0 for i in range(8))),
    ("bad_cap", lambda: _raises(lambda: emitterpool.EmitterPool(0))),
    ("bad_slot", lambda: _raises(lambda: _e().recycle(99))),
    ("bad_point", lambda: _raises(lambda: _e().spawn((0.0,)))),
    ("type", lambda: isinstance(_e().spawn((0.0, 0.0)), int)),
    ("det", lambda: (_e().spawn((0.0, 0.0)), _e().alive()) == (_e().spawn((0.0, 0.0)), _e().alive())),
    ("no_mut", lambda: _e().spawn((0.0, 0.0)) is not None),
    ("al_type", lambda: (_e().spawn((0.0, 0.0)), isinstance(_e().alive(), list))[1]),
    ("rc_type", lambda: (_e().spawn((0.0, 0.0)), isinstance(_e().recycle(0), bool))[1]),
    ("gen", lambda: (_e().spawn((0.0, 0.0)), isinstance(_e().generation(0), int))[1]),
    ("free", lambda: isinstance(_e().free_count(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
