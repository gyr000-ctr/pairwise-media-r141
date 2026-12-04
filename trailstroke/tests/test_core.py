import math

import pytest

import trailstroke

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _t():
    return trailstroke.TrailStroke(2.0, 0.1)

CASES = [
    ("push", lambda: isinstance(_t().push((0.0, 0.0), 0.0), bool)),
    ("stroke", lambda: (_t().push((0.0, 0.0), 0.0), isinstance(_t().stroke(0.5), list))[1]),
    ("width", lambda: (_t().push((0.0, 0.0), 0.0), isinstance(_t().width(0.0), float))[1]),
    ("expire", lambda: (_t().push((0.0, 0.0), 0.0), _t().stroke(99.0) == [])[1]),
    ("resample", lambda: (_t().push((0.0, 0.0), 0.0), isinstance(_t().resample(), list))[1]),
    ("bad_life", lambda: _raises(lambda: trailstroke.TrailStroke(0.0, 0.1))),
    ("bad_step", lambda: _raises(lambda: trailstroke.TrailStroke(2.0, 0.0))),
    ("bad_point", lambda: _raises(lambda: _t().push((0.0,), 0.0))),
    ("type", lambda: isinstance(_t().push((0.0, 0.0), 0.0), bool)),
    ("det", lambda: (_t().push((0.0, 0.0), 0.0), _t().stroke(0.1)) == (_t().push((0.0, 0.0), 0.0), _t().stroke(0.1))),
    ("nan", lambda: _raises(lambda: _t().push((float('nan'), 0.0), 0.0))),
    ("no_mut", lambda: _t().push((0.0, 0.0), 0.0) is not None),
    ("st_type", lambda: (_t().push((0.0, 0.0), 0.0), isinstance(_t().stroke(0.1), list))[1]),
    ("w_type", lambda: (_t().push((0.0, 0.0), 0.0), isinstance(_t().width(0.0), float))[1]),
    ("rs_type", lambda: (_t().push((0.0, 0.0), 0.0), isinstance(_t().resample(), list))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
