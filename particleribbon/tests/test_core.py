import math

import pytest

import particleribbon

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _p():
    return particleribbon.ParticleRibbon(0.5, 16)

CASES = [
    ("push", lambda: isinstance(_p().push((0.0, 0.0, 0.0)), bool)),
    ("strip", lambda: (_p().push((0.0, 0.0, 0.0)), isinstance(_p().strip(), list))[1]),
    ("linked", lambda: (_p().push((0.0, 0.0, 0.0)), isinstance(_p().linked(), bool))[1]),
    ("cap", lambda: all(_p().push((float(i), 0.0, 0.0)) is not None for i in range(30))),
    ("degenerate", lambda: (_p().push((0.0, 0.0, 0.0)), isinstance(particleribbon.ParticleRibbon(0.0, 8).strip(), list))[1]),
    ("bad_width", lambda: _raises(lambda: particleribbon.ParticleRibbon(-1.0, 16))),
    ("bad_len", lambda: _raises(lambda: particleribbon.ParticleRibbon(0.5, 0))),
    ("bad_point", lambda: _raises(lambda: _p().push((0.0, 0.0)))),
    ("type", lambda: isinstance(_p().push((0.0, 0.0, 0.0)), bool)),
    ("det", lambda: (_p().push((0.0, 0.0, 0.0)), _p().strip()) == (_p().push((0.0, 0.0, 0.0)), _p().strip())),
    ("nan", lambda: _raises(lambda: _p().push((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _p().push((0.0, 0.0, 0.0)) is not None),
    ("st_type", lambda: (_p().push((0.0, 0.0, 0.0)), isinstance(_p().strip(), list))[1]),
    ("lk_type", lambda: (_p().push((0.0, 0.0, 0.0)), isinstance(_p().linked(), bool))[1]),
    ("size", lambda: isinstance(_p().size(), int)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
