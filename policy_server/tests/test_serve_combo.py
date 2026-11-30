import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]
OPEN, CLOSED = 0.0387, 0.01


@pytest.fixture(scope="module")
def combo():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import serve_combo

    return serve_combo


def state(height=0.25, grip=OPEN):
    out = np.zeros(8)
    out[2] = height
    out[6:] = [grip, -grip]
    return out


def test_grammar_keeps_the_old_options(combo):
    spec = combo.parse("s.neg.L11.gate.hyb150")
    assert (spec.base, spec.layer, spec.gate, spec.hybrid, spec.table, spec.negative) == ("neg", 11, "gate", 1.5, "const", "target")
    assert combo.parse("s.gen.L8.k1").filt == "k1"
    assert combo.parse("s.self.L11").gate is None


def test_grammar_reads_the_new_options(combo):
    spec = combo.parse("s.gen.L11.rel15.hybpp100.vplain")
    assert (spec.gate, spec.arg, spec.hybrid, spec.table, spec.negative) == ("rel", 15, 1.0, "pp", "vplain")
    assert combo.parse("s.neg.L11.first6").arg == 6
    assert combo.parse("s.neg.L11.open.hybint300.vanti").table == "int"
    for bad in ("s.neg.L11.vplain", "s.neg.L11.hybxx150", "s.neg.L11.rel", "s.foo.L11.gate", "s.neg.L18.open"):
        with pytest.raises(ValueError):
            combo.parse(bad)


def test_constant_table_equals_plain_guidance(combo):
    coef = combo.strengths("const", 1.5)
    assert coef.shape == (10, 2)
    assert np.allclose(coef[:, 0], 1.5) and np.allclose(coef.sum(1), 1.0)


def test_bell_table_is_the_cfgpp_schedule(combo):
    coef = combo.strengths("pp", 1.0)
    assert np.allclose(coef[:, 0], [1.0, 1.8, 2.4, 2.8, 3.0, 3.0, 2.8, 2.4, 1.8, 1.0], atol=1e-5)
    assert np.allclose(combo.strengths("pp", 0.5)[:, 0], 0.5 * coef[:, 0], atol=1e-5)


def test_interval_table_leaves_the_ends_unguided(combo):
    w = combo.strengths("int", 3.0)[:, 0]
    assert w[0] == 1.0 and w[-1] == 1.0 and np.allclose(w[1:-1], 3.0)
    with pytest.raises(ValueError):
        combo.strengths("ramp", 2.0)


def test_latch_gate_stays_off_after_a_close(combo):
    spec, memo = combo.parse("s.neg.L11.gate"), {}
    assert combo.steering_on(spec, memo, state())
    assert not combo.steering_on(spec, memo, state(grip=CLOSED))
    assert not combo.steering_on(spec, memo, state())


def test_open_gate_comes_back(combo):
    spec, memo = combo.parse("s.neg.L11.open"), {}
    assert not combo.steering_on(spec, memo, state(grip=CLOSED))
    assert combo.steering_on(spec, memo, state())


def test_release_by_height_latches(combo):
    spec, memo = combo.parse("s.neg.L11.rel15"), {}
    assert combo.steering_on(spec, memo, state(height=0.20))
    assert not combo.steering_on(spec, memo, state(height=0.14))
    assert not combo.steering_on(spec, memo, state(height=0.25))
    assert not combo.steering_on(spec, {}, state(height=0.25, grip=CLOSED))


def test_release_by_calls(combo):
    spec, memo = combo.parse("s.neg.L11.first3"), {}
    seen = [combo.steering_on(spec, memo, state()) for _ in range(5)]
    assert seen == [True, True, True, False, False]


def test_no_gate_is_always_on(combo):
    assert combo.steering_on(combo.parse("s.neg.L11"), {}, state(grip=CLOSED))
