import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]


@pytest.fixture(scope="module")
def tier3():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import serve_tier3

    return serve_tier3


def test_tier2_names_still_parse(tier3):
    spec, extra = tier3.parse_steer("s.neg.L11.gate.hyb200")
    assert spec.hybrid == 2.0 and not extra.unsure and extra.table is None
    assert tier3.check("v.negative.cfg.gate").gate
    assert tier3.check("did-gate") is None


def test_steer_extras(tier3):
    spec, extra = tier3.parse_steer("s.neg.L11.gate.unsure")
    assert extra.unsure and spec.gate == "gate"
    _, extra = tier3.parse_steer("s.neg.L11.gate.hyb200.trans")
    assert extra.trans
    _, extra = tier3.parse_steer("s.neg.L11.gate.hyb200.tlast4")
    assert (extra.table, extra.table_arg) == ("last", 4)
    _, extra = tier3.parse_steer("s.neg.L11.gate.hyb200.tramp")
    assert extra.table == "ramp"
    assert tier3.parse_steer("s.neg.L11.decay8")[1].decay == 8
    for bad in ("s.neg.L11.trans", "s.neg.L11.gate.hybpp200.tlast4", "s.neg.L11.gate.hyb200.trans.tramp",
                "s.neg.L11.decay0"):
        with pytest.raises(ValueError):
            tier3.parse_steer(bad)


def test_velocity_options(tier3):
    spec = tier3.parse_velocity("v.negative.cfg.gate.last4")
    assert spec.gate and spec.last == 4 and spec.schedule == "const"
    spec = tier3.parse_velocity("v.negative.rpp.gate.g5")
    assert spec.gamma == 0.5
    spec = tier3.parse_velocity("v.same.acfg.k8.r50")
    assert (spec.draws, spec.ratio) == (8, 0.5)
    assert tier3.parse_velocity("v.negative.cfg.n20").steps == 20
    for bad in ("v.negative.rpp.last4", "v.same.cfg", "v.negative.cfg.foo", "v.negative.pp.trans"):
        with pytest.raises(ValueError):
            tier3.parse_velocity(bad)


def test_schedules(tier3):
    assert np.allclose(tier3.schedule("const", 2.0), 2.0)
    w = tier3.schedule("const", 3.0, last=4)
    assert np.allclose(w[:6], 1.0) and np.allclose(w[6:], 3.0)
    w = tier3.schedule("const", 3.0, first=2)
    assert np.allclose(w[:2], 3.0) and np.allclose(w[2:], 1.0)
    w = tier3.schedule("int", 2.0)
    assert w[0] == 1.0 and w[-1] == 1.0 and np.allclose(w[1:-1], 2.0)
    ramp = tier3.schedule("ramp", 2.0)
    assert ramp[0] == 1.0 and np.all(np.diff(ramp) > 0) and ramp[-1] < 3.0
    assert np.allclose(tier3.schedule("bell", 1.0), [1.0, 1.8, 2.4, 2.8, 3.0, 3.0, 2.8, 2.4, 1.8, 1.0], atol=1e-5)
    assert len(tier3.schedule("const", 2.0, steps=20)) == 20
    coef = tier3.coef_of(tier3.schedule("const", 2.0))
    assert np.allclose(coef.sum(1), 1.0) and np.allclose(coef[:, 0], 2.0)
