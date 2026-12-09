import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]


@pytest.fixture(scope="module")
def tier2():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import serve_tier2

    return serve_tier2


@pytest.fixture(scope="module")
def ops():
    pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "policy_server/pi05_cf"))
    import steer_ops

    return steer_ops


def test_old_names_parse_the_same(tier2):
    spec = tier2.parse("s.neg.L11.gate.hyb150.vplain")
    assert (spec.base, spec.layer, spec.gate, spec.hybrid, spec.table, spec.negative) == ("neg", 11, "gate", 1.5, "const", "vplain")
    assert tier2.parse("s.neg.L11.first6").arg == 6
    assert tier2.parse("s.neg.L11.gate.hybpp100").table == "pp"


def test_new_bases_and_options(tier2):
    spec = tier2.parse("s.did.L11.gate")
    assert spec.base == "did" and spec.tokens == "image" and not spec.norm
    spec = tier2.parse("s.neg.L11.gate.np.top30")
    assert spec.norm and spec.top == 0.3
    spec = tier2.parse("s.neg.L11.gate.two8")
    assert (spec.stage, spec.stage_layer) == ("two", 8)
    assert tier2.parse("s.neg.L11.gate.bind8").patches == ("bind", 8)
    assert tier2.parse("s.neg.L11.gate.seg").patches == ("seg", None)
    assert tier2.parse("s.neg.L11.gate.wrist").tokens == "wrist"
    assert tier2.parse("s.neg.L11.gate.hybrpp100").table == "rpp"
    assert tier2.parse("s.neg.L11.gate.hybopg200").hybrid == 2.0
    assert tier2.parse("s.selfspot.L11.gate.orth").orth
    assert tier2.parse("s.neg.L11.gate.fast").fast and not tier2.parse("s.neg.L11.gate").fast


def test_bad_names_fail(tier2):
    for bad in ("s.foo.L11", "s.neg.L18", "s.neg.L11.two11", "s.neg.L11.ml12", "s.did.L11.ml8", "s.rand.L11.orth",
                "s.neg.L11.seg.wrist", "s.neg.L11.top0", "s.neg.L11.vgen", "s.neg.L11.hybxyz100"):
        with pytest.raises(ValueError):
            tier2.parse(bad)


def test_velocity_names(tier2):
    assert tier2.parse_velocity("v.negation.cfg.gate") == tier2.Velocity("negation", "cfg", True)
    assert tier2.parse_velocity("v.segmask.rpp") == tier2.Velocity("segmask", "rpp", False)
    for bad in ("v.foo.cfg", "v.negative.xyz", "v.negative.cfg.open", "v.negative"):
        with pytest.raises(ValueError):
            tier2.parse_velocity(bad)


def test_gated_old_nulls(tier2):
    assert tier2.gated_old("did-gate") == "did"
    assert tier2.gated_old("segmask-gate") == "segmask"
    assert tier2.gated_old("negative-gate") is None
    assert tier2.gated_old("did-step") is None


def test_token_sets(ops):
    assert ops.token_set("base", 968).sum() == 256 and ops.token_set("base", 968)[:256].all()
    assert ops.token_set("wrist", 968)[256:512].all() and ops.token_set("wrist", 968).sum() == 256
    assert ops.token_set("imgtxt", 968).all()


def test_top_tokens_keeps_the_largest(ops):
    gap = np.zeros((1, 10, 3), dtype=np.float32)
    gap[0, [2, 5, 7], 0] = [3.0, 1.0, 2.0]
    allowed = np.arange(10) < 8
    assert np.flatnonzero(ops.top_tokens(gap, allowed, 0.25)).tolist() == [2, 7]
    gap[0, 9, 0] = 10.0
    assert 9 not in np.flatnonzero(ops.top_tokens(gap, allowed, 0.25))


def test_renorm_restores_token_norms(ops):
    rng = np.random.default_rng(0)
    a = rng.standard_normal((1, 6, 4)).astype(np.float32)
    b = a + rng.standard_normal((1, 6, 4)).astype(np.float32)
    tokens = np.array([True, True, True, False, False, False])
    out = np.asarray(ops.renorm(a, b, tokens))
    assert np.allclose(np.linalg.norm(out[0, :3], axis=-1), np.linalg.norm(a[0, :3], axis=-1), atol=1e-5)
    assert np.allclose(out[0, 3:], b[0, 3:])


def test_orthogonal_part(ops):
    d = np.array([[[1.0, 1.0], [2.0, 0.0]]], dtype=np.float32)
    r = np.array([[[1.0, 0.0], [0.0, 3.0]]], dtype=np.float32)
    out = np.asarray(ops.orthogonal(d, r))
    assert np.allclose(out, [[[0.0, 1.0], [2.0, 0.0]]])
    assert np.allclose((out * r).sum(-1), 0.0)


def test_match_norms(ops):
    rng = np.random.default_rng(1)
    d, g = rng.standard_normal((1, 5, 8)), rng.standard_normal((1, 5, 8))
    out = np.asarray(ops.match_norms(d.astype(np.float32), g.astype(np.float32)))
    assert np.allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(g, axis=-1), atol=1e-5)


def test_camera_permutation_stays_inside_each_camera(ops):
    perm = ops.camera_permutation(968)
    assert sorted(perm[:256]) == list(range(256)) and sorted(perm[256:512]) == list(range(256, 512))
    assert (perm[512:] == np.arange(512, 968)).all()
    assert not (perm[:256] == np.arange(256)).all()


def test_names_by_spot(ops):
    trained = {"a": "A", "b": "A", "c": "B", "d": "B", "e": "A"}
    assert ops.spot_names(trained, "A", {"b"}) == ["a", "e"]
    assert ops.own_names(trained, "a", ["e"]) == ["b"]
    assert ops.nearest_spot({"A": [0.0, 0.0], "B": [1.0, 1.0]}, [0.8, 0.9]) == "B"
