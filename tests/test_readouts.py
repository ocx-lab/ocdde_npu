"""Numerical checks for sparse state, alignment and pocket edge cases."""

from types import SimpleNamespace as Atom

import numpy as np
import pytest

import ocdde as dde
from ocdde.gfep import CHAIN, CUBE
from ocdde.pockets import _bonds


def test_kernels_and_zero_bins():
    for op in (CUBE, CHAIN):
        np.testing.assert_allclose(op.sum(0), 1)
        assert (op > 0).all()
    np.testing.assert_allclose(CUBE, CUBE.T)
    x = [10, 0, 0, 0, 0, 0, 0, 0]
    y = x[::-1]
    np.testing.assert_allclose(dde.analysis.relative_shift(x, y), CUBE[:, 7] / CUBE[:, 0] - 1)
    np.testing.assert_allclose(
        dde.analysis.relative_shift(x, y, chain=True), CHAIN[:, 7] / CHAIN[:, 0] - 1
    )
    with pytest.raises(ValueError):
        dde.analysis.relative_shift([0] * 8, y)


def test_cleft_strict_quartiles_and_polarity():
    reference = np.repeat(np.arange(5.0)[:, None], 3, axis=1)
    out = dde.analysis.cleft_shift(reference, np.full((4, 3), 1.0))
    np.testing.assert_allclose(out["thresholds"], 1)
    assert out["reference_occupancy"][7] == 0.2 and out["variant_occupancy"][0] == 1
    expected = CUBE[:, 0] / (0.8 * CUBE[:, 0] + 0.2 * CUBE[:, 7]) - 1
    assert out["score"] == pytest.approx(-expected.mean())
    with pytest.raises(ValueError):
        dde.analysis.cleft_distances(np.zeros((1, 6, 3)), [[1, 2], [3, 4], [5, 7]])


def _chain(seq, xyz, atoms=None):
    if atoms is None:
        atoms = tuple(
            Atom(res_id=i + 1, atom_name="CA", chain_id="A", element="C") for i in range(len(seq))
        )
    return dde.Ensemble(seq, atoms, xyz, np.zeros(len(xyz)))


def test_shift_panel_resampling_follows_sequence_across_reordering_and_renaming():
    xyz = np.zeros((5, 3, 3))
    xyz[:, 1:, 0] = 3.8
    xyz[:, 2, 1] = 3.8
    ref = _chain("GGG", xyz.copy())
    xyz[:, 2, 1] = [3.8, 3.7, 3.9, 4.0, 4.2]
    variants = {"first": _chain("AGG", xyz), "second": _chain("GAG", xyz)}
    original = dde.analysis.shift_panel(ref, variants, draws=2, seed=42)
    reversed_panel = dde.analysis.shift_panel(ref, reversed(variants.items()), draws=2, seed=42)
    assert original == reversed_panel
    assert list(reversed_panel["emd"]) == ["second", "first"]
    alone = dde.analysis.shift_panel(ref, {"renamed": variants["second"]}, draws=2, seed=42)
    assert alone["emd"]["renamed"] == original["emd"]["second"]
    full = dde.analysis.shift_panel(ref, variants)
    assert full["mean_by_position"] == {1: 0.0, 2: 0.0}


def test_contacts_length_penalty_and_missing_atoms():
    ref = np.zeros((2, 3, 3))
    ref[:, 1, 0] = 8
    ref[:, 2, 0] = 3
    wt = _chain("GAG", ref)
    assert dde.analysis.stability_from_ensembles(wt, wt)["score"] == pytest.approx(0.0)
    insertion = _chain("GAGV", np.pad(ref, ((0, 0), (0, 1), (0, 0))))
    out = dde.analysis.stability_from_ensembles(wt, insertion)
    assert out["mean_variant_q"] == 0.75
    fractions = dict(reference=[1, 1], variant=[0.75, 0.75])
    direct = dde.analysis.stability_shift(**fractions)
    task = dde.analysis.run("stability", **fractions)
    assert out.keys() == direct.keys() == task.keys()
    for key in out:
        np.testing.assert_array_equal(out[key], direct[key])
        np.testing.assert_array_equal(out[key], task[key])
    deletion = _chain("GA", ref[:, :2])
    assert dde.analysis.stability_from_ensembles(wt, deletion)["mean_variant_q"] == 0
    ref[:, 2, 0] = 4.5
    with pytest.raises(ValueError, match="no non-adjacent"):
        dde.analysis.stability_from_ensembles(wt, wt)


def test_symmetric_side_chain_permutations():
    atoms = tuple(
        Atom(res_id=i, atom_name=a, chain_id="A", element=a[0])
        for i, a in [(1, "CA"), (1, "OD1"), (1, "OD2"), (2, "CA"), (3, "CA")]
    )
    xyz = np.zeros((3, 5, 3))
    xyz[:, :, 0] = [0, 1, -1, 3, 5]
    wt = _chain("DAG", xyz, atoms)
    permuted = _chain("DAG", xyz[:, [0, 2, 1, 3, 4]], atoms)
    assert dde.analysis.stability_from_ensembles(wt, permuted)["mean_variant_q"] == 1


def test_kinase_recovery_angles_and_unassigned():
    def row(target, phi):
        return {"target": target, "state": "DFGin-BLAminus", "X_phi": phi, "X_psi": 5}

    ref = [row("a", 179), row("b", 20)]
    pred = [row("a", -179)] * 4 + [row("b", 20), {"target": "b", "state": None}]
    out = dde.analysis.kinase_states(pred, reference=ref, budget={"a": 4, "b": 2}, repeats=3)
    assert out["recall"] == out["jaccard"] == out["matched_recall"] == 1
    assert out["by_state"]["DFGin-BLAminus"]["matched_recall"] == 1
    assert out["by_state"]["DFGin-BLAplus"]["recall"] is None
    geometry = out["geometry"]["DFGin-BLAminus"]["X"]
    assert geometry["shared_targets"] == 2 and 0 < geometry["js"] < 0.1
    pred2 = [pred[0], pred[4]]
    check = dde.analysis.kinase_states(pred2, reference=ref)
    assert check["geometry"] == out["geometry"]
    with pytest.raises(ValueError):
        dde.analysis.kinase_states([{"target": "a", "state": "typo"}])


def test_reverse_screen_cutoffs_ties_and_equal_cofactors():
    def frame(d, salt="Saltbr-in"):
        return dict(Spine="Spine-out", Saltbr=salt, APE10_DFG4=d)

    q = {"A": [frame(2)], "B": [frame(None)], "C": [frame(999)]}
    a = {k: [frame(1)] * 5 for k in q}
    b = {k: [frame(3, "Saltbr-na")] for k in q}
    out = dde.analysis.reverse_screen(q, a, b)
    assert out["thresholds"] == dict(inhibitor=2, atp=1, adp=3)
    assert [r["rank"] for r in out["results"]] == [1, 2.5, 2.5]
    expected = CUBE[7, 7] / (0.5 * (CUBE[7, 7] + CUBE[7, 5])) - 1
    assert out["results"][0]["score"] == pytest.approx(expected)
    with pytest.raises(ValueError):
        dde.analysis.reverse_screen(q, a, {})


def test_screen_excludes_unavailable_labels_before_pooling():
    valid = dict(Spine="Spine-out", Saltbr="Saltbr-in", APE10_DFG4=4.0)
    missing_distance = dict(valid, Saltbr="Saltbr-na", APE10_DFG4=None)
    clean = {"one": [valid, missing_distance]}
    mixed = {
        "one": [
            dict(valid, Spine="Spine-none", APE10_DFG4=800.0),
            valid,
            dict(valid, Saltbr="Saltbr-none", APE10_DFG4=0.1),
            missing_distance,
        ]
    }
    out = dde.analysis.reverse_screen(mixed, clean, clean)
    assert out["results"] == dde.analysis.reverse_screen(clean, clean, clean)["results"]
    assert out["thresholds"]["inhibitor"] == 4.0
    assert out["frame_counts"]["inhibitor"]["one"] == dict(
        total=4, valid=2, skipped=2, with_distance=1
    )
    assert out["frame_counts"]["atp"]["one"]["skipped"] == 0
    with pytest.raises(ValueError, match="Unrecognized"):
        dde.analysis.reverse_screen({"one": [dict(valid, Saltbr="typo")]}, clean, clean)


def test_kincore_log_pairing():
    def label(key):
        return f"{key} 0 A 0 Labels " + "x " * 10 + "Saltbr-in x x Spine-out"

    lines = [
        label("a"),
        label("b"),
        "b 0 A 0 Distances APE10_DFG4 999",
        "a 0 A 0 Distances APE10_DFG4 1.5",
    ]
    rows = dde.analysis.kincore_records(iter(lines))
    assert [r["APE10_DFG4"] for r in rows] == [1.5, None]
    panel = {"one": "\n".join(lines)}
    assert dde.analysis.reverse_screen(panel, panel, panel)["results"][0]["score"] == 0
    panel = {"one": "\n".join(lines + [label("c").replace("Spine-out", "Spine-none")])}
    assert (
        dde.analysis.reverse_screen(panel, panel, panel)["frame_counts"]["adp"]["one"]["skipped"]
        == 1
    )
    for bad in (lines[:3], lines + lines[:1], lines + lines[2:3]):
        with pytest.raises(ValueError):
            dde.analysis.kincore_records(bad)


def test_pocket_feature_scale_and_classifier():
    assert ("CD1", "CG1") in _bonds("I")
    graph = np.array([[0, 1], [1, 0]])
    features = dde.analysis.pocket_features(
        np.array([np.zeros((4, 2)), np.ones((4, 2))]), [1, 3], graph
    )
    assert features.shape == (2, 17)
    np.testing.assert_allclose(features[0, 8:16], np.log(3))
    np.testing.assert_allclose(features[:, -1], [0.5, 1.5])
    x = np.tile(features, (2, 1))
    params = dde.analysis.fit_pocket(x, [0, 1, 1, 0])
    np.testing.assert_allclose(dde.analysis.pocket_scores(features, **params), 0, atol=1e-7)
    with pytest.raises(ValueError):
        dde.analysis.fit_pocket(x, [0] * 4)


def test_cavity_graph_counts_atom_pairs_and_empty_frames():
    atoms = tuple(
        Atom(res_id=i, atom_name=a, chain_id="A", element="C") for i in [1, 2] for a in ["CA", "C"]
    )
    apo = _chain("GG", np.arange(24).reshape(2, 4, 3), atoms)
    graph = dde.analysis.cavity_graph(apo, [[[[1, 1, 1], [1, 1, 2]]], []])
    np.testing.assert_allclose(graph, [[0, 8], [8, 0]])


def test_reverse_screen_roundoff_tie():
    def record(bits):
        return dict(
            Spine="Spine-out" if bits & 4 else "Spine-in",
            Saltbr="Saltbr-in" if bits & 2 else "Saltbr-out",
            APE10_DFG4=1 if bits & 1 else None,
        )

    # 110 and 101 have the same Hamming distance to 111.
    panel = {"x": [record(i) for i in (0, 1, 6)], "y": [record(i) for i in (0, 1, 5)]}
    base = {k: [record(1)] for k in panel}
    a, b = dde.analysis.reverse_screen(panel, base, base)["results"]
    assert a["score"] == pytest.approx(b["score"], abs=1e-14)
    assert a["rank"] == b["rank"] == 1.5


def test_rank_precision_and_conventions():
    from ocdde.gfep import descending_ranks

    scores = np.array([1.0, 1.0 + 1e-14, 1.0 - 1e-11])
    np.testing.assert_array_equal(descending_ranks(scores, method="min"), [1, 1, 3])
    np.testing.assert_array_equal(descending_ranks(scores, method="average"), [1.5, 1.5, 3])
    assert scores[0] != scores[1]


def test_pocket_requires_replicates_before_reading_probes():
    def probes():
        pytest.fail("The apo sample must be checked before drawing any probe")
        yield

    with pytest.raises(ValueError, match="two retained apo"):
        dde.analysis.probe_response(_chain("GG", np.zeros((1, 2, 3))), probes())


def test_stability_blocks_preserve_inputs():
    atoms = tuple(
        Atom(res_id=i, atom_name=a, chain_id="A", element=a[0])
        for i, a in [(1, "CA"), (1, "OD1"), (1, "OD2"), (2, "CA"), (3, "CA")]
    )
    xyz = np.zeros((69, len(atoms), 3))
    xyz[:, :, 0] = [0, 1, -1, 3, 5]
    xyz[1::2, 1:3, 0] = [-1, 1]
    xyz.setflags(write=False)
    ref = _chain("DAG", xyz, atoms)
    result = dde.analysis.stability_from_ensembles(ref, _chain("DAG", xyz[::-1], atoms))
    assert result["mean_reference_q"] == result["mean_variant_q"] == 1
    assert result["score"] == pytest.approx(0)


def test_landscape_unequal_regime_counts():
    x = [[1, 1], [2, 2], [3, 3]]
    query = x + x[:1]
    settings = dict(seed=15, bins=3, sigma=0, resamples=20000)
    result = dde.analysis.landscape(x, query, regimes=[1, 2, 3, 1], **settings)
    assert result["rmse"] < 0.03
    assert dde.analysis.landscape(x, query, **settings)["rmse"] > 0.15
    assert dde.analysis.landscape(x, x, regimes=[1, 2, 3], **settings) == dde.analysis.landscape(
        x, x, **settings
    )
    with pytest.raises(ValueError, match="one regime"):
        dde.analysis.landscape(x, query, regimes=[1, 2, 3], **settings)


@pytest.mark.parametrize("weighted", [True, False])
def test_landscape_blocks_match_one_draw(weighted):
    from ocdde.landscape import _BLOCK, _draw_blocks

    x = np.arange(8.0).reshape(4, 2)
    n = 2 * _BLOCK + 7
    rng = np.random.default_rng(17)
    weights = [1 / 6, 1 / 3, 1 / 3, 1 / 6] if weighted else None
    expected = x[rng.choice(len(x), n, p=weights)] + 0.2 * rng.standard_normal((n, 2))
    blocks = list(_draw_blocks(x, n, 0.2, 17, weights))
    assert [len(b) for b in blocks] == [_BLOCK, _BLOCK, 7]
    np.testing.assert_array_equal(np.concatenate(blocks), expected)
