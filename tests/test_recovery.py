"""Verify offline summaries against exhaustive finite sets and rigid transforms."""

from itertools import combinations, product

import numpy as np
import pytest

from ocdde import analysis


@pytest.mark.parametrize("higher", [True, False])
def test_sampling_curve_ties_and_strict_threshold(higher):
    scores = [0.3, 0.7, 0.5, 0.5, 0.2]
    budgets = [5, 1, 3, 4, 2]
    curve = analysis.sampling_curve(scores, budgets, higher_is_better=higher, threshold=0.5)
    for row, k in zip(curve, budgets, strict=True):
        best = np.array([(max if higher else min)(s) for s in combinations(scores, k)])
        assert row["budget"] == k
        assert row["expected_best"] == pytest.approx(best.mean())
        assert row["success_probability"] == pytest.approx(
            np.mean(best > 0.5 if higher else best < 0.5)
        )


def test_endpoint_independent_exact_distribution():
    a, b = [0.74, 0.83, 0.9, 0.8], [0.61, 0.62, 0.95]
    results = analysis.endpoint_recovery(a, b, 0.6, budgets=[1, 2, 3])
    assert results["recovered"] and results["ensemble_tm"] == pytest.approx(0.925)
    for k, row in enumerate(results["curve"], 1):
        tm = np.array(
            [(max(u) + max(v)) / 2 for u, v in product(combinations(a, k), combinations(b, k))]
        )
        assert row["expected_tm"] == pytest.approx(tm.mean())
        assert row["recovery_probability"] == pytest.approx(np.mean(tm > results["threshold"]))
    tie = analysis.endpoint_recovery([0.775], [0.775], 0.5)
    assert not tie["recovered"] and tie["curve"][0]["recovery_probability"] == 0
    boundary = analysis.endpoint_recovery([0.9500000000000001], [0.33], 0.2)
    assert boundary["ensemble_tm"] == boundary["threshold"]
    assert boundary["curve"][0]["recovery_probability"] == 0


def test_metric_specific_best():
    r = analysis.structure_recovery(
        dict(tm_score=[0.6, 0.9], rmsd=[1.0, 1.5], lddt=[0.3, 0.2]), budgets=[1, 2]
    )
    assert r["metrics"]["tm_score"]["index"] == 1
    assert r["metrics"]["rmsd"]["index"] == 0
    assert r["metrics"]["lddt"]["curve"][-1]["expected_best"] == 0.3


def test_fidelity_and_pocket_recovery_in_common_frame():
    x = np.random.default_rng(12).normal(size=(5, 8, 3))
    y = x[:, :, [1, 2, 0]] + np.array([4, 1, -8])
    got = analysis.ensemble_fidelity(x, y)
    assert got["gaussian_rms_w2"] == pytest.approx(0, abs=1e-7)
    assert got["rmsf_correlation"] == pytest.approx(1)
    pocket = [2, 4, 5]
    got = analysis.pocket_fidelity(x, y, pocket, reference_sasa=[2] * 5, sample_sasa=[3] * 5)
    assert got["sasa_w1"] == 1 and len(got["reference_rmsf"]) == len(pocket)
    y[1:, 1, :] += 10
    changed = analysis.pocket_fidelity(x, y, pocket)
    assert changed["gaussian_rms_w2"] > 0.1
    hit = analysis.pocket_recovery(x[0], y, pocket, cutoff=0.01)
    assert hit["fraction"] == 0.2 and hit["best_index"] == 0
    constant = analysis.ensemble_fidelity(x[[0, 0]], y[[0, 0, 0]])
    assert constant["rmsf_correlation"] is None


def test_pose_occupancy_uses_mean_and_strict_cutoff():
    r = analysis.pose_occupancy([[[2, 0, 0]], [[4, 0, 0]]], [[[1, 0, 0]], [[3, 0, 0]]])
    assert r["hits"] == 1 and r["fraction"] == 0.5


@pytest.mark.parametrize(
    "task, inputs",
    [
        ("sampling_curve", dict(values=[1, 2], budgets=[3])),
        ("sampling_curve", dict(values=[1, 2], budgets=[1, 1])),
        ("structure_recovery", dict(metrics=dict(rmsd=[1], lddt=[0.5, 0.1]))),
        ("structure_recovery", dict(metrics=dict(unknown=[1]))),
        ("endpoint_recovery", dict(tm_a=[1.01], tm_b=[1.0], tm_pair=0.7)),
        ("ensemble_fidelity", dict(reference=np.zeros((2, 4, 3)), samples=np.zeros((3, 5, 3)))),
        (
            "pocket_fidelity",
            dict(
                reference=np.zeros((2, 4, 3)),
                samples=np.zeros((3, 4, 3)),
                pocket=[1],
                reference_sasa=[1, 2],
            ),
        ),
        (
            "pocket_recovery",
            dict(reference=np.zeros((4, 3)), samples=np.zeros((3, 4, 3)), pocket=[0]),
        ),
        ("pose_occupancy", dict(candidates=[[[0, 0, 0]]], reference=[[0, 0, 0]], cutoff=-1)),
    ],
)
def test_bad_recovery_input(task, inputs):
    with pytest.raises(ValueError):
        analysis.run(task, **inputs)


def test_pose_occupancy_unifies_reference_symmetry_before_averaging():
    pose = np.array(
        [[-3, 0, 0], [-1.5, 0.65, 0], [0, 0, 0], [1.5, 0.65, 0], [3, 0, 0]], dtype=np.float32
    )
    candidates = [pose, pose[::-1], pose + np.array([0, 0, 3])]
    orders = [list(range(5)), list(reversed(range(5)))]
    for ref in ([pose, pose[::-1]], [pose[::-1], pose]):
        result = analysis.pose_occupancy(candidates, ref, permutations=orders)
        np.testing.assert_allclose(result["rmsd"], [0, 0, 3])
        assert result["fraction"] == pytest.approx(2 / 3)
    assert analysis.pose_occupancy([pose], [pose, pose[::-1]])["hits"] == 0
    with pytest.raises(ValueError, match="permutations"):
        analysis.pose_occupancy([pose], [pose, pose], permutations=[[0, 0, 1, 2, 3]])


def test_fidelity_preserves_float32_and_validates_late_blocks(monkeypatch):
    from ocdde import fidelity
    from ocdde._validation import coordinates

    x = np.random.default_rng(42).normal(size=(80, 300, 3)).astype(np.float32)
    y = x[::-1]
    reference = analysis.pocket_fidelity(x.astype(float), y.astype(float), [1, 3, 5])
    assert np.shares_memory(coordinates(y, preserve_dtype=True), y)
    moments = fidelity._moments

    def check_dtype(frames, target, rows):
        assert np.shares_memory(x, frames) and frames.dtype == np.float32
        return moments(frames, target, rows)

    monkeypatch.setattr(fidelity, "_moments", check_dtype)
    actual = analysis.pocket_fidelity(x, y, [1, 3, 5])
    for key in ("sample_rmsf", "reference_rmsf", "gaussian_rms_w2"):
        np.testing.assert_allclose(actual[key], reference[key], atol=1e-12)
    analysis.ensemble_fidelity(x, y)
    x[-1, -1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        analysis.pocket_fidelity(x, y, [1, 3, 5])
