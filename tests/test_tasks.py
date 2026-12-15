"""Exercise every task with small synthetic inputs, without model weights."""

import io
import json
import sys
from types import SimpleNamespace as Record

import numpy as np
import pytest

import ocdde as dde
from ocdde.__main__ import main
from ocdde.sampling import mixture_weights
from ocdde.structure import align


def screen_row(spine, d):
    return {"Spine": spine, "Saltbr": "Saltbr-in", "APE10_DFG4": d}


def requests():
    ref = {"x": [screen_row("Spine-in", 1)], "y": [screen_row("Spine-in", None)]}
    return {
        "dimensions": dict(sequence="GAG"),
        "affinity": dict(sequence="GAG", ligands=["CCO", "CCCO"]),
        "idr_shift": dict(sequence="GAG", variants={"one": "GGA", "two": "GGG"}, repeats=10),
        "saxs_shift": dict(sequence="GAG", variant="GGG"),
        "ensemble_shift": dict(
            sequence="GAG", variants={"one": "GGG"}, reference_samples=8, draws=5
        ),
        "rna_rmsf": dict(sequence="ACGU", core=[1, 2, 3]),
        "stability": dict(sequence="GAG", variant="GAAG"),
        "cleft_shift": dict(
            sequence="GAGGAG", variant="GAGGGG", ligand="CCO", pairs=[[1, 4], [2, 5], [3, 6]]
        ),
        "poses": dict(sequence="GAG", ligand="CCO", count=2),
        "pockets": dict(
            sequence="GGG",
            graph=[[0, 1, 0], [1, 0, 0], [0, 0, 0]],
            classifier={"coefficients": [0.0] * 17, "intercept": 0.0},
        ),
        "landscape": dict(
            sequence="GAG",
            center=[0.0] * 3,
            components=[[1, 0], [0, 1], [1, 1]],
            reference=[[0.0, 0.0], [0.1, 0.2]],
            resamples=100,
            bins=4,
        ),
        "go_effects": dict(
            exponents=[1.0, 2.0, 3.0, 4.0], annotations={"term": [True, True, False, False]}
        ),
        "kinase_states": dict(samples=[{"target": "x", "state": "DFGin-BLAminus"}]),
        "reverse_screen": dict(
            inhibitor={"x": [screen_row("Spine-out", 1)], "y": ref["y"]}, atp=ref, adp=ref
        ),
    }


def test_analysis_catalogue(capsys):
    main(["analysis", "--list"])
    assert (
        {s.split()[0] for s in capsys.readouterr().out.splitlines()}
        == set(offline_requests())
        == set(dde.analysis.TASKS)
    )
    assert len(dde.analysis.TASKS) == 24
    assert all(dde.analysis.TASKS.values())


@pytest.mark.parametrize("task", list(requests()))
def test_run_command(task, model, monkeypatch, capsys):
    flags = (
        []
        if task in ("kinase_states", "reverse_screen", "go_effects")
        else ["--ckpt", "test.pt", "--num-samples", "6"]
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(requests()[task])))
    main(["run", task, "-", *flags])
    response = json.loads(capsys.readouterr().out)
    assert response
    assert bool(model.calls) == bool(flags)
    if task == "pockets":
        assert np.shape(response["features"]) == (3, 17)
        assert len(response["scores"]) == 3 and len(model.calls) == 5
    if task == "idr_shift":
        assert len(response["variants"]["one"]["delta_pr"]) == 110
    if task == "cleft_shift":
        assert model.calls[0][-1].self_cond_iters == 2
    if task == "poses":
        assert np.shape(response["ligand_xyz"]) == (2, 3, 3)


def test_retained_regimes_and_quality(model):
    model.drop = {0}
    e = dde.sample("GGG", model=model, num_samples=6, spread="idp", quality="geometry")
    np.testing.assert_allclose(e.weights, [1 / 6, 1 / 6, 1 / 3, 1 / 6, 1 / 6])
    model.drop.add(3)
    with pytest.raises(ValueError, match=r"spread.*37=0/2.*41=2/2.*45=2/2"):
        dde.run("dimensions", model=model, num_samples=6, sequence="GGG")


def test_mixture_radius_and_total_variance():
    xyz = np.zeros((4, 2, 3))
    xyz[:, 0, 0] = [2, 2, 2, 6]
    regimes = [1, 1, 1, 2]
    out = dde.dimensions(xyz, regimes=regimes)
    assert out["mean_rg"] == pytest.approx(2.0)
    assert out["rms_rg"] == pytest.approx(np.sqrt(5))
    assert out["se_rg"] == pytest.approx(np.sqrt(1 / 3))
    np.testing.assert_allclose(mixture_weights(regimes), [1 / 6, 1 / 6, 1 / 6, 1 / 2])


def test_histogram_overflow_and_frame_weights():
    xyz = np.zeros((2, 2, 3))
    xyz[:, 0, 0] = [1.2, 1000]
    np.testing.assert_allclose(dde.pair_distribution(xyz, bins=4, weights=[1, 2]), [0, 0.5, 0, 1])
    shift = dde.pair_shift(xyz, xyz[::-1], bins=4)
    np.testing.assert_allclose(shift["delta_pr"], 0)
    with pytest.raises(ValueError):
        dde.pair_distribution(xyz, weights=[-1, 2])


def test_go_uses_complement_and_sample_variance():
    result = dde.go_effects(**requests()["go_effects"])
    assert result["term"]["cohen_d"] == pytest.approx(-2 * np.sqrt(2))
    with pytest.raises(ValueError):
        dde.go_effects([1, 2, 3], {"bad": [True, True, False]})


def test_alignment_rmsf_and_assignment():
    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(5, 8, 3))
    rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    moved = xyz @ rot + 20
    np.testing.assert_allclose(align(moved[:1], xyz[0]), xyz[:1], atol=1e-12)
    stacked = np.stack((xyz[0], moved[0]))
    assert dde.rna_rmsf(stacked, core="auto")["mean_rmsf"] < 1e-12
    assert dde.ensemble_shift(xyz, moved[::-1]) < 1e-6
    assert dde.ensemble_shift(xyz, -xyz) > 0
    with pytest.raises(ValueError):
        dde.ensemble_shift(xyz, moved[:2])
    with pytest.raises(ValueError):
        dde.rna_rmsf(xyz, core=[1, 1, 2])


def test_pose_matching_and_symmetry():
    rmsd = [[0.0, 2.0], [1.0, 4.0]]
    out = dde.pose_recovery(rmsd)
    assert out["complete"] and out["distinct_matches"] == 1
    assert not out["distinct_complete"]
    assert dde.pose_recovery([[0, 1], [1, np.inf]])["distinct_complete"]
    assert not dde.pose_recovery([[2.0]])["any_hit"]
    x = np.array([[[0, 0, 0], [3, 0, 0]]])
    assert dde.pose_rmsd(x, x[:, ::-1])[0, 0] == 3
    assert dde.pose_rmsd(x, x[:, ::-1], permutations=[[0, 1], [1, 0]])[0, 0] == 0


def test_landscape_and_projections():
    x = np.arange(8)[None, :, None] * np.array([10.0, 0.0, 0.0])
    out = dde.project(x, [0], [[1.0, 2.0]], kind="contacts")
    np.testing.assert_allclose(out, [[np.exp(-3 / 0.8), 2 * np.exp(-3 / 0.8)]])
    points = np.random.default_rng(8).normal(size=(25, 2))
    out = dde.landscape(points, points, bins=5, resamples=1000)
    assert out["coverage"] == 1 and out["mae"] == 0 and out["rmse"] == 0
    assert out["pearson"] == pytest.approx(1)
    assert dde.landscape(points, points + 100, bins=5, resamples=1000)["coverage"] == 0


def offline_requests():
    xyz = np.random.default_rng(147).normal(size=(3, 4, 3)).tolist()
    trace = dict(ca=xyz, regimes=[1, 1, 2])
    return {
        "affinity": dict(
            ligands=["CCO", "CCCO"],
            contacts=[[[0], [0]], [[1], [1]]],
            matched=[[0, 0], [1, 1]],
            clearance=[[0.4, 0.8], [1, 1]],
        ),
        "dimensions": trace,
        "idr_shift": dict(parent=trace, variants={"one": trace}, repeats=8),
        "saxs_shift": dict(reference=xyz, variant=xyz),
        "ensemble_shift": dict(reference=xyz, variant=xyz),
        "rna_rmsf": dict(xyz=xyz),
        "stability": dict(reference=[0.5, 0.8], variant=[0.6, 0.7]),
        "cleft_shift": dict(reference=[[2, 1, 1]], variant=[[1, 2, 1]]),
        "poses": dict(rmsd=[[1, 4], [4, 1]]),
        "contact_consistency": dict(contacts=[[[0, 1]], [[0, 1]], []]),
        "pose_validity": dict(
            ligand="CC",
            ligand_xyz=[[0, 0, 0], [1.5, 0, 0]],
            protein_xyz=[[5, 0, 0]],
            protein_elements=["C"],
        ),
        "pose_occupancy": dict(candidates=xyz, reference=xyz[0]),
        "fingerprint_similarity": dict(first=[1, 0], second=[1, 1]),
        "ensemble_fidelity": dict(reference=xyz, samples=xyz),
        "pocket_fidelity": dict(reference=xyz, samples=xyz, pocket=[1, 2]),
        "endpoint_recovery": dict(tm_a=[0.6, 0.99], tm_b=[0.7, 0.9], tm_pair=0.6),
        "pocket_recovery": dict(reference=xyz[0], samples=xyz, pocket=[1]),
        "structure_recovery": dict(metrics=dict(lddt=[0.3, 0.6], rmsd=[1, 2])),
        "sampling_curve": dict(values=[1, 2, 3], budgets=[1, 2]),
        "pockets": dict(
            response=np.ones((2, 4, 2)).tolist(), packing=[1, 1], graph=[[0, 1], [1, 0]]
        ),
        "landscape": dict(reference=[[1, 2], [2, 4]], samples=[[1, 2], [2, 4]], resamples=100),
        **{k: requests()[k] for k in ("kinase_states", "reverse_screen", "go_effects")},
    }


@pytest.mark.parametrize("task", list(offline_requests()))
def test_offline_json(task, capsys, tmp_path, monkeypatch):
    assert set(offline_requests()) == set(dde.analysis.TASKS)
    for name in ("opencomplex", "opencomplex2"):
        monkeypatch.setitem(sys.modules, name, None)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(offline_requests()[task]))
    main(["analysis", task, str(path)])
    result = json.loads(capsys.readouterr().out)
    assert result
    if task == "idr_shift":
        assert result["variants"]["one"]["delta_rg"] == pytest.approx(0)
    if task == "kinase_states":
        assert result["targets_per_state"]["DFGin-BLAminus"] == 1
    if task == "affinity":
        assert len(result["results"]) == 2
    if task == "poses":
        assert result["distinct_complete"]


def test_panel_validation_and_storage(model):
    full = dde.sample("GAG", model=model, num_samples=4)
    reduced = dde.sample("GAG", model=model, num_samples=4, site="CA")
    assert reduced.xyz.shape == (4, 3, 3)
    np.testing.assert_array_equal(full.sites(), reduced.sites())
    for variants in ([], {}, {"": "GGG"}):
        with pytest.raises(ValueError, match="variant"):
            dde.run("idr_shift", model=model, sequence="GAG", variants=variants)
    assert len(model.calls) == 2
    with pytest.raises(ValueError, match="equal frame"):
        dde.score_affinity("CCO", [[[1]]], [[1, 1]], [[1]])
    with pytest.raises(ValueError, match="precomputed"):
        dde.run("dimensions", model=model, ca=full.sites())


def test_model_and_precomputed_agree(model):
    parent = dde.sample("GAG", model=model, num_samples=6, spread="idp", seed=12)
    other = dde.sample("GGA", model=model, num_samples=6, spread="idp", seed=13)
    computed = dde.run(
        "idr_shift", sequence="GAG", variants={"v": "GGA"}, model=model, num_samples=6, seed=12
    )
    saved = dde.run("idr_shift", parent=parent, variants={"v": other}, seed=12)
    assert computed["parent"] == saved["parent"]
    for key, value in saved["variants"]["v"].items():
        np.testing.assert_allclose(computed["variants"]["v"][key], value)


@pytest.mark.parametrize(
    ("spread", "labels"),
    [
        ("low,medium", (30, 34)),
        (("idp", "low"), (37, 41, 45, 30)),
        (("low", "low", "medium"), (30, 30, 34)),
        (["low", 30, "medium-high,high"], (30, 30, 37, 41)),
    ],
)
def test_combined_spreads(model, monkeypatch, spread, labels):
    original = model.sample

    def sample(target, **options):
        assert options["spread"] == spread
        options["spread"] = labels
        yield from original(target, **options)

    monkeypatch.setattr(model, "sample", sample)
    e = dde.sample("GGG", model=model, num_samples=2 * len(labels), spread=spread)
    np.testing.assert_array_equal(e.regimes, labels * 2)
    model.drop = {len(labels) - 1, 2 * len(labels) - 1}
    with pytest.raises(ValueError, match="Retained/attempted"):
        dde.sample(
            "GGG", model=model, num_samples=2 * len(labels), spread=spread, quality="geometry"
        )


def test_spread_parser_and_duplicate_prefix(model, monkeypatch):
    monkeypatch.setattr(
        sys.modules["opencomplex2"],
        "options",
        Record(parse_spread=lambda spec: (30, 30, 34)),
        raising=False,
    )
    with pytest.raises(ValueError, match="every spread"):
        dde.sample("GGG", model=model, num_samples=2, spread="mixture")
    assert not model.calls


def test_single_apo_after_filter_stops_before_probes(model):
    model.drop = {0, 1}
    with pytest.raises(ValueError, match="two retained apo"):
        dde.run("pockets", model=model, sequence="GGG", num_samples=3)
    assert len(model.calls) == 1


@pytest.mark.parametrize("n", [4, 5, 6])
def test_sampled_landscape_matches_regime_weighted_input(n, model):
    settings = requests()["landscape"]
    settings.update(resamples=5000, sigma=0.1, reference=[[0.1, 0.1], [0.3, 0.3]])
    result = dde.run("landscape", model=model, num_samples=n, **settings)
    ensemble = dde.sample(
        settings.pop("sequence"),
        model=model,
        num_samples=n,
        spread=("low_medium", "medium_high", "very_high"),
    )
    points = dde.project(ensemble.sites(), settings.pop("center"), settings.pop("components"))
    expected = dde.landscape(samples=points, regimes=ensemble.regimes, **settings)
    assert result == expected


def test_streamed_profiles_and_poses(model):
    model.drop = {0}
    for task in ("saxs_shift", "poses"):
        out = dde.run(task, model=model, num_samples=8, seed=0, **requests()[task])
        if task == "saxs_shift":
            xyz = [
                dde.sample(seq, model=model, num_samples=8, seed=i, quality="geometry").heavy()[1]
                for i, seq in enumerate(("GAG", "GGG"))
            ]
            expected = dde.pair_shift(*xyz)
        else:
            pool = dde.sample(
                "GAG",
                model=model,
                num_samples=8,
                seed=0,
                quality="geometry",
                ligand="CCO",
                spread=("static", "low"),
            )
            expected = dde.representatives(pool, count=2, seed=0)
        for key, value in expected.items():
            np.testing.assert_allclose(out[key], value, atol=1e-12)


def test_tiled_histogram_includes_cross_tile_pairs():
    from scipy.integrate import trapezoid
    from scipy.spatial.distance import pdist

    from ocdde.dimensions import _TILE

    xyz = np.random.default_rng(55).normal(size=(1, _TILE * 2 + 1, 3))
    expected = np.bincount(np.minimum(pdist(xyz[0]), 4).astype(int), minlength=5)
    np.testing.assert_allclose(dde.pair_distribution(xyz, bins=5), expected / trapezoid(expected))


def test_collect_copies_reused_sampler_buffer(model, monkeypatch):
    original = model.sample

    def reused(*args, **kwargs):
        shared = np.empty((12, 3), dtype=np.float32)
        for i, frame in enumerate(original(*args, **kwargs)):
            shared.fill(i)
            frame.coordinates = shared
            yield frame

    monkeypatch.setattr(model, "sample", reused)
    model.drop = {1}
    e = dde.sample("GGG", model=model, num_samples=4, quality="geometry")
    assert e.xyz.dtype == np.float32
    np.testing.assert_array_equal(e.xyz[:, 0, 0], [0, 2, 3])


def test_streamed_pose_requires_both_spreads(model):
    model.drop = {1, 3}
    with pytest.raises(ValueError, match="low=0/2"):
        dde.run("poses", model=model, sequence="GAG", ligand="CCO", num_samples=4)


def test_lazy_probes_keep_exact_channels(model):
    seq = "GGG"
    apo = dde.sample(
        seq, model=model, num_samples=4, spread="static", quality="probe", self_cond_iters=2
    )
    holos = [
        dde.sample(
            seq,
            model=model,
            num_samples=n,
            ligand=p,
            spread="static",
            seed=43 + k,
            quality="probe",
            self_cond_iters=2,
        )
        for k, (n, p) in enumerate(zip([3, 2, 1, 2], dde.pockets.PROBES, strict=True))
    ]
    expected = dde.probe_response(apo, holos)
    result = dde.run(
        "pockets", model=model, sequence=seq, num_samples=4, probe_samples=[3, 2, 1, 2]
    )
    np.testing.assert_allclose(expected["response"], result["response"])
    np.testing.assert_allclose(expected["packing"], result["packing"])
    for wrong_count in (holos[:3], holos * 2):
        with pytest.raises(ValueError, match="four probe"):
            dde.probe_response(apo, iter(wrong_count))
