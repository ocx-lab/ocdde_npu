"""Check the public OC2 contract across prediction and low-level sampling."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import ocdde as dde
from ocdde import _provenance, sampling
from ocdde.__main__ import main


@pytest.fixture
def chains(model, monkeypatch):
    seen = []
    sample = model.sample

    def capture(target, **options):
        polymer = target[0] if isinstance(target, tuple) else target
        seen.append((polymer.sequence, polymer.a3m, polymer.rna))
        return sample(target, **options)

    monkeypatch.setattr(model, "sample", capture)
    return seen


def test_minimal_injected_sampler(model):
    original = model.sample

    def minimal(target, *, num_samples, spread, seed):
        return original(target, num_samples=num_samples, spread=spread, seed=seed)

    model.sample = minimal
    assert dde.sample("GAG", model=model, num_samples=3).xyz.shape[0] == 3
    result = dde.DDE(model=model, num_samples=3).protein_ensemble("GAG")
    assert result["retained"] == 3
    row = result["clusters"][0]
    assert not row["replay_complete"] and row["sampling_options"] == {}
    # Never silently discard an explicit option for an incompatible model.
    with pytest.raises(TypeError, match="options"):
        dde.sample("GAG", model=model, num_samples=1, self_cond_iters=2)
    assert len(model.calls) == 2


@pytest.mark.parametrize("rna", [False, True])
@pytest.mark.parametrize("defect", ["substitution", "missing", "extra", "chain"])
def test_atom_labels_checked_before_filtering_and_site_selection(model, rna, defect):
    original = model.sample
    model.drop.add(0)

    def stale(*args, **kwargs):
        for i, frame in enumerate(original(*args, **kwargs)):
            if not i:
                # The first protein atom is not a CA and would be discarded.
                if defect == "substitution":
                    frame.atoms[0].res_name = "A" if rna else "ALA"
                elif defect == "missing":
                    frame.atoms = tuple(a for a in frame.atoms if a.res_id != 2)
                    frame.coordinates = frame.coordinates[: len(frame.atoms)]
                elif defect == "extra":
                    frame.atoms[0].res_id = 4
                else:
                    frame.atoms[0].chain_id = "C"
            yield frame

    model.sample = stale
    with pytest.raises(ValueError, match="requested sequence|Sampler chains"):
        dde.sample(
            "GAG",
            model=model,
            num_samples=2,
            rna=rna,
            site="C1'" if rna else "CA",
            quality="geometry",
        )


def test_missing_ligand_is_rejected_even_for_receptor_only_site_selection(model):
    original = model.sample
    model.sample = lambda target, **kw: original(target[0], **kw)
    with pytest.raises(ValueError, match="Sampler chains"):
        dde.sample("GAG", ligand="CO", model=model, num_samples=1, site="CA")


def test_integer_first_frame_preserves_fractional_motion(model):
    original = model.sample
    xyz = [[[0, 0, 0], [4, 0, 0], [x, 4, 0]] for x in (4, 4.75)]

    def mixed(*args, **kwargs):
        for frame, points in zip(original(*args, **kwargs), xyz, strict=True):
            frame.atoms = tuple(a for a in frame.atoms if a.atom_name == "CA")
            frame.coordinates = points
            yield frame

    model.sample = mixed
    ensemble = dde.sample("GGG", model=model, num_samples=2)
    assert ensemble.xyz.dtype.kind == "f"
    np.testing.assert_array_equal(ensemble.xyz, xyz)
    result = dde.DDE(model=model, num_samples=2).flexibility("GGG")
    expected = dde.analysis.aligned_rmsf(xyz, core="auto")
    assert result["mean_rmsf"] == pytest.approx(expected["mean_rmsf"])


def test_collect_widens_only_for_retained_frames(model):
    original = model.sample

    def mixed(*args, **kwargs):
        for i, frame in enumerate(original(*args, **kwargs)):
            dtype = np.float64 if i == 2 else np.float32
            frame.coordinates = np.full(frame.coordinates.shape, i + 2.0**-30, dtype=dtype)
            yield frame

    model.sample = mixed
    model.drop = {1}
    ensemble = dde.sample("GGG", model=model, num_samples=4, quality="geometry")
    assert ensemble.xyz.dtype == np.float64
    np.testing.assert_array_equal(ensemble.xyz[:, 0, 0], [2.0**-30, 2 + 2.0**-30, 3])
    model.drop = {2}
    ensemble = dde.sample("GGG", model=model, num_samples=4, quality="geometry")
    assert ensemble.xyz.dtype == np.float32


@pytest.mark.parametrize(
    "record,shadowed,expected",
    [
        ({"vcs": "git", "commit_id": "A" * 40}, False, "a" * 40),
        ({"vcs": "git", "commit_id": "b" * 64}, False, "b" * 64),
        ({"vcs": "git", "commit_id": "main"}, False, None),
        ({"vcs": "svn", "commit_id": "b" * 40}, False, None),
        ({"vcs": "git", "commit_id": "c" * 40}, True, None),
        (None, False, None),
    ],
)
def test_sampler_commit_records_only_the_imported_git_revision(
    model, monkeypatch, tmp_path, record, shadowed, expected
):
    module = tmp_path / "__init__.py"
    module.touch()
    monkeypatch.setattr(sys.modules["opencomplex2"], "__file__", str(module), raising=False)
    dist = Mock()
    dist.locate_file.return_value = tmp_path / "other.py" if shadowed else module
    dist.locate_file.return_value.touch()
    url = "https://example.invalid/source"
    dist.read_text.return_value = json.dumps({"url": url, "vcs_info": record}) if record else None
    monkeypatch.setattr(_provenance, "distribution", lambda name: dist)
    result = dde.DDE(model=model, num_samples=1).protein_ensemble("GAG")
    (row,) = result["clusters"]
    assert row["sampler_commit"] == expected
    assert url not in json.dumps(row) and str(tmp_path) not in json.dumps(row)


def test_alignment_override_and_reuse(model, chains):
    default = Path("first.a3m")
    engine = dde.DDE(model=model, num_samples=4, a3m=default)
    engine.affinity("GAG", ["CO", "CCO"])
    engine.flexibility("ACGU", a3m="rna.a3m")
    result = engine.docking("GAG", "CCO", count=1)
    assert result["complexes"][0]["uses_a3m"] is True
    assert str(default) not in json.dumps(result)
    dde.predict("protein_ensemble", model=model, seq="GAG", a3m="call.a3m", num_samples=3)
    dde.sample("GAG", model=model, num_samples=2)
    assert chains == [
        ("GAG", default, False),
        ("GAG", default, False),
        ("ACGU", "rna.a3m", True),
        ("GAG", default, False),
        ("GAG", "call.a3m", False),
        ("GAG", None, False),
    ]
    with pytest.raises(ValueError, match="head"):
        engine.affinity("GAG", ligand="CCO", method="head")


def test_panels_resolve_by_full_sequence(model, chains):
    engine = dde.DDE(model=model, num_samples=4, a3m={"GAG": "parent.a3m", "GGG": None})
    engine.stability("gag", ["A2G"])
    assert chains == [("GAG", "parent.a3m", False), ("GGG", None, False)]
    engine.contact_screening(["GGG", "GAG"], "CCO")
    assert chains[2:] == chains[:2][::-1]
    dde.predict(
        "stability",
        model=model,
        seq="GAG",
        variants=["GGG"],
        a3m={"GAG": "parent.a3m", "GGG": "variant.a3m"},
        num_samples=4,
    )
    assert chains[-1] == ("GGG", "variant.a3m", False)


@pytest.mark.parametrize("a3m", ["one.a3m", {"GAG": "one.a3m"}, {"GAG": "one.a3m", "GGG": ""}])
def test_incomplete_alignment_settings_fail_before_sampling(model, a3m):
    engine = dde.DDE(model=model, num_samples=4, a3m=a3m)
    with pytest.raises(ValueError, match="a3m"):
        engine.stability("GAG", ["A2G"])
    with pytest.raises(ValueError, match="a3m"):
        engine.conformational_response("GAG", "GGG")
    with pytest.raises(ValueError, match="a3m"):
        dde.predict("stability", model=model, seq="GAG", variants=["GGG"], a3m=a3m)
    assert not model.calls


@pytest.mark.parametrize("affinity", [False, True])
@pytest.mark.parametrize("size,master", [(2, True), (2, False), (None, False)])
def test_parallel_grid_rejected_before_collectives(model, size, master, affinity):
    model.sp_size = size
    model.is_master = master
    model.sample = Mock(side_effect=AssertionError("unexpected collective"))
    with pytest.raises(ValueError, match="sp_size=1"):
        if affinity:
            dde.predict("affinity", seq="GAG", ligand="CCO", model=model)
        else:
            dde.sample("GAG", model=model, num_samples=1)
    model.sample.assert_not_called()


def test_missing_grid_size_and_empty_worker_frame(model):
    wrapper = SimpleNamespace(sample=model.sample)
    with pytest.raises(ValueError, match="sp_size=1"):
        dde.sample("GAG", model=wrapper, num_samples=1)
    assert not model.calls
    model.sample = lambda *args, **kwargs: iter([None])
    with pytest.raises(ValueError, match="sp_size=1"):
        dde.predict("affinity", seq="GAG", ligand="CCO", model=model, num_samples=1)


def test_filter_uses_bounded_metrics_and_original_prediction_ids(model):
    from ocdde.sampling import _frames

    original = model.sample

    def sample(*args, **options):
        for i, frame in enumerate(original(*args, **options)):
            frame.metrics.valid_bonds_ratio = [float("inf"), 1.0, 1.1, 0.99][i]
            frame.metrics.solve_loss = [0, -float("inf"), 0, 0.0005][i]
            frame.sample_index = 100 + i
            frame.request_seed = 777
            yield frame

    model.sample = sample
    (last,) = _frames("GAG", model=model, num_samples=4, quality="geometry")
    assert last.metadata["sample_index"] == 103
    assert last.metadata["sample_seed"] == 777


@pytest.mark.parametrize(
    "indices, dropped",
    [([0, 0, 0], set()), ([0, 1, 0], {0}), ([4, 3, 4], {2}), ([1, 0, 1], {0, 1, 2})],
)
def test_duplicate_ids_rejected_before_quality_filter_and_screening(model, indices, dropped):
    original = model.sample
    model.drop = dropped

    def repeated(*args, **kwargs):
        for frame, index in zip(original(*args, **kwargs), indices, strict=True):
            frame.sample_index = index
            frame.request_seed = kwargs["seed"]
            yield frame

    model.sample = repeated
    with pytest.raises(ValueError, match="Duplicate sample identity"):
        dde.predict(
            "hit_screening",
            seq="GGG",
            ligands=["C"],
            model=model,
            num_samples=3,
            min_valid_frames=3,
        )


def test_identity_includes_reported_seed_and_is_local_to_one_draw(model):
    original = model.sample
    ids = [(42, 2), (42, 0), (43, 0), (42, 1)]

    def shuffled(*args, **kwargs):
        for frame, (seed, index) in zip(original(*args, **kwargs), ids, strict=True):
            frame.request_seed, frame.sample_index = seed, index
            yield frame

    model.sample = shuffled
    for _ in range(2):
        frames = sampling._frames("GAG", model=model, num_samples=4, seed=42)
        assert [(f.metadata["sample_seed"], f.metadata["sample_index"]) for f in frames] == ids

    ids[-1] = (43, 0)
    with pytest.raises(ValueError, match="request_seed=43, sample_index=0"):
        dde.sample("GAG", model=model, num_samples=4, seed=42)


@pytest.mark.parametrize("task", ["sample", "docking", "affinity"])
def test_spread_mismatch_fails_before_filtering(model, task):
    original = model.sample
    model.drop.add(0)

    def swapped(*args, **kwargs):
        for i, frame in enumerate(original(*args, **kwargs)):
            frame.spread = (30, 0)[i % 2] if task == "docking" else 0
            yield frame

    model.sample = swapped
    with pytest.raises(ValueError, match="Sample 0 returned spread"):
        if task == "sample":
            dde.sample("GAG", model=model, num_samples=2, quality="geometry")
        else:
            dde.DDE(model=model, num_samples=2).predict(task, seq="GAG", ligand="CO")


def test_spread_uses_reported_index_before_filtering(model):
    original = model.sample

    def shifted(*args, **kwargs):
        for i, frame in enumerate(original(*args, **kwargs)):
            frame.sample_index = i + 1
            frame.spread = (30, 0)[i % 2]
            yield frame

    model.sample = shifted
    frames = list(sampling._frames("GAG", model=model, num_samples=2, spread=("static", "low")))
    assert [f.metadata["sample_index"] for f in frames] == [1, 2]
    assert [f.spread for f in frames] == [30, 0]


@pytest.mark.parametrize("ligand", ["CCO CCN", "CCO\tCCN", "CCO\nCCN", "CCO\x00Cl", "C\u200bO", ""])
def test_low_level_smiles_validation_precedes_sampling(model, ligand):
    with pytest.raises(ValueError, match="SMILES"):
        dde.sample("GAG", model=model, num_samples=1, ligand=ligand)
    with pytest.raises(ValueError, match="SMILES|ligand"):
        dde.predict(
            "binding_response",
            model=model,
            seq="GAGGAG",
            variants=["GAGGGG"],
            ligand=ligand,
            pairs=[[1, 4], [2, 5], [3, 6]],
            num_samples=2,
        )
    assert not model.calls


def test_invalid_input_text_rejected_before_sampling(model):
    engine = dde.DDE(model=model)
    with pytest.raises(ValueError, match="residues"):
        engine.protein_ensemble("Aß")
    with pytest.raises(ValueError, match="ASCII"):
        engine.stability("GAG", ["A2ſ"])
    with pytest.raises(ValueError, match="SMILES"):
        engine.affinity("GAG", ligand="CO\x00extra")
    assert not model.calls


def test_both_checkpoint_variables_and_cli_paths(model, chains, monkeypatch, capsys, tmp_path):
    loader = Mock(return_value=model)
    monkeypatch.setattr(sys.modules["opencomplex2"], "load_model", loader)
    monkeypatch.delenv("OCDDE_CHECKPOINT", raising=False)
    monkeypatch.setenv("OC2_CHECKPOINT", "shared.pt")
    flags = ["--device", "cpu", "--num-samples", "3", "--a3m", "query.a3m"]
    main(["predict", "affinity", "--seq", "GAG", "--ligand", "CCO", *flags])
    assert json.loads(capsys.readouterr().out)["mode"] == "geometry_only"
    loader.assert_called_once_with(None, device="cpu", compile=False)
    monkeypatch.setenv("OCDDE_CHECKPOINT", "specific.pt")
    main(["predict", "flexibility", "--seq", "GAG", *flags])
    assert json.loads(capsys.readouterr().out)["site"] == "CA"
    loader.assert_called_with("specific.pt", device="cpu", compile=False)
    path = tmp_path / "request.json"
    path.write_text('{"seq": "GAG"}')
    main(["predict", "dimensions", str(path), "--ckpt", "explicit.pt", *flags])
    loader.assert_called_with(Path("explicit.pt"), device="cpu", compile=False)
    assert chains == [("GAG", Path("query.a3m"), False)] * 3
    path.write_text('{"seq":"GAG","a3m":"duplicate.a3m"}')
    with pytest.raises(SystemExit):
        main(["predict", "dimensions", str(path), *flags])
    assert "Supply a3m once" in capsys.readouterr().err
    assert loader.call_count == 3


def test_analysis_import_and_cli_leave_sampler_unloaded():
    import subprocess

    code = """
import sys
from ocdde import analysis
from ocdde.__main__ import main
assert len(analysis.TASKS) == 24
assert analysis.pose_recovery([[1.0]])["distinct_matches"] == 1
main(["analysis", "--list"])
for name in ("ocdde.prediction", "ocdde.sampling", "ocdde.parallel", "opencomplex2", "torch"):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


@pytest.mark.parametrize("task", ["affinity", "interaction_fingerprint", "docking"])
def test_all_workflows_require_spread_on_predictions(model, task):
    original = model.sample

    def incomplete(*args, **kwargs):
        for frame in original(*args, **kwargs):
            del frame.spread
            yield frame

    model.sample = incomplete
    with pytest.raises(ValueError, match="report its spread"):
        dde.predict(task, seq="GAG", ligand="CO", model=model, num_samples=2)


def test_coordinate_adapter_must_report_even_a_single_spread(model):
    original = model.sample

    def bare(*args, **kwargs):
        for frame in original(*args, **kwargs):
            yield SimpleNamespace(atoms=frame.atoms, coordinates=frame.coordinates)

    model.sample = bare
    with pytest.raises(ValueError, match="report its spread"):
        dde.predict("affinity", seq="GAG", ligand="CO", model=model, num_samples=1)
    with pytest.raises(ValueError, match="report its spread"):
        dde.sample("GAG", num_samples=2, spread=("low", "static"), model=model)


def test_missing_spread_raises_even_after_complete_frame(model):
    original = model.sample

    def partial(*args, **kwargs):
        frames = original(*args, **kwargs)
        yield next(frames)
        for frame in frames:
            yield SimpleNamespace(atoms=frame.atoms, coordinates=frame.coordinates)

    model.sample = partial
    for quality in (None, "geometry"):
        with pytest.raises(ValueError, match="report its spread"):
            dde.sample("GAG", model=model, num_samples=4, quality=quality)


@pytest.mark.parametrize(
    "key, value", [("chunk_size", 32), ("online_qkv", False), ("self_cond_iters", 5)]
)
def test_overridden_settings_fail_even_before_filtering(model, key, value):
    original = model.sample
    model.drop.add(0)

    def wrong_options(*args, **kwargs):
        for frame in original(*args, **kwargs):
            frame.sampling_options = vars(kwargs["options"]) | {key: value}
            yield frame

    model.sample = wrong_options
    engine = dde.DDE(model=model, chunk_size=16, online_qkv=True, num_samples=3)
    with pytest.raises(ValueError, match=f"Sample 0 reported {key}"):
        engine.hit_screening("GAG", ["CO", "CCO"])
    assert vars(model.calls[0][-1]) == {"chunk_size": 16, "online_qkv": True, "self_cond_iters": 2}


def test_execution_flags_apply_to_all_prediction_routes(model, monkeypatch, capsys):
    loader = Mock(return_value=model)
    monkeypatch.setattr(sys.modules["opencomplex2"], "load_model", loader)
    flags = [
        "--device",
        "cpu",
        "--ckpt",
        "test.pt",
        "--compile",
        "--chunk-size",
        "8",
        "--online-qkv",
        "--num-samples",
        "3",
    ]
    main(["predict", "affinity", "--seq", "GAG", "--ligand", "CO", "--include-metadata", *flags])
    info = json.loads(capsys.readouterr().out)["run_metadata"]
    assert info["compile"] is True
    assert info["requests"][0]["sampling_options"] == vars(model.calls[0][-1])
    assert loader.call_count == 1
    loader.assert_called_with(Path("test.pt"), device="cpu", compile=True)
    settings = {"chunk_size": 8, "online_qkv": True, "model": model, "num_samples": 3}
    dde.predict("dimensions", seq="GAG", **settings)
    dde.sample("GAG", **settings)
    assert len(model.calls) == 3
    assert all(call[-1].chunk_size == 8 and call[-1].online_qkv for call in model.calls)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 0},
        {"online_qkv": True},
        {"chunk_size": True},
        {"online_qkv": "yes"},
        {"compile": "false"},
    ],
)
def test_invalid_execution_settings_fail_without_sampling(model, kwargs):
    with pytest.raises(ValueError):
        dde.DDE(**kwargs)
    with pytest.raises(ValueError):
        dde.DDE(model=model, compile=False)
    assert not model.calls


def test_run_metadata_tracks_all_draws_and_preserves_task_outputs(model):
    engine = dde.DDE(model=model, a3m="/path/never-saved.a3m", num_samples=3)
    body = {"seq": "GAG", "ligands": ["CO", "CCO"]}
    baseline = engine.affinity(**body)
    out = engine.predict("affinity", include_metadata=True, **body)
    info = out.pop("run_metadata")
    assert out == baseline
    assert info["task"] == "affinity"
    assert len(info["ocdde"]["source_sha256"]) == 64
    assert info["compile"] is None
    assert "never-saved" not in json.dumps(info, allow_nan=False)
    assert [r["requested_seed"] for r in info["requests"]] == [c[2] for c in model.calls[:2]]
    for r in info["requests"]:
        assert r["sample_seed"] is None  # The injected sampler did not report it.
        assert r["uses_a3m"] and r["spread_schedule"] == [30]
        assert r["quality"] is None and r["attempted"] == r["retained"] == 3
    model.drop.add(0)
    out = engine.predict("protein_ensemble", include_metadata=True, seq="GAG")
    (request,) = out["run_metadata"]["requests"]
    assert request["attempted"] == 3 and request["retained"] == 2
    assert request["quality"] == "geometry"
    with pytest.raises(ValueError):
        engine.predict("protein_ensemble", include_metadata=True, seq="")
    assert engine._trace is None
    assert "run_metadata" not in engine.predict("affinity", **body)


def test_comparison_metadata_follows_input_positions_without_changing_draws(model):
    engine = dde.DDE(model=model, num_samples=3)
    ligands = ["CO", "CCO", "CCCO"]
    seeds = {}
    for panel in (ligands, ligands[::-1]):
        out = engine.predict(
            "ligand_comparison", seq="GAGGAG", ligands=panel, include_metadata=True
        )
        requests = out["run_metadata"]["requests"]
        assert [row["smiles"] for row in out["results"]] == panel
        assert [panel[r["input_index"]] for r in requests] == model.ligands[-3:]
        for r in requests:
            smiles = panel[r["input_index"]]
            assert r["requested_seed"] == seeds.setdefault(smiles, r["requested_seed"])
        assert all(text not in json.dumps(requests) for text in [*panel, "GAGGAG"])


def test_variant_indices_follow_mapping_insertion_order_without_exporting_names(model):
    variants = {"private-z": "A2G", "private-a": "G1A"}
    info = dde.predict(
        "stability",
        seq="GAGGAG",
        variants=variants,
        model=model,
        num_samples=4,
        include_metadata=True,
    )["run_metadata"]
    assert [(r["condition"], r["input_index"]) for r in info["requests"]] == [
        ("reference", 0),
        ("variant", 0),
        ("variant", 1),
    ]
    assert [call[0] for call in model.calls] == ["GAGGAG", "GGGGAG", "AAGGAG"]
    assert all(text not in json.dumps(info) for text in [*variants, "GAGGAG"])


def test_external_readout_does_not_claim_oc2_or_load_a_model():
    out = dde.predict(
        "affinity",
        include_metadata=True,
        seq="GAG",
        ligand="CO",
        method="head",
        affinity_head=lambda *args, **kwargs: [0.2] * kwargs["num_samples"],
    )
    info = out["run_metadata"]
    assert info["opencomplex2"] is None
    assert not info["requests"] and info["compile"] is None


def test_local_source_fingerprint_ignores_non_source_inputs(tmp_path):
    package = tmp_path / "ocdde"
    package.mkdir()
    module = package / "__init__.py"
    module.write_text("# synthetic\n")
    first = _provenance._source_digest("ocdde", module)
    assert len(first) == 64
    (package / "ignore.txt").write_text("private")
    assert _provenance._source_digest("ocdde", module) == first
    (package / "added.py").write_text("# changed\n")
    assert _provenance._source_digest("ocdde", module) != first
