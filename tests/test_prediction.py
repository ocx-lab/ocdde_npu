"""Public predictions need no saved coordinates, features, labels or weights here."""

import io
import json
import os
import sys
import weakref
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from rdkit import Chem

import ocdde as dde
from ocdde.__main__ import main
from ocdde._kincore import ADP, ATP, KinCoRe


@pytest.fixture
def kincore(tmp_path, monkeypatch):
    """Exercise a real child process and temporary PDB handoff with a tiny fixture."""
    script = tmp_path / "kinase_state.py"
    script.write_text(
        """import sys
from pathlib import Path
assert sys.argv[1:] == ["frame.pdb"]
lines = Path("frame.pdb").read_text().splitlines()
assert lines[-1] == "END" and len(lines) > 10
assert all(line.startswith("ATOM") and line[21] == "A" for line in lines[:-1])
assert all(len(line) == 80 and float(line[54:60]) == 1 for line in lines[:-1])
assert lines[1][12:16] == " CA "
with Path(__file__).with_name("calls").open("a") as f:
    print(Path.cwd(), file=f)
print("frame 0 A state Labels family F hmm F score 1 active DFGin BLAminus helix Saltbr-in x y Spine-out")
print("frame 0 A state Distances APE10_DFG4 4.0")
"""
    )
    (tmp_path / "HMMs").mkdir()
    (tmp_path / "hmmsearch").touch(mode=0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("OCDDE_KINCORE", str(tmp_path))
    monkeypatch.setenv("OCDDE_KINCORE_PYTHON", sys.executable)
    return script


def test_catalogue(capsys):
    main(["--list"])
    expected = {
        "affinity",
        "stability",
        "binding_response",
        "target_screening",
        "contact_screening",
        "hit_screening",
        "binding_modes",
        "pose_validation",
        "interaction_fingerprint",
        "ligand_response",
        "ligand_comparison",
        "cryptic_pockets",
        "protein_ensemble",
        "rna_ensemble",
        "docking",
        "pockets",
        "dimensions",
        "conformational_response",
        "flexibility",
        "kinase_conformation",
    }
    assert (
        {line.split()[0] for line in capsys.readouterr().out.splitlines()}
        == set(dde.TASKS)
        == expected
    )
    main(["analysis", "--list"])
    assert {line.split()[0] for line in capsys.readouterr().out.splitlines()} == set(
        dde.analysis.TASKS
    )
    assert set(dde.__all__) == {
        "DDE",
        "TASKS",
        "sample",
        "Ensemble",
        "analysis",
        "parallel_sampler",
        "predict",
    }
    assert not hasattr(dde, "run")
    assert not hasattr(dde, "predict_affinity")
    assert not hasattr(dde, "pose_recovery")
    with pytest.raises(ValueError, match="Unknown prediction"):
        dde.predict("go_effects")
    with pytest.raises(ValueError, match="Unknown prediction"):
        dde.predict("_draw", seq="GGG")


@pytest.mark.parametrize("argv", [["run", "--list"], ["--seq", "G", "--ligand", "CO"]])
def test_cli_requires_explicit_mode(argv, model):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert not model.calls


def test_load_once_and_predict(model, monkeypatch):
    monkeypatch.setenv("OCDDE_CHECKPOINT", "example.pt")
    loader = Mock(return_value=model)
    monkeypatch.setattr(sys.modules["opencomplex2"], "load_model", loader)
    engine = dde.DDE(device="cpu", num_samples=6)
    with pytest.raises(ValueError):
        engine.affinity("GAG", ["CCO", "OCC"])
    loader.assert_not_called()
    result = engine.affinity("GAG", ["CCO", "CCCO"])
    assert result["mode"] == "relative_potency"
    assert (
        result["results"]
        == dde.predict("affinity", seq="GAG", ligands=["CCO", "CCCO"], model=model, num_samples=6)[
            "results"
        ]
    )
    one = engine.affinity(seq="GAG", ligand="CCO")
    assert one["mode"] == "geometry_only" and one["results"][0]["rank"] is None
    assert engine.flexibility("GAG")["site"] == "CA"
    loader.assert_called_once_with("example.pt", device="cpu", compile=False)


@pytest.mark.parametrize(
    "invalid", [[], ["G1A", "AAG"], "T1A", "G0A", "G1A,G1T", "G9A", "GAG", "G3X", ["G3A", None]]
)
def test_invalid_panel_before_sampling(invalid, model):
    with pytest.raises(ValueError):
        dde.predict("stability", seq="GAG", variants=invalid, model=model)
    assert not model.calls


def test_panel_reuses_parent_and_order_invariance(model):
    variants = {"long": "GAAG", "sub": "A2G", "multi": "A2G,G3A"}
    engine = dde.DDE(model=model, num_samples=6)
    first = engine.stability("GAG", variants)["results"]
    assert [call[0] for call in model.calls] == ["GAG", "GAAG", "GGG", "GGA"]
    second = engine.stability("GAG", dict(reversed(variants.items())))["results"]
    assert [r["rank"] for r in first] == sorted(r["rank"] for r in first)
    for key in ("score", "rank"):
        assert {r["variant"]: r[key] for r in first} == {r["variant"]: r[key] for r in second}


def test_stability_substitutions_do_not_shift_repeats(model, monkeypatch):
    # Residues 3 and 6 are the only non-neighbour contact.
    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [3, 1, 0], [2, 1, 0]]) * 3.8
    sample = model.sample

    def fixed(target, **options):
        for frame in sample(target, **options):
            frame.atoms = tuple(a for a in frame.atoms if a.atom_name == "CA")
            frame.coordinates = xyz
            yield frame

    monkeypatch.setattr(model, "sample", fixed)
    engine = dde.DDE(model=model, num_samples=3)
    rows = engine.stability("GGGGGG", ["G1A", "G1A,G5A", "GGAGGG"])["results"]
    for row in rows:
        assert row["mean_reference_q"] == row["mean_variant_q"] == 1
        assert row["score"] == pytest.approx(0)


def test_binding_fixes_reference_sites(model):
    engine = dde.DDE(model=model, num_samples=6)
    auto = engine.binding_response("GAGGAGG", ["A2G", "A5G"], "CCO")
    assert auto["method"] == "reference_nearest_ca"
    assert len(np.unique(auto["pairs"])) == 6
    assert len(model.calls) == 3 and model.ligands == ["CCO"] * 3
    manual = engine.binding_response("GAGGAGG", ["A2G", "A5G"], "CCO", pairs=auto["pairs"])
    for row, other in zip(auto["results"], manual["results"], strict=True):
        assert row["score"] == pytest.approx(other["score"])
        np.testing.assert_allclose(row["shift"], other["shift"])
        np.testing.assert_allclose(row["thresholds"], auto["results"][0]["thresholds"])
    with pytest.raises(ValueError, match="matched"):
        engine.binding_response("GAGGAGG", ["GAAG"], "CCO")


@pytest.mark.parametrize("scenario", ["distant", "rare", "one_site", "outside_selection"])
def test_binding_requires_supported_pocket_before_variants(model, monkeypatch, scenario):
    sample = model.sample

    def displaced(target, **options):
        for i, frame in enumerate(sample(target, **options)):
            xyz = frame.coordinates
            # Leave only the counterion near the receptor in the distant case.
            xyz[-1] = 0
            if scenario == "distant" or (scenario == "rare" and i != 0):
                xyz[-4:-1, 0] += 200
            elif scenario == "one_site":
                xyz[4:-4, 0] += 200
            elif scenario == "outside_selection":
                xyz[:-4] = 8
                xyz[1:8:4] = 20
                xyz[0:8:4] = 0
            yield frame

    monkeypatch.setattr(model, "sample", displaced)
    expected = "the selected pocket" if scenario == "outside_selection" else "the receptor"
    with pytest.raises(ValueError, match=f"Insufficient reference ligand contact in {expected}"):
        dde.DDE(model=model, num_samples=4).binding_response("GAGGAGGA", ["A2G"], "CCO.[Na+]")
    assert len(model.calls) == 1


def test_binding_support_does_not_filter_occupancies(model, monkeypatch):
    sample = model.sample

    def partial_contact(target, **options):
        for i, frame in enumerate(sample(target, **options)):
            if i >= 2:
                frame.coordinates[-3:, 0] += 200
            yield frame

    monkeypatch.setattr(model, "sample", partial_contact)
    engine = dde.DDE(model=model, num_samples=4)
    auto = engine.binding_response("GAGGAGG", ["A2G"], "CCO")
    assert auto["pocket_support"] == dict(
        total_frames=4,
        contact_frames=2,
        contact_fraction=0.5,
        required_frames=2,
        min_residues=2,
        cutoff_angstrom=4.5,
    )
    manual = engine.binding_response("GAGGAGG", ["A2G"], "CCO", pairs=auto["pairs"])
    assert manual["pocket_support"] is None
    for key in ("thresholds", "reference_occupancy", "score"):
        np.testing.assert_allclose(auto["results"][0][key], manual["results"][0][key])


def test_screen_and_state(model, kincore):
    engine = dde.DDE(model=model, num_samples=2)
    states = engine.kinase_conformation("GAG")
    assert states["occupancies"]["DFGin-BLAminus"] == 1
    assert states["counts"]["unassigned"] == 0
    ranked = engine.target_screening({"a": "GAG", "b": "GGA"}, "CCO")
    assert set(r["target"] for r in ranked["results"]) == {"a", "b"}
    assert model.ligands == [None, "CCO", "CCO", ATP, ATP, ADP, ADP]
    assert all(r["score"] == pytest.approx(0) for r in ranked["results"])
    paths = kincore.with_name("calls").read_text().splitlines()
    assert len(paths) == 14 and not any(Path(p).exists() for p in paths)


@pytest.mark.parametrize("missing", ["Saltbr-none", "Spine-none"])
def test_screen_keeps_valid_frames_and_stops_on_shortfall(model, kincore, monkeypatch, missing):
    def labels(self, frames):
        for i, _ in enumerate(frames):
            salt, spine = "Saltbr-in", "Spine-out"
            if i == 0:
                if missing == "Saltbr-none":
                    salt = missing
                else:
                    spine = missing
            line = f"frame 0 A state Labels family F hmm F score 1 active DFGin BLAminus helix {salt} x y {spine}"
            yield line.split(), line + "\nframe 0 A state Distances APE10_DFG4 4.0"

    monkeypatch.setattr(KinCoRe, "labels", labels)
    engine = dde.DDE(model=model, num_samples=4)
    targets = {"one": "GAG", "two": "GGA"}
    result = engine.target_screening(targets, "CCO", min_valid_frames=3)
    assert len(model.calls) == 6
    for condition in ("inhibitor", "atp", "adp"):
        for target in targets:
            assert result["frame_counts"][condition][target] == dict(
                total=4, valid=3, skipped=1, with_distance=3
            )
    model.calls.clear()
    with pytest.raises(ValueError, match="inhibitor target 'one'.*3/4"):
        engine.target_screening(targets, "CCO", min_valid_frames=4)
    assert len(model.calls) == 1
    with pytest.raises(ValueError, match="0/1 valid"):
        dde.DDE(model=model, num_samples=1).target_screening(targets, "CCO")
    assert len(model.calls) == 2


def test_kincore_missing_or_incomplete(model, kincore, monkeypatch):
    monkeypatch.setenv("OCDDE_KINCORE", str(kincore.parent / "missing"))
    with pytest.raises(RuntimeError, match="KinCoRe"):
        dde.predict("kinase_conformation", seq="GAG", model=model)
    assert not model.calls
    monkeypatch.setenv("OCDDE_KINCORE", str(kincore))
    kincore.write_text("print('no assignments')")
    with pytest.raises(ValueError, match="assignment"):
        dde.predict("kinase_conformation", seq="GAG", model=model, num_samples=1)
    monkeypatch.setattr(KinCoRe, "labels", lambda *_: iter([(["x"] * 12 + ["None", "None"], "")]))
    assert KinCoRe().conformations([])["occupancies"]["unassigned"] == 1


def test_docking_reconstructs_original_complex(model):
    model.drop.add(0)
    engine = dde.DDE(model=model, num_samples=6)
    result = engine.docking("GAG", "CCO", count=2)
    assert result["retained"] == 5 and len(result["complexes"]) == 2
    pool = dde.sample(
        "GAG",
        model=model,
        ligand="CCO",
        num_samples=6,
        spread=("static", "low"),
        quality="geometry",
        seed=model.calls[0][2],
    )
    reps = dde.analysis.representatives(pool, count=2)
    for hit, idx, xyz in zip(result["complexes"], reps["indices"], reps["ligand_xyz"], strict=True):
        assert hit["index"] == idx
        lines = hit["pdb"].splitlines()
        assert sum(line.startswith("ATOM") for line in lines) == 12
        assert sum(line.startswith("CONECT") for line in lines) == 3
        mol = Chem.MolFromPDBBlock(hit["pdb"], sanitize=False, proximityBonding=False)
        assert mol.GetNumAtoms() == len(pool.atoms)
        np.testing.assert_allclose(mol.GetConformer().GetPositions()[-3:], xyz, atol=0.00051)


@pytest.mark.parametrize("smiles", ["CC=O", "CC(=O)[O-]", "c1ccccc1", "CC#N", "[O-]S(=O)(=O)[O-]"])
def test_docking_preserves_chemistry_and_coordinates(model, smiles):
    result = dde.DDE(model=model, num_samples=4).docking("GAG", smiles, count=2)
    reference = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    for hit in result["complexes"]:
        stream = io.BytesIO(hit["ligand_sdf"].encode())
        (ligand,) = Chem.ForwardSDMolSupplier(stream)
        assert Chem.MolToSmiles(ligand) == reference
        whole = Chem.MolFromPDBBlock(hit["pdb"], sanitize=False, proximityBonding=False)
        fragment = Chem.GetMolFrags(whole, asMols=True, sanitizeFrags=False)[-1]
        Chem.SanitizeMol(fragment)
        assert Chem.MolToSmiles(fragment) == reference
        np.testing.assert_allclose(
            ligand.GetConformer().GetPositions(),
            fragment.GetConformer().GetPositions(),
            atol=0.00055,
        )


def test_pockets_automatic(model):
    result = dde.predict("pockets", seq="GAG", model=model, num_samples=6)
    assert model.ligands == [None, *dde.pockets.PROBES]
    assert result["method"] == "mean_probe_contact"
    assert result["response"].shape == (3, 4, 2)
    assert result["by_probe"].shape == (3, 4)
    np.testing.assert_allclose(result["scores"], result["by_probe"].mean(1))
    assert np.all((result["scores"] >= 0) & (result["scores"] <= 1))


def test_previous_probe_released_before_next_draw(model, monkeypatch):
    engine = dde.DDE(model=model, num_samples=4)
    draw = engine._draw
    arrays = []

    def check_draw(seq, **options):
        assert all(ref() is None for ref in arrays)
        ensemble = draw(seq, **options)
        if options.get("ligand"):
            arrays.append(weakref.ref(ensemble.xyz))
        return ensemble

    monkeypatch.setattr(engine, "_draw", check_draw)
    engine.pockets("GAGGAG")
    assert len(arrays) == 4 and all(ref() is None for ref in arrays)


def test_dimensions_response_and_flexibility(model):
    engine = dde.DDE(model=model, num_samples=7)
    out = engine.dimensions("GAG", bins=10)
    pool = dde.sample("GAG", model=model, num_samples=7, seed=model.calls[0][2], spread="idp")
    assert out["mean_rg"] == pytest.approx(pool.weights @ dde.analysis.radii(pool.sites()))
    np.testing.assert_allclose(
        out["pr"], dde.analysis.pair_distribution(pool.sites(), weights=pool.weights, bins=10)
    )
    ab = engine.conformational_response("GAG", "GAAG")
    ba = engine.conformational_response("GAAG", "GAG")
    assert ab["matched_sites"] == 3
    assert ab["emd"] == pytest.approx(ba["emd"])
    assert ab["delta_rg"] == pytest.approx(-ba["delta_rg"])
    np.testing.assert_allclose(ab["delta_pr"], -ba["delta_pr"])
    assert engine.conformational_response("GAG", "TTTT")["emd"] is None
    assert engine.flexibility("ACGU")["site"] == "C1'"
    assert engine.flexibility("ACG", polymer="rna")["rmsf"].shape == (3,)


def test_cli_direct_and_json(model, monkeypatch, capsys):
    monkeypatch.setenv("OCDDE_CHECKPOINT", "example.pt")
    main(["predict", "stability", "--seq", "GAG", "--variant", "A2G", "--num-samples", "6"])
    direct = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"seq":"GAG","variants":["A2G"]}'))
    main(["predict", "stability", "-", "--num-samples", "6"])
    assert direct == json.loads(capsys.readouterr().out)
    main(["predict", "conformational_response", "--seq", "GAG", "--seq", "GGA"])
    assert json.loads(capsys.readouterr().out)["emd"] >= 0
    main(["predict", "affinity", "--seq", "GAG", "--ligand", "CCO", "--num-samples", "2"])
    assert json.loads(capsys.readouterr().out)["mode"] == "geometry_only"


@pytest.mark.parametrize(
    ("task", "kwargs", "count"),
    [
        ("flexibility", dict(seq="GAG"), 1),
        ("pockets", dict(seq="G"), 3),
        ("dimensions", dict(seq="GAG"), 2),
        ("conformational_response", dict(seq_a="G", seq_b="GAG"), 3),
        (
            "binding_response",
            dict(seq="GAGGAG", variants="A2G", ligand="CCO", pairs=[[1, 2], [2, 3], [4, 5]]),
            3,
        ),
        ("docking", dict(seq="GAG", ligand="CCO"), 1),
    ],
)
def test_early_validation(model, task, kwargs, count):
    with pytest.raises(ValueError):
        dde.predict(task, model=model, num_samples=count, **kwargs)
    assert not model.calls


def test_reversed_length_change_and_unequal_retention(model, monkeypatch):
    generate = model.sample

    def drop_one(target, **options):
        model.drop = {0} if len(target.sequence) == 6 else set()
        yield from generate(target, **options)

    monkeypatch.setattr(model, "sample", drop_one)
    engine = dde.DDE(model=model, num_samples=6)
    a, b = "AGCGCG", "GCGAG"
    first = engine.conformational_response(a, b)
    second = engine.conformational_response(b, a)
    assert first["emd_frames"] == 5
    assert first["emd"] == pytest.approx(second["emd"])
    assert first["delta_rg"] == pytest.approx(-second["delta_rg"])


def test_analysis_ignores_checkpoint(monkeypatch, capsys):
    monkeypatch.setenv("OCDDE_CHECKPOINT", "missing.pt")
    monkeypatch.setitem(sys.modules, "opencomplex2", None)
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"rmsd":[[0.4,2.5]]}'))
    main(["analysis", "poses", "-"])
    assert json.loads(capsys.readouterr().out)["distinct_matches"] == 1


def test_prediction_missing_checkpoint(monkeypatch, sampler_api):
    monkeypatch.delenv("OCDDE_CHECKPOINT", raising=False)
    sampler_api.load_model = Mock(side_effect=FileNotFoundError("missing weights"))
    with pytest.raises(FileNotFoundError, match="missing weights"):
        dde.predict("flexibility", seq="GAG", device="cpu")
    sampler_api.load_model.assert_called_once_with(None, device="cpu", compile=False)


@pytest.mark.parametrize("device", ["flagos", "flagos:0", "cpu"])
def test_sampler_compile_policy(model, monkeypatch, device):
    loader = Mock(return_value=model)
    monkeypatch.setattr(sys.modules["opencomplex2"], "load_model", loader)
    assert dde.DDE(checkpoint="example.pt", device=device).model is model
    loader.assert_called_once_with("example.pt", device=device, compile=False)


def test_default_device(model, monkeypatch, capsys):
    loader = Mock(return_value=model)
    monkeypatch.setattr(sys.modules["opencomplex2"], "load_model", loader)
    monkeypatch.setenv("OCDDE_CHECKPOINT", "example.pt")
    assert dde.DDE().device == "flagos"
    main(["predict", "flexibility", "--seq", "GAG", "--num-samples", "2"])
    loader.assert_called_once_with("example.pt", device="flagos", compile=False)
    assert json.loads(capsys.readouterr().out)["site"] == "CA"
    dde.predict("flexibility", seq="GAG", num_samples=2)
    loader.assert_called_with("example.pt", device="flagos", compile=False)


def test_device_diagnostics_do_not_break_json(model, monkeypatch, capsys):
    def load_model(*args, **kwargs):
        print("driver diagnostic")
        return model

    monkeypatch.setattr(sys.modules["opencomplex2"], "load_model", load_model)
    monkeypatch.setenv("OCDDE_CHECKPOINT", "example.pt")
    main(["predict", "flexibility", "--seq", "GAG", "--device", "flagos", "--num-samples", "2"])
    captured = capsys.readouterr()
    assert json.loads(captured.out)["site"] == "CA"
    assert "driver diagnostic" in captured.err


def test_flagos_rejects_unsupported_options_before_loading(sampler_api):
    sampler_api.load_model = Mock()
    with pytest.raises(ValueError, match="compile"):
        dde.DDE(device="flagos:0", compile=True)
    with pytest.raises(ValueError, match="online_qkv"):
        dde.DDE(online_qkv=True, chunk_size=8)
    sampler_api.load_model.assert_not_called()


def prediction_requests():
    seq = "GAGGAG"
    other = "GGGAGG"
    one = dict(seq=seq, ligand="CCO")
    series = dict(seq=seq, ligands=["CO", "CCO"])
    targets = dict(sequences=[seq, other], ligand="CCO")
    return {
        "affinity": series,
        "stability": dict(seq=seq, variants=["A2G"]),
        "binding_response": dict(**one, variants=["A2G"], pairs=[[1, 4], [2, 5], [3, 6]]),
        "target_screening": targets,
        "contact_screening": targets,
        "hit_screening": series,
        "binding_modes": one,
        "pose_validation": one,
        "interaction_fingerprint": one,
        "ligand_response": one,
        "ligand_comparison": series,
        "cryptic_pockets": dict(seq=seq),
        "protein_ensemble": dict(seq=seq),
        "rna_ensemble": dict(seq="ACGU"),
        "docking": one,
        "pockets": dict(seq=seq),
        "dimensions": dict(seq=seq),
        "conformational_response": dict(seq_a=seq, seq_b=other),
        "flexibility": dict(seq="ACGU", polymer="rna"),
        "kinase_conformation": dict(seq=seq),
    }


@pytest.mark.parametrize("task, inputs", prediction_requests().items())
def test_prediction_json(task, inputs, model, monkeypatch, capsys, kincore):
    assert set(prediction_requests()) == set(dde.TASKS)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(inputs)))
    main(["predict", task, "-", "--ckpt", "test.pt", "--num-samples", "4", "--include-metadata"])
    result = json.loads(capsys.readouterr().out)
    info = result.pop("run_metadata")
    assert result and info["task"] == task
    assert len(info["requests"]) == len(model.calls) > 0
    expected = {
        "affinity": [("ligand", 0), ("ligand", 1)],
        "stability": [("reference", 0), ("variant", 0)],
        "binding_response": [("reference", 0), ("variant", 0)],
        "target_screening": [(role, i) for role in ("inhibitor", "atp", "adp") for i in range(2)],
        "contact_screening": [("target", 0), ("target", 1)],
        "hit_screening": [("ligand", 0), ("ligand", 1)],
        "ligand_comparison": [("ligand", 1), ("ligand", 0)],
        "ligand_response": [("holo", 0), ("apo", 0)],
        "pockets": [("apo", 0), *(("probe", i) for i in range(4))],
        "conformational_response": [("seq_a", 0), ("seq_b", 1)],
    }
    default = "holo" if "ligand" in inputs else "sequence"
    assert [(r["condition"], r["input_index"]) for r in info["requests"]] == expected.get(
        task, [(default, 0)]
    )
    assert [r["requested_seed"] for r in info["requests"]] == [c[2] for c in model.calls]
    if task == "binding_response":
        assert model.calls[0][-1].self_cond_iters == 2
