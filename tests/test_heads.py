"""Optional trained readouts never fall back to untrained scores."""

import json
import sys

import numpy as np
import pytest

import ocdde as dde
from ocdde.__main__ import main


def test_no_model_or_unknown_method_before_sampling(model, monkeypatch):
    engine = dde.DDE(model=model)
    monkeypatch.delenv("OCDDE_MAPPER", raising=False)
    for method in ("head", "other"):
        with pytest.raises(ValueError):
            engine.affinity("GAG", "CCO", method=method)
    for method in ("mapper", "other"):
        with pytest.raises(ValueError):
            engine.pockets("GAG", method=method)
    with pytest.raises(ValueError, match="16"):
        dde.DDE(model=model, mapper=dict(coefficients=[1] * 17, intercept=0)).pockets(
            "GAG", method="mapper"
        )
    monkeypatch.setenv("OCDDE_FPOCKET", "missing-executable")
    with pytest.raises(RuntimeError, match="fpocket"):
        dde.predict(
            "pockets",
            seq="GAG",
            model=model,
            method="mapper",
            mapper=dict(coefficients=[0] * 16, intercept=0),
        )
    assert not model.calls


def test_head_averages_without_loading_a_second_sampler():
    seeds = []

    def predict(seq, ligand, *, num_samples, seed):
        assert seq == "GAG"
        seeds.append(seed)
        return np.arange(num_samples) + len(ligand)

    engine = dde.DDE(affinity_head=predict)
    result = engine.affinity("GAG", ["CCO", "CCCO"], method="head")
    assert result["num_samples"] == 10
    assert [r["score"] for r in result["results"]] == [7.5, 8.5]
    assert [r["rank"] for r in result["results"]] == [2, 1]
    assert engine.affinity("GAG", ligand="OCC", method="head")["results"][0]["rank"] is None
    assert seeds[0] == seeds[2] != seeds[1]
    for values in ([1], [np.nan] * 10):

        def bad_head(*args, values=values, **kwargs):
            return values

        with pytest.raises(ValueError):
            dde.predict("affinity", seq="GAG", ligand="CCO", method="head", affinity_head=bad_head)


def test_mapper_invokes_fpocket_and_scores(model, tmp_path, monkeypatch, capsys):
    tool = tmp_path / "fpocket"
    tool.write_text(
        f"#!{sys.executable}\n"
        + """from pathlib import Path
import sys
assert sys.argv[1:]==['-f','frame.pdb']
lines=Path('frame.pdb').read_text().splitlines()
out=Path('frame_out/pockets')
out.mkdir(parents=True)
(out/'pocket1_vert.pqr').write_text(lines[0]+'\\n'+lines[7]+'\\n')
"""
    )
    tool.chmod(0o700)
    weights = dict(coefficients=np.arange(16).tolist(), intercept=-5)
    path = tmp_path / "params.json"
    path.write_text(json.dumps(weights))
    monkeypatch.setenv("OCDDE_MAPPER", str(path))
    monkeypatch.setenv("OCDDE_FPOCKET", str(tool))
    monkeypatch.setenv("OCDDE_CHECKPOINT", "test.pt")
    main(["predict", "pockets", "--seq", "GAG", "--method", "mapper", "--num-samples", "3"])
    result = json.loads(capsys.readouterr().out)
    assert result["method"] == "mapper" and result["apo_frames"] == 3
    assert model.ligands == [None, *dde.pockets.PROBES]
    features = np.array(result["features"])
    assert features.shape == (3, 16)
    np.testing.assert_allclose(result["scores"], dde.analysis.pocket_scores(features, **weights))
    np.testing.assert_allclose(
        features[:, :8],
        dde.analysis.pocket_features(result["response"], result["packing"], np.zeros((3, 3)))[
            :, :8
        ],
    )
    assert np.any(features[:, 8:] > 0)
    tool.write_text("#!/bin/sh\nexit 0\n")
    with pytest.raises(RuntimeError, match="cavities"):
        dde.DDE(model=model, num_samples=3).pockets("GAG", method="mapper")


def test_mapper_filters_invalid_solver_and_reports_all_counts(model, monkeypatch):
    sample = model.sample

    def mixed(target, **options):
        for i, frame in enumerate(sample(target, **options)):
            frame.metrics.solve_loss = [0, 0.9, 1, 2.5, -1, np.nan, 0, 0][i]
            frame.metrics.valid_bonds_ratio = 0.99 if i == 6 else 1.1 if i == 7 else 1
            yield frame

    monkeypatch.setattr(model, "sample", mixed)
    monkeypatch.setattr("ocdde._heads.shutil.which", lambda _: sys.executable)
    monkeypatch.setattr("ocdde._heads._centers", lambda apo, exe: [[] for _ in apo.xyz])
    engine = dde.DDE(model=model, num_samples=8, mapper=dict(coefficients=[1] * 16, intercept=0))
    out = engine.predict("pockets", seq="GAG", method="mapper", include_metadata=True)
    assert [(r["condition"], r["input_index"]) for r in out["run_metadata"]["requests"]] == [
        ("apo", 0),
        *(("probe", i) for i in range(4)),
    ]
    assert out["frame_counts"] == {
        key: dict(attempted=8, retained=2, dropped=6) for key in ("apo", *dde.pockets.PROBES)
    }
    assert out["apo_frames"] == 2 and out["probe_frames"] == [2] * 4

    def rejected(target, **options):
        for frame in sample(target, **options):
            frame.metrics.solve_loss = 2.5
            yield frame

    model.calls.clear()
    monkeypatch.setattr(model, "sample", rejected)
    with pytest.raises(ValueError, match="retained 0"):
        engine.pockets("GAG", method="mapper")
    assert len(model.calls) == 1
    assert engine.pockets("GAG")["probe_frames"] == [8] * 4
