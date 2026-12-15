"""Exercise installed OpenComplex2 public types without downloading a checkpoint."""

import inspect
import json
from dataclasses import asdict
from importlib.metadata import version
from types import SimpleNamespace
from unittest.mock import create_autospec

import numpy as np
import pytest

import ocdde as dde
from ocdde.sampling import _frames, _sampler

oc2 = pytest.importorskip("opencomplex2")


def test_installed_api():
    assert _sampler() is oc2
    assert oc2.parse_spread(("low,static", "medium-high", "idp")) == (30, 0, 37, 37, 41, 45)
    assert "parse_spread" in oc2.__all__
    assert isinstance(oc2.Model.sp_size, property)
    assert isinstance(oc2.Ligand.heavy_atom_names, property)
    assert oc2.Protein("GAG").residue_names == ("GLY", "ALA", "GLY")
    assert oc2.RNA("AGU").residue_names == ("A", "G", "U")
    if oc2.__version__ != "unknown":
        assert version("opencomplex2") == oc2.__version__
        assert oc2.__version__.split(".")[0] == "2"
    assert isinstance(oc2.Model.is_master, property)
    assert {"request_seed", "sample_index", "spread", "sp_size", "sampling_options"} <= set(
        oc2.Prediction.__annotations__
    )


@pytest.mark.parametrize(
    "sequence,ligand,rna",
    [("GAG", None, False), ("AGU", None, True), ("GAG", "CO", False)],
)
@pytest.mark.parametrize("self_cond_iters", [None, 2])
def test_sampler_target_and_replay_contract(sequence, ligand, rna, self_cond_iters, tmp_path):
    path = tmp_path / "input.a3m"
    path.write_text(f">query\n{sequence}\n")
    model = create_autospec(oc2.Model, instance=True)
    model.is_master = True
    model.sp_size = 1
    # The stub replaces only sampling. Use real chain, option, atom and metric types.
    # A wrapper can change the defaults even when the caller supplied no options.
    effective = oc2.InferenceOptions(self_cond_iters=2, chunk_size=8)
    chain = (oc2.RNA if rna else oc2.Protein)(sequence, a3m=path)
    atoms = tuple(
        oc2.Atom("A", i, name, "C1'" if rna else "CA", "C", False)
        for i, name in enumerate(chain.residue_names, 1)
    )
    if ligand:
        atoms += (oc2.Atom("B", 1, "UNL", "C", "C", True), oc2.Atom("B", 1, "UNL", "O", "O", True))
    model.sample.return_value = iter(
        [
            SimpleNamespace(
                atoms=atoms,
                coordinates=np.zeros((len(atoms), 3), dtype=np.float32),
                spread=30,
                sp_size=1,
                sample_index=0,
                request_seed=123,
                sampling_options=effective,
                metrics=oc2.Metrics(0.0, 1.0, "C", None),
            )
        ]
    )
    (frame,) = _frames(
        sequence,
        model=model,
        ligand=ligand,
        rna=rna,
        a3m=path,
        num_samples=1,
        seed=123,
        self_cond_iters=self_cond_iters,
        quality="geometry",
    )
    target = model.sample.call_args.args[0]
    assert target == (oc2.Complex([chain, oc2.Ligand(smiles=ligand)]) if ligand else chain)
    kwargs = {} if self_cond_iters is None else {"options": oc2.InferenceOptions(self_cond_iters=2)}
    model.sample.assert_called_once_with(target, seed=123, num_samples=1, spread="low", **kwargs)
    row = frame.metadata
    assert row["uses_a3m"] and str(path) not in json.dumps(row)
    assert row["sampling_options"] == asdict(effective)
    assert row["sampling_options_source"] == "prediction"
    assert row["replay_complete"] is True
    assert row["sampler_version"] == oc2.__version__
    inspect.signature(oc2.Model.predict).bind(
        model,
        target,
        seed=row["sample_seed"],
        sample_index=row["sample_index"],
        spread=row["spread_schedule"],
        options=oc2.InferenceOptions(**row["sampling_options"]),
    )


@pytest.mark.parametrize("source", ["request", "unknown"])
def test_unreported_wrapper_options_are_never_inferred(source):
    class Wrapped:
        sp_size = 1

        def sample(self, target, *, num_samples, seed, spread, **kwargs):
            yield SimpleNamespace(
                atoms=(oc2.Atom("A", 1, "GLY", "CA", "C", False),),
                coordinates=np.zeros((1, 3)),
                request_seed=seed,
                sample_index=0,
                sp_size=1,
                spread=30,
            )

    (frame,) = _frames(
        "G", model=Wrapped(), num_samples=1, self_cond_iters=2 if source == "request" else None
    )
    row = frame.metadata
    assert row["replay_complete"] is False
    assert row["sampling_options_source"] == source
    if source == "request":
        assert row["sampling_options"] == asdict(oc2.InferenceOptions(self_cond_iters=2))
    else:
        assert row["sampling_options"] == {}


def test_affinity_constructs_real_complex(tmp_path):
    path = tmp_path / "receptor.a3m"
    model = create_autospec(oc2.Model, instance=True)
    model.is_master = True
    model.sp_size = 1
    model.sample.return_value = [
        SimpleNamespace(
            atoms=(
                oc2.Atom("A", 1, "GLY", "O", "O", False),
                oc2.Atom("B", 1, "UNL", "C", "C", True),
            ),
            coordinates=np.array([[0, 0, 0], [3.5, 0, 0]], dtype=np.float32),
            spread=30,
        )
    ]
    result = dde.DDE(model=model, num_samples=1).affinity("G", ligand="C", a3m=path)
    assert result["mode"] == "geometry_only"
    assert model.sample.call_args.args[0] == oc2.Complex(
        [oc2.Protein("G", a3m=path), oc2.Ligand(smiles="C")]
    )


def test_installed_sampler_round_trip(tmp_path, monkeypatch):
    """Keep the real request, feature, solver, Prediction and replay paths."""
    import os
    from pathlib import Path

    import torch
    from opencomplex2 import model as runtime

    if os.getenv("OCDDE_TEST_INSTALLED"):
        for module in (dde, oc2):
            assert (
                not Path(module.__file__)
                .resolve()
                .is_relative_to(Path(__file__).resolve().parents[1])
            )

    # The only substitutes live below the public sampler API. Never download weights.
    def tiny_network():
        return torch.nn.Linear(4, 3)

    def geometry(network, features, *, spread, options):
        assert not network.training
        assert options.chunk_size == 8 and options.online_qkv
        n = features["n_tokens"]
        output = torch.rand(n, n, 134, 4)
        output[..., :3] -= 0.5
        output[..., 3] = 0.5 + 0.2 * output[..., 3]
        return output.flatten(-2)

    checkpoint = tmp_path / "small.pt"
    with torch.random.fork_rng(devices=[]):
        torch.save(tiny_network().state_dict(), checkpoint)
    monkeypatch.setattr(runtime, "OC2Denoiser", tiny_network)
    monkeypatch.setattr(runtime, "sample_geometry", geometry)
    a3m = tmp_path / "input.a3m"
    a3m.write_text(">query\nGAG\n")
    monkeypatch.delenv("OCDDE_CHECKPOINT", raising=False)
    monkeypatch.setenv("OC2_CHECKPOINT", str(checkpoint))
    engine = dde.DDE(device="cpu", num_samples=1, a3m=a3m, chunk_size=8, online_qkv=True)
    smiles = "NCC#N"
    result = engine.predict("affinity", seq="GAG", ligand=smiles, include_metadata=True)
    assert np.isfinite(result["results"][0]["mean_clearance"])
    info = result["run_metadata"]
    assert info["opencomplex2"]["source_sha256"]
    assert info["ocdde"]["source_sha256"]
    assert str(tmp_path) not in json.dumps(info, allow_nan=False)
    (request,) = info["requests"]
    assert request["retained"] == 1 and request["uses_a3m"]
    assert request["sampling_options_source"] == "prediction"
    frames = list(
        _frames(
            "GAG",
            model=engine.model,
            ligand=smiles,
            a3m=a3m,
            seed=7,
            num_samples=2,
            spread=("static", "low"),
            chunk_size=8,
            online_qkv=True,
            self_cond_iters=2,
        )
    )
    frame = frames[1]
    row = frame.metadata
    assert row["replay_complete"] is True
    assert row["sample_index"] == 1 and row["spread"] == 30
    ligand = oc2.Ligand(smiles=smiles)
    names = tuple(a.atom_name for a in frame.atoms if a.chain_id == "B")
    assert names == ("N", "C", "C1", "N1")
    assert names == ligand.heavy_atom_names
    replay = engine.model.predict(
        oc2.Complex([oc2.Protein("GAG", a3m=a3m), ligand]),
        seed=row["sample_seed"],
        sample_index=row["sample_index"],
        spread=row["spread_schedule"],
        options=oc2.InferenceOptions(**row["sampling_options"]),
    )
    assert isinstance(replay, oc2.Prediction)
    assert replay.atoms == frame.atoms
    np.testing.assert_array_equal(replay.coordinates, frame.xyz)

    # A cached Prediction can have valid options and the correct ligand but
    # belong to a different receptor of exactly the same length.
    cached = SimpleNamespace(sp_size=1, sample=lambda *args, **kwargs: [replay])
    with pytest.raises(ValueError, match="requested sequence"):
        dde.predict("affinity", model=cached, seq="GGG", ligand=smiles, num_samples=1)
    with pytest.raises(ValueError, match="chains"):
        dde.sample("GAG", model=cached, num_samples=1, site="CA")


@pytest.mark.parametrize("task", ["affinity", "docking", "interaction_fingerprint"])
def test_same_element_ligand_reordering_is_rejected(task):
    class Swapped:
        sp_size = 1

        def sample(self, target, *, num_samples, spread, **kwargs):
            atoms = tuple(
                oc2.Atom("A", i, name, "CA", "C", False)
                for i, name in enumerate(target.chains[0].residue_names, 1)
            )
            atoms += tuple(
                oc2.Atom("B", 1, "UNL", name, name[0], True) for name in ("N1", "C", "C1", "N")
            )
            for i in range(num_samples):
                yield SimpleNamespace(
                    atoms=atoms,
                    coordinates=np.zeros((len(atoms), 3)),
                    spread=oc2.parse_spread(spread)[i % len(oc2.parse_spread(spread))],
                    metrics=oc2.Metrics(0.0, 1.0, "C", None),
                )

    with pytest.raises(ValueError, match="atom names"):
        dde.predict(task, seq="GAG", ligand="NCC#N", model=Swapped(), num_samples=2)


@pytest.mark.parametrize("as_mapping", [False, True])
def test_wrapper_mixed_settings_do_not_claim_one_configuration(as_mapping):
    class Wrapper:
        sp_size = 1

        def sample(self, target, *, num_samples, spread, seed, options):
            # Some wrappers update the same dictionary as they yield frames.
            reported = asdict(options)
            for i in range(num_samples):
                reported["self_cond_iters"] = 2 + i
                yield SimpleNamespace(
                    atoms=(
                        oc2.Atom("A", 1, "GLY", "O", "O", False),
                        oc2.Atom("B", 1, "UNL", "C", "C", True),
                    ),
                    coordinates=np.array([[0, 0, 0], [3.5, 0, 0]]),
                    spread=30,
                    request_seed=100 + i,
                    sampling_options=reported if as_mapping else oc2.InferenceOptions(**reported),
                )

    result = dde.predict(
        "affinity",
        model=Wrapper(),
        num_samples=2,
        seq="G",
        ligand="C",
        chunk_size=8,
        include_metadata=True,
    )
    (request,) = result["run_metadata"]["requests"]
    assert request["sample_seed"] is None
    assert request["sampling_options"] is None
    assert request["sampling_options_source"] == "mixed"


def test_mapping_replay_requires_complete_valid_public_options():
    effective = oc2.InferenceOptions(chunk_size=8, self_cond_iters=2)
    reported = asdict(effective)

    class Wrapper:
        sp_size = 1

        def sample(self, target, *, seed, **kwargs):
            yield SimpleNamespace(
                atoms=(oc2.Atom("A", 1, "GLY", "CA", "C", False),),
                coordinates=np.zeros((1, 3)),
                spread=30,
                sp_size=1,
                sample_index=0,
                request_seed=seed,
                sampling_options=reported,
            )

    def metadata():
        (frame,) = _frames("G", model=Wrapper(), num_samples=1, chunk_size=8)
        return frame.metadata

    row = metadata()
    assert row["replay_complete"] and row["sampling_options_source"] == "prediction"
    assert oc2.InferenceOptions(**row["sampling_options"]) == effective
    reported["self_cond_iters"] = 0
    with pytest.raises(ValueError, match="self_cond_iters"):
        metadata()
    assert row["sampling_options"] == asdict(effective)
    reported.pop("self_cond_iters")
    for extra in ({}, {"self_cond_iters": 2, "checkpoint": "/never-record-this"}):
        reported.update(extra)
        row = metadata()
        assert not row["replay_complete"]
        assert row["sampling_options_source"] == "unknown"
        assert row["sampling_options"] == {}
