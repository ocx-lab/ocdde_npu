"""Offline tests using synthetic coordinates and an in-memory sampler."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import ocdde as dde
from ocdde import _geometry as geometry
from ocdde import affinity
from ocdde.__main__ import main


def atom(chain, residue, name, element, index=1):
    return SimpleNamespace(
        chain_id=chain, res_id=index, res_name=residue, atom_name=name, element=element
    )


def frame(elements, gap):
    atoms = [atom("A", "GLY", "O", "O"), atom("A", "GLY", "OXT", "O")]
    atoms += [atom("B", "UNL", f"{e}{i}", e) for i, e in enumerate(elements)]
    xyz = [[0, 0, 0], [3.6, 0, 0]] + [
        [1.7 + geometry._RADII.get(e, 0) + gap, 0, 0] for e in elements
    ]
    return SimpleNamespace(atoms=tuple(atoms), coordinates=np.array(xyz))


class Sampler:
    def __init__(self):
        self.calls = []

    def sample(self, target, *, num_samples, seed, spread):
        protein, ligand = target
        self.calls.append((protein, ligand.smiles, num_samples, seed, spread))
        elements = geometry._parse_ligand(ligand.smiles).elements
        for i in range(num_samples):
            yield frame(elements, (len(elements) - 3) * 0.7 + i * 0.05)


@pytest.fixture
def backend(monkeypatch):
    model = Sampler()
    module = SimpleNamespace(
        Protein=str, Complex=tuple, Ligand=SimpleNamespace, load_model=Mock(return_value=model)
    )
    monkeypatch.setitem(sys.modules, "opencomplex2", module)
    return module, model


def test_series_uses_one_model_and_reproducible_independent_streams(backend):
    module, model = backend
    ligands = ["CCO", "CCCO", "CCCCO"]
    results = dde.predict_affinity("g", ligands, checkpoint="local.pt", device="cpu", num_samples=9)
    module.load_model.assert_called_once_with("local.pt", device="cpu", compile=False)
    assert [r.smiles for r in results] == ligands
    assert all((p, n, spread) == ("G", 9, "low") for p, _, n, _, spread in model.calls)
    assert len({call[3] for call in model.calls}) == len(ligands)
    reversed_results = dde.predict_affinity("G", ligands[::-1], model=model, num_samples=9)
    assert model.calls[3:][::-1] == model.calls[:3]
    assert [r.rank for r in results] == [r.rank for r in reversed_results[::-1]]
    assert results[0].relative_score > results[1].relative_score
    assert results[0].rank == 1
    assert sum(r.relative_score for r in results) == pytest.approx(0, abs=1e-14)


def test_single_ligand_has_no_artificial_ranking(backend):
    _, model = backend
    (result,) = dde.predict_affinity("G", "CCO", model=model, num_samples=1)
    assert result.relative_score is result.rank is None
    assert result.mean_matched_contact == pytest.approx(1)
    assert result.mean_clearance == pytest.approx(1)


def test_cli_json_and_cpu(backend, capsys):
    module, _ = backend
    main(
        [
            "--seq",
            "G",
            "--ligand",
            "CCO",
            "--ligand",
            "CCCO",
            "--device",
            "cpu",
            "--ckpt",
            "local.pt",
            "--num-samples",
            "6",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "relative_potency"
    assert [r["rank"] for r in report["results"]] == [1, 2]
    assert module.load_model.call_count == 1


@pytest.mark.parametrize(
    "ligands",
    [
        [],
        ["C", "C"],
        ["OCC", "CCO"],
        ["CCO.[Na+]", "CCO"],
        ["C.C"],
        ["*"],
        ["C", "invalid"],
        ["[Fe]"],
        ["[H][H]"],
        ["C name"],
    ],
)
def test_reject_bad_series_before_loading_weights(backend, ligands):
    module, _ = backend
    with pytest.raises(ValueError):
        dde.predict_affinity("G", ligands, checkpoint="local.pt")
    module.load_model.assert_not_called()


def test_invalid_requests():
    for settings in (
        {},
        {"model": object(), "checkpoint": "x"},
        {"model": object(), "seed": -1},
        {"model": object(), "num_samples": 0},
    ):
        with pytest.raises(ValueError):
            dde.predict_affinity("G", "CCO", **settings)
    with pytest.raises(ValueError, match="standard"):
        dde.predict_affinity("GGX", "C", model=object())


def test_chemical_matching_salts_and_clearance():
    # The ether oxygen is an acceptor facing a backbone acceptor. Its close
    # contact counts toward the residue profile but cannot be a matched pair.
    ligand = geometry._parse_ligand("[Na+].COC")
    sample = frame(ligand.elements, 0.25)
    sample.coordinates[2] = 0  # Excluded counter-ion
    obs = geometry._measure([sample], ligand, 1, 1)
    assert obs.matched[0] == pytest.approx(2 * np.exp(-0.25) / 3)
    assert obs.contacts[0, 0] == pytest.approx(np.exp(-0.25))
    assert obs.clearance[0] == pytest.approx(1 + 0.25 / 3.6)


def test_canonical_protein_donors_and_acceptors():
    assert geometry._protein_flags(atom("A", "PRO", "N", "N", 1)) == (True, False)
    assert geometry._protein_flags(atom("A", "PRO", "N", "N", 2)) == (False, False)
    assert geometry._protein_flags(atom("A", "HIS", "ND1", "N")) == (True, True)
    assert geometry._protein_flags(atom("A", "GLU", "OE2", "O")) == (False, True)


def test_incomplete_or_inconsistent_samples_fail_closed():
    ligand = geometry._parse_ligand("CO")
    good = frame("CO", 0.5)
    bad = frame("CO", 0.5)
    bad.coordinates[0, 0] = np.nan
    for frames in (
        [],
        [good],
        [good] * 3,
        [good, bad],
        [frame("OC", 0), good],
        [good, frame("OC", 0)],
    ):
        with pytest.raises(ValueError):
            geometry._measure(frames, ligand, 1, 2)


def test_strict_tertiles_and_four_state_score():
    # Each criterion has two zeroes and one one. Only 111 and 000 are visited.
    def constant(value):
        return geometry._Ensemble(np.full((4, 1), value), np.full(4, value), np.full(4, value))

    scores = affinity._score_series([constant(1), constant(0), constant(0)])
    kernel = np.array([[np.exp(-(i ^ j).bit_count()) for i in range(8)] for j in range(8)])
    smooth = 7 * np.eye(8) / 8 + kernel / kernel.sum(axis=0) / 8
    ref = (smooth[:, 7] + 2 * smooth[:, 0]) / 3
    expected = sum(smooth[i, 7] / ref[i] - 1 for i in (3, 5, 6, 7)) / 4
    np.testing.assert_allclose(scores, [expected, -expected / 2, -expected / 2])
    np.testing.assert_allclose(affinity._score_series([constant(0)] * 2), 0, atol=1e-14)


def test_dev_package_compatibility(monkeypatch):
    dev = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "opencomplex", None)
    monkeypatch.setitem(sys.modules, "opencomplex2", dev)
    assert affinity._sampler() is dev


def test_tied_tertiles_are_not_counted_as_high():
    # Identical contact and clearance values stay below the strict switches.
    # Only one bit can vary. Check the state assignment before smoothing.
    low = geometry._Ensemble(np.ones((3, 1)), np.zeros(3), np.ones(3))
    high = geometry._Ensemble(np.ones((3, 1)), np.ones(3), np.ones(3))
    scores = affinity._score_series([low, low, high])
    smooth = affinity._SMOOTH
    reference = (2 * smooth[:, 0] + smooth[:, 2]) / 3
    expected = np.mean((smooth[:, 2] / reference - 1)[[3, 5, 6, 7]])
    np.testing.assert_allclose(scores, [-expected / 2, -expected / 2, expected])


def test_single_cli_mode(backend, capsys):
    main(["--seq", "G", "--ligand", "CCO", "--ckpt", "local.pt", "--num-samples", "2"])
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "geometry_only"
    assert report["results"][0]["relative_score"] is None


def test_symmetric_occupancies_share_first_place():
    # One 000 frame each. The other frames are 011, 101 and 110.
    results = dde.score_affinity(
        ["CCO", "CCCO", "CCCCO"],
        contacts=[[[0.1], [0.1]], [[0.9], [0.1]], [[0.9], [0.1]]],
        matched=[[0.9, 0.1], [0.1, 0.1], [0.9, 0.1]],
        clearance=[[1.2, 0.9], [1.2, 0.9], [0.9, 0.9]],
    )
    np.testing.assert_allclose([r.relative_score for r in results], 0, atol=1e-14)
    assert [r.rank for r in results] == [1, 1, 1]
