"""Offline tests using synthetic coordinates and an in-memory sampler."""

import json
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from rdkit import Chem

import ocdde as dde
from ocdde import _geometry as geometry
from ocdde import affinity, sampling
from ocdde.__main__ import main
from ocdde.gfep import CUBE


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
    return SimpleNamespace(atoms=tuple(atoms), coordinates=np.array(xyz), spread=30)


class Sampler:
    sp_size = 1

    def __init__(self):
        self.calls = []

    def sample(self, target, *, num_samples, seed, spread):
        protein, ligand = target
        self.calls.append((protein.sequence, ligand.smiles, num_samples, seed, spread))
        elements = geometry._parse_ligand(ligand.smiles).elements
        for i in range(num_samples):
            yield frame(elements, (len(elements) - 3) * 0.7 + i * 0.05)


@pytest.fixture
def backend(sampler_api):
    model = Sampler()
    sampler_api.load_model = Mock(return_value=model)
    return sampler_api, model


def test_series_uses_one_model_and_reproducible_independent_streams(backend):
    module, model = backend
    ligands = ["CCO", "CCCO", "CCCCO"]
    results = dde.predict(
        "affinity", seq="g", ligands=ligands, checkpoint="local.pt", device="cpu", num_samples=9
    )["results"]
    module.load_model.assert_called_once_with("local.pt", device="cpu", compile=False)
    assert [r["smiles"] for r in results] == ligands
    assert all((p, n, spread) == ("G", 9, "low") for p, _, n, _, spread in model.calls)
    assert len({call[3] for call in model.calls}) == len(ligands)
    reversed_results = dde.predict(
        "affinity", seq="G", ligands=ligands[::-1], model=model, num_samples=9
    )["results"]
    assert model.calls[3:][::-1] == model.calls[:3]
    assert results == reversed_results[::-1]
    assert results[0]["relative_score"] > results[1]["relative_score"]
    assert results[0]["rank"] == 1
    assert sum(r["relative_score"] for r in results) == pytest.approx(0, abs=1e-14)


def test_single_ligand_has_no_artificial_ranking(backend):
    _, model = backend
    (result,) = dde.predict("affinity", seq="G", ligands="CCO", model=model, num_samples=1)[
        "results"
    ]
    assert result["relative_score"] is result["rank"] is None
    assert result["mean_matched_contact"] == pytest.approx(1)
    assert result["mean_clearance"] == pytest.approx(1)


def test_cli_json_and_cpu(backend, capsys):
    module, _ = backend
    main(
        [
            "predict",
            "affinity",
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
        dde.predict("affinity", seq="G", ligands=ligands, checkpoint="local.pt")
    module.load_model.assert_not_called()


@pytest.mark.parametrize("legacy", [True, False])
def test_mapped_ligands_use_chemical_identity(legacy, backend):
    module, _ = backend
    previous = Chem.GetUseLegacyStereoPerception()
    try:
        Chem.SetUseLegacyStereoPerception(legacy)
        achiral = "[CH3:1][C@H:2]([OH:3])[CH3:4]"
        mapped = "[CH3:5][C@H:4]([OH:2])[CH2:1][CH3:3]"
        for plain, tagged in [("CC(O)C", achiral), ("C[C@H](O)CC", mapped)]:
            with pytest.raises(ValueError, match="distinct parent"):
                dde.predict("affinity", seq="G", ligands=[plain, tagged])
            with pytest.raises(ValueError, match="distinct parent"):
                dde.analysis.score_affinity(
                    [plain, tagged], [[[0.1]], [[0.9]]], [[0.1], [0.9]], [[1], [1]]
                )
        module.load_model.assert_not_called()
        pair = [mapped, "C[C@@H](O)CC"]
        rows = dde.analysis.score_affinity(pair, [[[0.1]], [[0.9]]], [[0.1], [0.9]], [[1], [1]])
        assert [row.smiles for row in rows] == pair
    finally:
        Chem.SetUseLegacyStereoPerception(previous)


def test_invalid_requests(monkeypatch):
    monkeypatch.delenv("OCDDE_CHECKPOINT", raising=False)
    monkeypatch.delenv("OC2_CHECKPOINT", raising=False)
    for settings in (
        {"model": object(), "checkpoint": "x"},
        {"model": object(), "seed": -1},
        {"model": object(), "num_samples": 0},
    ):
        with pytest.raises(ValueError):
            dde.predict("affinity", seq="G", ligands="CCO", **settings)
    with pytest.raises(ValueError, match="standard"):
        dde.predict("affinity", seq="GGX", ligands="C", model=object())


def test_chemical_matching_salts_and_clearance():
    # The ether oxygen is an acceptor facing a backbone acceptor. Its close
    # contact counts toward the residue profile but cannot be a matched pair.
    ligand = geometry._parse_ligand("[Na+].COC")
    sample = frame(ligand.elements, 0.25)
    sample.coordinates[2] = 0  # Excluded counter-ion
    obs = geometry._measure([(sample.atoms, sample.coordinates, 30)], ligand, 1, 1)
    assert obs.matched[0] == pytest.approx(2 * np.exp(-0.25) / 3)
    assert obs.contacts[0, 0] == pytest.approx(np.exp(-0.25))
    assert obs.clearance[0] == pytest.approx(1 + 0.25 / 3.6)


def test_canonical_protein_donors_and_acceptors():
    assert geometry._protein_flags(atom("A", "PRO", "N", "N", 1)) == (True, False)
    assert geometry._protein_flags(atom("A", "PRO", "N", "N", 2)) == (False, False)
    assert geometry._protein_flags(atom("A", "HIS", "ND1", "N")) == (True, True)
    assert geometry._protein_flags(atom("A", "GLU", "OE2", "O")) == (False, True)


def test_incomplete_or_inconsistent_samples_fail_closed(backend):
    _, model = backend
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
        model.sample = Mock(return_value=iter(frames))
        with pytest.raises(ValueError):
            dde.predict("affinity", seq="G", ligands="CO", model=model, num_samples=2)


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


@pytest.mark.parametrize("missing", ["parse_spread", "Ligand", "Protein", "RNA"])
def test_incomplete_sampler_api_is_rejected(sampler_api, missing):
    if missing == "parse_spread":
        del sampler_api.parse_spread
    else:
        setattr(sampler_api, missing, SimpleNamespace)
    with pytest.raises(ImportError, match="pinned OpenComplex2-FlagOS"):
        sampling._sampler()


def test_pooled_contact_ties_are_invariant_to_ligand_order():
    # Both residues total 2.6. Different reduction orders used to split
    # the tie at the pocket cutoff and demote CN from rank 1 to rank 3.
    contacts = {
        "CC": [[1.0, 0.0], [0.0, 1.0]],
        "CO": [[1.0, 0.0], [0.3, 0.7]],
        "CN": [[0.0, 0.2], [0.3, 0.7]],
    }
    for ligands in permutations(contacts):
        rows = dde.analysis.score_affinity(
            ligands,
            [contacts[key] for key in ligands],
            matched=np.zeros((3, 2)),
            clearance=np.ones((3, 2)),
        )
        assert tuple(row.smiles for row in rows) == ligands
        assert [row.rank for row in rows] == [1, 1, 1]
        np.testing.assert_allclose([row.relative_score for row in rows], 0, atol=1e-14)


def test_pooled_contacts_ignore_memory_layout_and_frame_order():
    # Each residue has mean contact 0.5. Naive accumulation over the 1,000
    # frames of the second ligand can separate these means by dozens of ULPs.
    first = np.repeat([[1.0, 0.0], [0.0, 1.0]], 500, axis=0)
    second = np.repeat([[0.1, 0.9], [0.9, 0.1]], 500, axis=0)
    contacts = np.stack([first, second, np.full_like(first, 0.5)])
    for data in (
        contacts,
        np.asfortranarray(contacts),
        contacts.swapaxes(1, 2).copy().swapaxes(1, 2),
        contacts[:, np.random.default_rng(42).permutation(1000)],
    ):
        rows = dde.analysis.score_affinity(
            ["CC", "CO", "CN"], data, np.zeros((3, 1000)), np.ones((3, 1000))
        )
        assert [row.rank for row in rows] == [1, 1, 1]
        np.testing.assert_allclose([row.relative_score for row in rows], 0, atol=1e-14)


def test_pocket_cutoff_preserves_small_resolved_differences():
    rows = dde.analysis.score_affinity(
        ["CC", "CO", "CN"],
        contacts=[[[0.5]], [[0.5 + 1e-13]], [[0.5]]],
        matched=np.zeros((3, 1)),
        clearance=np.ones((3, 1)),
    )
    assert [row.rank for row in rows] == [2, 1, 2]


def test_full_affinity_scores_follow_ligands_across_panel_permutations():
    rng = np.random.default_rng(42)
    ligands = ["CC", "CO", "CN", "CCC", "CCN"]
    contacts = rng.random((5, 37, 9))
    matched, clearance = rng.random((2, 5, 37))
    original = dde.analysis.score_affinity(ligands, contacts, matched, clearance)
    order = [2, 3, 1, 4, 0]
    frames = rng.permutation(37)
    other = dde.analysis.score_affinity(
        [ligands[i] for i in order],
        np.asfortranarray(contacts[order][:, frames]),
        matched[order][:, frames],
        clearance[order][:, frames],
    )
    assert other == [original[i] for i in order]


def test_tied_tertiles_are_not_counted_as_high():
    # Identical contact and clearance values stay below the strict switches.
    # Only one bit can vary. Check the state assignment before smoothing.
    low = geometry._Ensemble(np.ones((3, 1)), np.zeros(3), np.ones(3))
    high = geometry._Ensemble(np.ones((3, 1)), np.ones(3), np.ones(3))
    scores = affinity._score_series([low, low, high])
    smooth = CUBE
    reference = (2 * smooth[:, 0] + smooth[:, 2]) / 3
    expected = np.mean((smooth[:, 2] / reference - 1)[[3, 5, 6, 7]])
    np.testing.assert_allclose(scores, [-expected / 2, -expected / 2, expected])


def test_single_cli_mode(backend, capsys):
    main(
        [
            "predict",
            "affinity",
            "--seq",
            "G",
            "--ligand",
            "CCO",
            "--ckpt",
            "local.pt",
            "--num-samples",
            "2",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "geometry_only"
    assert report["results"][0]["relative_score"] is None


def test_symmetric_occupancies_share_first_place():
    # One 000 frame each. The other frames are 011, 101 and 110.
    results = dde.analysis.score_affinity(
        ["CCO", "CCCO", "CCCCO"],
        contacts=[[[0.1], [0.1]], [[0.9], [0.1]], [[0.9], [0.1]]],
        matched=[[0.9, 0.1], [0.1, 0.1], [0.9, 0.1]],
        clearance=[[1.2, 0.9], [1.2, 0.9], [0.9, 0.9]],
    )
    np.testing.assert_allclose([r.relative_score for r in results], 0, atol=1e-14)
    assert [r.rank for r in results] == [1, 1, 1]
