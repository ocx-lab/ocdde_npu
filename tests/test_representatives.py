"""Reproduce the exported frame after quality filtering and rigid alignment."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem

from ocdde import DDE


def _check_replay(row, raw, seed, cycle):
    # Sample zero was discarded. The retained index cannot be used for predict().
    i = row["sample_index"]
    assert i == row["index"] + 1
    assert row["sample_seed"] == seed
    assert list(row["spread_schedule"]) == cycle
    assert row["spread"] == cycle[i % len(cycle)]
    assert row["sp_size"] == 1
    assert row["uses_a3m"] is False
    assert isinstance(row["sampler_version"], str)
    assert isinstance(row["sampling_options"], dict)
    alignment = row["alignment"]
    rotation = np.asarray(alignment["rotation"])
    assert np.linalg.det(rotation) == pytest.approx(1)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    expected = raw[i] @ rotation + alignment["translation"]
    exported = [
        [float(line[j : j + 8]) for j in (30, 38, 46)]
        for line in row["pdb"].splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    np.testing.assert_allclose(exported, expected, atol=0.00051, rtol=0)
    if "ligand_sdf" in row:
        molecule = Chem.MolFromMolBlock(row["ligand_sdf"])
        ligand = molecule.GetConformer().GetPositions()
        np.testing.assert_allclose(ligand, expected[-len(ligand) :], atol=0.000051, rtol=0)
    return expected


@pytest.mark.parametrize(
    "task,inputs,field,cycle",
    [
        ("protein_ensemble", {"seq": "GAGGAG"}, "clusters", [30]),
        ("rna_ensemble", {"seq": "ACGUAC"}, "clusters", [37]),
        ("docking", {"seq": "GGG", "ligand": "CCO"}, "complexes", [0, 30]),
        ("binding_modes", {"seq": "GGG", "ligand": "CCO"}, "modes", [0, 30]),
    ],
)
def test_representative_replay(model, task, inputs, field, cycle):
    model.drop.add(0)
    original = model.sample
    raw = []

    def sample(*args, **kwargs):
        for i, frame in enumerate(original(*args, **kwargs)):
            raw.append(frame.coordinates.copy())
            frame.sample_index = i
            frame.request_seed = kwargs["seed"]
            frame.spread = cycle[i % len(cycle)]
            yield frame

    model.sample = sample
    engine = DDE(model=model, num_samples=6, seed=7)
    result = engine.predict(task, **inputs)
    assert result["retained"] == 5
    assert result[field]
    for row in result[field]:
        _check_replay(row, raw, model.calls[0][2], cycle)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("ligand", [None, "CCO"])
def test_each_representative_owns_its_replay_settings(model, ligand):
    engine = DDE(model=model, num_samples=3)
    if ligand is None:
        rows = engine.protein_ensemble("GAG")["clusters"]
    else:
        rows = engine.docking("GAG", ligand)["complexes"]
    assert len(rows) >= 2
    rest = json.dumps(rows[1:])
    rows[0]["spread_schedule"][0] = -1
    rows[0]["sampling_options"]["self_cond_iters"] = 99
    assert json.dumps(rows[1:]) == rest


def test_cavity_replay_includes_local_alignment(model):
    # Residue seven moves independently of the cavity. This gives a local
    # alignment different from the chain-wide alignment for the closed state.
    shell = np.vstack((np.eye(3), -np.eye(3))) * 5
    opened = np.vstack((shell, [19, 0, 0], [6.5, 0, 0]))
    closed = np.vstack((shell, [20, 10, 5], [0.25, 0, 0]))
    raw = [opened, opened, np.roll(closed, 1, axis=1) + 4]
    model.drop.add(0)
    original = model.sample

    def sample(*args, **kwargs):
        for frame, xyz in zip(original(*args, **kwargs), raw, strict=True):
            sites = tuple(a for a in frame.atoms if a.atom_name == "CA")
            side = SimpleNamespace(
                chain_id="A", res_id=1, res_name="ALA", atom_name="CB", element="C"
            )
            frame.atoms = (*sites, side)
            frame.coordinates = xyz
            frame.spread = 30
            yield frame

    model.sample = sample
    result = DDE(model=model, num_samples=3).cryptic_pockets("AAAAAAA")
    (site,) = result["pockets"]
    assert site["residues"] == list(range(1, 7))
    for state in ("open", "closed"):
        aligned = _check_replay(site[state], raw, model.calls[0][2], [30])
        np.testing.assert_allclose(aligned[:6], shell, atol=1e-12)
