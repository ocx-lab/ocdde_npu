"""Small synthetic sampler shared by prediction tests."""

import sys
from dataclasses import dataclass
from types import SimpleNamespace as Record

import numpy as np
import pytest
from rdkit import Chem

from ocdde._geometry import _parse_ligand


def _atom(index, name, residue, *, chain="A", element="C"):
    return Record(
        chain_id=chain,
        res_id=index,
        res_name=residue,
        atom_name=name,
        element=element,
    )


@dataclass(frozen=True)
class Options:
    chunk_size: int | None = None
    online_qkv: bool = False
    self_cond_iters: int = 5


@dataclass(frozen=True)
class Protein:
    sequence: str
    a3m: object = None
    rna = False

    @property
    def residue_names(self):
        atoms = Chem.MolFromSequence(self.sequence).GetAtoms()
        return tuple(
            a.GetPDBResidueInfo().GetResidueName()
            for a in atoms
            if a.GetPDBResidueInfo().GetName().strip() == "CA"
        )


class RNA(Protein):
    rna = True

    @property
    def residue_names(self):
        return tuple(self.sequence)


class Ligand(Record):
    @property
    def heavy_atom_names(self):
        elements = _parse_ligand(self.smiles).elements
        return tuple(f"{e}{i}" for i, e in enumerate(elements))


def parse_spread(spec):
    codes = {
        "static": 0,
        "low": 30,
        "low_medium": 32,
        "medium": 34,
        "medium_high": 37,
        "high": 41,
        "very_high": 45,
    }
    cycle = []
    for item in spec if isinstance(spec, (list, tuple)) else (spec,):
        for label in str(item).split(","):
            if label == "idp":
                cycle.extend((37, 41, 45))
            else:
                cycle.append(int(label) if label.isdigit() else codes[label.replace("-", "_")])
    return tuple(cycle)


class Model:
    sp_size = 1

    def __init__(self):
        self.calls = []
        self.drop = set()
        self.ligands = []

    def sample(self, target, *, num_samples, spread, seed, options=None):
        polymer, ligand = target if isinstance(target, tuple) else (target, None)
        self.ligands.append(ligand.smiles if ligand else None)
        sequence = polymer.sequence
        self.calls.append((sequence, spread, seed, options))
        atoms = []
        for i, residue in enumerate(polymer.residue_names, 1):
            if polymer.rna:
                atoms.append(_atom(i, "C1'", residue))
            else:
                atoms += [
                    _atom(i, "N", residue, element="N"),
                    _atom(i, "CA", residue),
                    _atom(i, "C", residue),
                    _atom(i, "O", residue, element="O"),
                ]
        if ligand:
            atoms.extend(
                _atom(1, f"{e}{i}", "UNL", chain="B", element=e)
                for i, e in enumerate(_parse_ligand(ligand.smiles).elements)
            )
        regimes = (
            (37, 41, 45) if spread == "idp" else spread if isinstance(spread, tuple) else (spread,)
        )
        rng = np.random.default_rng(seed)
        for i in range(num_samples):
            yield Record(
                atoms=tuple(atoms),
                coordinates=rng.normal(size=(len(atoms), 3)),
                spread=regimes[i % len(regimes)],
                metrics=Record(valid_bonds_ratio=0.5 if i in self.drop else 1.0, solve_loss=0.0),
            )


@pytest.fixture
def sampler_api(monkeypatch):
    api = Record(
        Protein=Protein,
        RNA=RNA,
        Ligand=Ligand,
        parse_spread=parse_spread,
        Complex=tuple,
        InferenceOptions=Options,
    )
    monkeypatch.setitem(sys.modules, "opencomplex2", api)
    return api


@pytest.fixture
def model(sampler_api):
    instance = Model()
    sampler_api.load_model = lambda *args, **kwargs: instance
    return instance
