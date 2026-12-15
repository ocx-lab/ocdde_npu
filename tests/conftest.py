"""Small synthetic sampler shared by prediction and compatibility tests."""

import sys
from types import SimpleNamespace as Record

import numpy as np
import pytest

from ocdde._geometry import _parse_ligand


def _atom(index, name, *, chain="A", element="C"):
    return Record(
        chain_id=chain,
        res_id=index,
        res_name="GLY" if chain == "A" else "UNL",
        atom_name=name,
        element=element,
    )


class Model:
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
        for i in range(1, len(sequence) + 1):
            if polymer.rna:
                atoms.append(_atom(i, "C1'"))
            else:
                atoms += [
                    _atom(i, "N", element="N"),
                    _atom(i, "CA"),
                    _atom(i, "C"),
                    _atom(i, "O", element="O"),
                ]
        if ligand:
            atoms.extend(
                _atom(1, f"{e}{i}", chain="B", element=e)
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
def model(monkeypatch):
    instance = Model()
    api = Record(
        Protein=lambda sequence: Record(sequence=sequence, rna=False),
        RNA=lambda sequence: Record(sequence=sequence, rna=True),
        Ligand=Record,
        Complex=tuple,
        InferenceOptions=Record,
        load_model=lambda *args, **kwargs: instance,
    )
    monkeypatch.setitem(sys.modules, "opencomplex2", api)
    return instance
