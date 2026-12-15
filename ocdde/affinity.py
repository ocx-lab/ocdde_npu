"""Relative affinity ranking for a series of ligands on one protein.

Copyright 2026 The OpenComplex Team. Licensed under Apache-2.0.
Adapted for in-memory sampling and ligand typing from the input graph.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from math import fsum

import numpy as np

from ._geometry import _Ensemble, _parse_ligand
from ._validation import finite
from .gfep import descending_ranks, relative_shift


@dataclass(frozen=True)
class Prediction:
    """One ligand. A relative score and rank require at least two analogues."""

    smiles: str
    mean_matched_contact: float
    mean_clearance: float
    relative_score: float | None = None
    rank: int | None = None


def _pocket_contacts(ensembles: Sequence[_Ensemble]) -> np.ndarray:
    """Keep ties at the pooled cutoff independent of frame order and array strides."""
    frames, residues = ensembles[0].contacts.shape
    total = frames * len(ensembles)
    # Sum all contributions before rounding each residue's mean. Iterating
    # over column views avoids stacking the full panel of contact matrices.
    profile = np.empty(residues)
    for i in range(residues):
        column = chain.from_iterable(e.contacts[:, i] for e in ensembles)
        profile[i] = fsum(column) / total
    # A BLAS dot product can also change reduction order with the layout.
    values = (fsum(row * profile) for e in ensembles for row in e.contacts)
    return np.fromiter(values, dtype=float, count=total).reshape(len(ensembles), frames)


def _score_series(ensembles: Sequence[_Ensemble]) -> np.ndarray:
    """Equal-size ensembles share a pocket profile, cutoffs and reference."""
    pocket = _pocket_contacts(ensembles)
    matched = np.stack([e.matched for e in ensembles])
    clearance = np.stack([e.clearance for e in ensembles])

    states = np.zeros(pocket.shape, dtype=np.int8)
    for bit, values in ((4, pocket), (2, matched), (1, clearance)):
        states += bit * (values > np.quantile(values, 2 / 3))
    counts = np.stack([np.bincount(row, minlength=8) for row in states])
    # Equal frame counts give every ligand the same weight. Pool integers
    # and use the same eight-state calculation for every row in the panel.
    pooled = counts.sum(axis=0)
    shifts = np.stack([relative_shift(pooled, row) for row in counts])
    return shifts[:, [3, 5, 6, 7]].mean(axis=1)


def _series(ligands):
    if isinstance(ligands, str):
        ligands = [ligands]
    if not isinstance(ligands, Sequence) or not ligands:
        raise ValueError("Supply at least one ligand SMILES")
    parsed = [_parse_ligand(s) for s in ligands]
    if len({lig.parent for lig in parsed}) != len(parsed):
        raise ValueError("Each ligand must have a distinct parent molecule")
    return parsed


def score_affinity(ligands, contacts, matched, clearance) -> list[Prediction]:
    """Score precomputed contact profiles in ligand, frame and residue order."""
    parsed = _series(ligands)
    contacts = finite(contacts, 3, "contacts")
    matched = finite(matched, 2, "matched")
    clearance = finite(clearance, 2, "clearance")
    if (
        contacts.shape[0] != len(parsed)
        or contacts.shape[:2] != matched.shape
        or matched.shape != clearance.shape
    ):
        raise ValueError("Supply equal frame and residue counts for all ligands")
    if any(x.min() < 0 or x.max() > 1 for x in (contacts, matched)) or clearance.min() < 0:
        raise ValueError("Contacts must lie in [0, 1] and clearance must be nonnegative")
    ensembles = [_Ensemble(*x) for x in zip(contacts, matched, clearance, strict=True)]
    return _predictions(parsed, ensembles)


def _predictions(parsed, ensembles):
    scores = _score_series(ensembles) if len(parsed) > 1 else None
    ranks = descending_ranks(scores, method="min") if scores is not None else None
    return [
        Prediction(
            smiles=ligand.smiles,
            mean_matched_contact=fsum(ensemble.matched) / len(ensemble.matched),
            mean_clearance=fsum(ensemble.clearance) / len(ensemble.clearance),
            relative_score=None if scores is None else float(scores[i]),
            rank=None if ranks is None else int(ranks[i]),
        )
        for i, (ligand, ensemble) in enumerate(zip(parsed, ensembles, strict=True))
    ]
