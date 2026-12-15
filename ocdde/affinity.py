"""Relative affinity ranking for a series of ligands on one protein.

Copyright 2026 The OpenComplex Team. Licensed under Apache-2.0.
Adapted for in-memory sampling and ligand typing from the input graph.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._geometry import _Ensemble, _measure, _parse_ligand
from .gfep import CUBE as _SMOOTH
from .gfep import descending_ranks
from .sampling import (
    DEFAULT_DEVICE,
    _load_model,
    _sampler,
    finite,
    normalize_sequence,
    positive,
    stream_seed,
    validate_seed,
)


@dataclass(frozen=True)
class Prediction:
    """One ligand. A relative score and rank require at least two analogues."""

    smiles: str
    mean_matched_contact: float
    mean_clearance: float
    relative_score: float | None = None
    rank: int | None = None


def _score_series(ensembles: Sequence[_Ensemble]) -> np.ndarray:
    """Equal-size ensembles share a pocket profile, cutoffs and reference."""
    # Reduce one ligand at a time instead of copying every contact matrix.
    profile = sum(e.contacts.sum(axis=0, dtype=float) for e in ensembles)
    profile /= sum(len(e.contacts) for e in ensembles)
    pocket = np.stack([e.contacts @ profile for e in ensembles])
    matched = np.stack([e.matched for e in ensembles])
    clearance = np.stack([e.clearance for e in ensembles])

    states = np.zeros(pocket.shape, dtype=np.int8)
    for bit, values in ((4, pocket), (2, matched), (1, clearance)):
        states += bit * (values > np.quantile(values, 2 / 3))
    counts = np.stack([np.bincount(row, minlength=8) for row in states])
    probabilities = counts / states.shape[1]
    reference = _SMOOTH @ probabilities.mean(axis=0)
    shifts = (probabilities @ _SMOOTH.T) / reference - 1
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


def predict_affinity(
    sequence: str,
    ligands: str | Sequence[str],
    *,
    checkpoint: str | Path | None = None,
    model=None,
    num_samples: int = 1000,
    seed: int = 42,
    device: str = DEFAULT_DEVICE,
) -> list[Prediction]:
    """Sample one protein with each ligand and return results in input order.

    Pass either a local checkpoint or an already loaded sampler model. For two
    or more related SMILES, higher relative_score predicts greater potency
    within this series. A single SMILES yields geometry summaries only.
    """
    if (checkpoint is None) == (model is None):
        raise ValueError("Supply exactly one of checkpoint or model")
    positive(num_samples, "num_samples")
    validate_seed(seed)
    sequence = normalize_sequence(sequence)
    parsed = _series(ligands)

    if model is None:
        model = _load_model(checkpoint, device)
    return _sample_series(sequence, parsed, model, num_samples, seed)


def _sample_series(sequence, parsed, model, num_samples, seed):
    ocsampler = _sampler()
    protein = ocsampler.Protein(sequence)
    ensembles = []
    for ligand in parsed:
        target = ocsampler.Complex([protein, ocsampler.Ligand(smiles=ligand.smiles)])
        frames = model.sample(
            target, num_samples=num_samples, seed=stream_seed(seed, ligand.parent), spread="low"
        )
        ensembles.append(_measure(frames, ligand, len(sequence), num_samples))
    return _predictions(parsed, ensembles)


def _predictions(parsed, ensembles):
    scores = _score_series(ensembles) if len(parsed) > 1 else None
    ranks = descending_ranks(scores, method="min") if scores is not None else None
    return [
        Prediction(
            smiles=ligand.smiles,
            mean_matched_contact=float(ensemble.matched.mean()),
            mean_clearance=float(ensemble.clearance.mean()),
            relative_score=None if scores is None else float(scores[i]),
            rank=None if ranks is None else int(ranks[i]),
        )
        for i, (ligand, ensemble) in enumerate(zip(parsed, ensembles, strict=True))
    ]
