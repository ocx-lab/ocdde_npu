"""Ensemble contact consistency for one-to-many protein or ligand panels."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from ._ensemble import _NoRetainedFrames
from ._geometry import _atom_rows
from ._validation import positive
from .gfep import descending_ranks

_CUTOFF = 4.0


def _overlap(patterns):
    n = sum(patterns.values())
    if n < 2:
        raise ValueError("Contact consistency requires at least two frames")
    # Count repeated patterns once. Empty/empty contributes zero, even for duplicates.
    total = sum(k * (k - 1) // 2 for pattern, k in patterns.items() if pattern)
    for (a, na), (b, nb) in combinations(patterns.items(), 2):
        common = len(a & b)
        if common:
            total += na * nb * common / (len(a) + len(b) - common)
    return dict(
        score=total / (n * (n - 1) // 2),
        retained=n,
        contact_frames=n - patterns[frozenset()],
        mean_contacts=sum(len(p) * k for p, k in patterns.items()) / n,
    )


def contact_consistency(contacts):
    """Mean pairwise Jaccard overlap of atom-pair sets, including empty frames."""
    patterns = Counter()
    for frame in contacts:
        pairs = np.asarray(frame)
        if pairs.shape == (0,):
            pairs = np.empty((0, 2), dtype=int)
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or pairs.dtype.kind not in "iu"
            or np.any(pairs < 0)
        ):
            raise ValueError("Use a list of nonnegative integer atom pairs per frame")
        patterns[frozenset(map(tuple, pairs))] += 1
    return _overlap(patterns)


def _patterns(frames, length, ligand):
    protein = None
    for atoms, xyz, _ in frames:
        if protein is None:
            protein, _, parent = _atom_rows(atoms, ligand, length)
        pairs = cKDTree(xyz[protein]).sparse_distance_matrix(
            cKDTree(xyz[parent]), _CUTOFF, output_type="ndarray"
        )
        # Sparse indices preserve atom identity across poses without an alignment.
        pairs = pairs[pairs["v"] < _CUTOFF]
        yield frozenset((pairs["i"] * len(parent) + pairs["j"]).tolist())


def screen(draw, panel, *, attempts, min_valid_frames):
    if not 2 <= positive(min_valid_frames, "min_valid_frames") <= attempts:
        raise ValueError("Require 2 <= min_valid_frames <= num_samples")
    results, excluded = [], []
    for i, (name, seq, ligand) in enumerate(panel):
        frames = draw(
            seq,
            input_index=i,
            condition="target" if name is not None else "ligand",
            ligand=ligand.smiles,
            stream=True,
            spread="low",
            quality="geometry",
            self_cond_iters=2,
        )
        try:
            patterns = Counter(_patterns(frames, len(seq), ligand))
        except _NoRetainedFrames:
            patterns = Counter()
        label = dict(smiles=ligand.smiles)
        if name is not None:
            label["target"] = name
        n = sum(patterns.values())
        if n < min_valid_frames:
            excluded.append(dict(**label, retained=n))
        else:
            results.append(dict(**label, **_overlap(patterns)))
    if results:
        ranks = descending_ranks([r["score"] for r in results], method="average")
        for result, rank in zip(results, ranks, strict=True):
            result["rank"] = float(rank)
        results.sort(key=lambda r: r["rank"])
    return dict(
        method="contact_consistency",
        cutoff_angstrom=_CUTOFF,
        attempted_per_pair=attempts,
        min_valid_frames=min_valid_frames,
        results=results,
        excluded=excluded,
    )
