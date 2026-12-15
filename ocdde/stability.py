"""Native heavy-atom contacts for substitutions and length changes."""

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
from scipy.spatial import cKDTree

from ._ensemble import Ensemble
from .gfep import stability_shift

_RING = (("CD1", "CD2"), ("CE1", "CE2"))
_SWAPS = {
    "D": (("OD1", "OD2"),),
    "E": (("OE1", "OE2"),),
    "R": (("NH1", "NH2"),),
    "F": _RING,
    "Y": _RING,
}


def _index(ensemble):
    atoms, xyz = ensemble.heavy()
    table = {(a.res_id - 1, a.atom_name): j for j, a in enumerate(atoms)}
    if len(table) != len(atoms) or any(not 0 <= i < len(ensemble.sequence) for i, _ in table):
        raise ValueError("Inconsistent heavy-atom identifiers")
    # Symmetry resolution swaps atom positions in place. Keep caller arrays intact.
    return table, np.array(xyz, dtype=float, copy=True)


def _orientation(sequence, table, xyz, ca, match, *, reference=None):
    """Orient each symmetric group jointly against nearby reference Cα distances."""
    wt = np.asarray(list(match))
    aligned = list(match.values())
    profile = {}
    for i, j in match.items():
        if sequence[i] not in _SWAPS:
            continue
        pairs = [
            (table[j, a], table[j, b])
            for a, b in _SWAPS[sequence[i]]
            if (j, a) in table and (j, b) in table
        ]
        if not pairs:
            continue
        indices = np.asarray(pairs)
        if reference is None:
            target = np.linalg.norm(xyz[0, indices, None, :] - ca[0, aligned], axis=-1)
            total = np.zeros_like(target)
        else:
            target = reference[i][..., wt]
        valid = (target.min(axis=1) <= 12) & (wt != i)

        def error(d, target=target, valid=valid):
            return (((d - target) ** 2) * valid[:, None, :]).sum(axis=(1, 2, 3))

        # Bound temporary distances to a block of frames, even for large ensembles.
        for start in range(0, len(xyz), 64):
            block = xyz[start : start + 64]
            sites = ca[start : start + 64, aligned]
            distances = np.linalg.norm(
                block[:, indices, None, :] - sites[:, None, None, :, :], axis=-1
            )
            flip = error(distances[:, :, ::-1]) + 1e-12 < error(distances)
            for a, b in pairs:
                block[flip, a], block[flip, b] = block[flip, b], block[flip, a]
            if reference is None:
                distances[flip] = distances[flip, :, ::-1]
                total += distances.sum(axis=0)
        if reference is None:
            profile[i] = total / len(xyz)
    return profile


def _contacts(xyz, table):
    residue = np.array([i for i, _ in table])
    counts = Counter()
    for frame in xyz:
        pairs = cKDTree(frame).query_pairs(4.5, output_type="ndarray")
        a, b = pairs.T
        keep = (np.abs(residue[a] - residue[b]) >= 2) & (
            np.sum((frame[a] - frame[b]) ** 2, axis=1) < 4.5**2
        )
        counts.update(map(tuple, pairs[keep]))
    if not counts:
        raise ValueError("Reference has no non-adjacent native contacts")
    return np.asarray(list(counts)), (np.asarray(list(counts.values())) / len(xyz)) ** 2


def _fractions(xyz, pairs, weights, denom):
    out = np.empty(len(xyz))
    a, b = pairs.T
    for i, frame in enumerate(xyz):
        mask = np.sum((frame[a] - frame[b]) ** 2, axis=1) < 4.5**2
        out[i] = weights[mask].sum() / denom
    return out


@dataclass
class _NativeContacts:
    sequence: str
    source: dict
    profile: dict
    pairs: np.ndarray
    weights: np.ndarray
    fractions: np.ndarray


def _native_contacts(reference):
    seq = reference.sequence
    if len(reference.xyz) < 2:
        raise ValueError("Use at least two reference frames")
    source, x = _index(reference)
    ca = reference.sites().astype(float)
    same = {i: i for i in range(len(seq))}
    profile = _orientation(seq, source, x, ca, same)
    pairs, weights = _contacts(x, source)
    # Reorient the original samples against the mean distance profile.
    if profile:
        np.copyto(x, reference.heavy()[1])
    _orientation(seq, source, x, ca, same, reference=profile)
    wt = _fractions(x, pairs, weights, weights.sum())
    return _NativeContacts(seq, source, profile, pairs, weights, wt)


def _contact_mapping(native, sequence, dest):
    """Keep substitution positions fixed, even in a run of identical residues."""
    seq = native.sequence
    substitutions = len(seq) == len(sequence)
    if substitutions:
        conserved = {i: i for i, code in enumerate(seq) if code == sequence[i]}
    else:
        blocks = SequenceMatcher(None, seq, sequence, autojunk=False).get_matching_blocks()
        conserved = {i + k: j + k for i, j, n in blocks for k in range(n)}
        if not conserved:
            raise ValueError("Sequences have no matching residues")

    indices = np.full(len(native.source), -1, dtype=int)
    for (i, atom), index in native.source.items():
        if i in conserved:
            try:
                indices[index] = dest[conserved[i], atom]
            except KeyError as exc:
                raise ValueError("Missing heavy atom on an aligned residue") from exc
        elif substitutions and atom in ("N", "CA", "C", "O", "CB"):
            # A replacement can remove Cβ. More distant side-chain atoms are not
            # necessarily equivalent even when their names happen to match.
            indices[index] = dest.get((i, atom), -1)
    return conserved, indices


def _compare_contacts(native, variant):
    pairs, weights = native.pairs, native.weights
    dest, y = _index(variant)
    conserved, indices = _contact_mapping(native, variant.sequence, dest)
    _orientation(
        native.sequence, dest, y, variant.sites().astype(float), conserved, reference=native.profile
    )
    mapped = indices[pairs]
    keep = (mapped >= 0).all(axis=1)
    denominator = weights.sum() * max(1, len(variant.sequence) / len(native.sequence))
    other = _fractions(y, mapped[keep], weights[keep], denominator)
    return stability_shift(native.fractions, other)


def stability_from_ensembles(reference: Ensemble, variant: Ensemble):
    """Derive native-contact fractions from two protein ensembles and score their shift.

    The reference defines contact weights. Missing contacts retain their weight
    in the denominator. For precomputed fractions, use analysis.stability_shift.
    """
    return _compare_contacts(_native_contacts(reference), variant)
