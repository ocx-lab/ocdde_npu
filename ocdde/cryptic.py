"""Exploratory local cavity changes in ligand-free protein ensembles."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from .structure import align
from .surface import _free_volume, protein_radii, residue_sasa

_PROBE = 1.4
_RADIUS = 6.0
_BLOCKED = 0.9


def _centers(points, min_radius):
    """Empty sphere centers inside their defining heavy-atom tetrahedra."""
    try:
        mesh = Delaunay(points)
    except QhullError:
        # Coplanar and coincident points cannot enclose a 3D cavity.
        return np.empty((0, 3))
    valid = np.isfinite(mesh.transform).all(axis=(1, 2))
    inverse = mesh.transform[valid, :3]
    origins = mesh.transform[valid, 3]
    edges = points[mesh.simplices[valid, :3]] - origins[:, None]
    # The circumcenter displacement d solves edge · d = |edge|² / 2.
    delta = np.einsum("nij,ni->nj", inverse, np.sum(edges**2, axis=2) / 2)
    bary = np.einsum("nij,nj->ni", inverse, delta)
    enclosed = (bary.min(axis=1) >= -1e-8) & (bary.sum(axis=1) <= 1 + 1e-8)
    radius = np.linalg.norm(delta, axis=1)
    return (origins + delta)[enclosed & (radius <= _RADIUS) & (radius >= min_radius)]


@dataclass
class _Site:
    center: np.ndarray
    residues: frozenset
    rows: np.ndarray
    reference: np.ndarray
    clearance: float

    def fit(self, xyz):
        return align(xyz[None, self.rows], self.reference, mobile=xyz[None])[0]


def _seeds(xyz, rows, radii, residue_ids, ca):
    points = xyz[rows]
    tree = cKDTree(points)
    for center in _centers(points, radii.min() + _PROBE):
        near = tree.query_ball_point(center, _RADIUS)
        residues = frozenset(residue_ids[near].tolist())
        if len(residues) < 4:
            continue
        gap = float(np.min(np.linalg.norm(points[near] - center, axis=1) - radii[near]))
        if gap >= _PROBE:
            local = ca[np.asarray(sorted(residues)) - 1]
            yield _Site(center.copy(), residues, local, xyz[local], gap)


def _candidates(atoms, ca, n, read, rows, radii, limit):
    residue_ids = np.array([atoms[i].res_id for i in rows])
    if np.any((residue_ids < 1) | (residue_ids > len(ca))):
        raise ValueError("Protein residue numbering does not match the input sequence")
    candidates = []
    for index in range(n):
        for site in _seeds(read(index), rows, radii, residue_ids, ca):
            if len(candidates) == limit and site.clearance <= candidates[-1].clearance:
                continue
            # Merge overlapping residue neighborhoods across mobile domains.
            matches = []
            for i, other in enumerate(candidates):
                a, b = site.residues, other.residues
                if 2 * len(a & b) >= len(a | b):
                    matches.append(i)
            if matches and site.clearance <= candidates[matches[0]].clearance:
                continue
            for i in reversed(matches):
                del candidates[i]
            candidates.append(site)
            candidates.sort(key=lambda s: -s.clearance)
            del candidates[limit:]
    return candidates


def _pockets(atoms, ca, n, read, export, count):
    rows, radii = protein_radii(atoms)
    sites = _candidates(atoms, ca, n, read, rows, radii, max(12, count * 4))
    clearance = np.empty((len(sites), n))
    volume = np.empty_like(clearance)
    if sites:
        for i in range(n):
            xyz = read(i)
            for j, site in enumerate(sites):
                points = site.fit(xyz)[rows]
                clearance[j, i] = np.min(np.linalg.norm(points - site.center, axis=1) - radii)
                volume[j, i] = _free_volume(points, radii, site.center, _RADIUS, _PROBE)
    changes = []
    for site, gaps, volumes in zip(sites, clearance, volume, strict=True):
        opened = np.flatnonzero(gaps >= _PROBE)
        blocked = np.flatnonzero(gaps <= _BLOCKED)
        if not len(opened) or not len(blocked):
            continue
        hi = int(opened[volumes[opened].argmax()])
        lo = int(blocked[volumes[blocked].argmin()])
        change = float(volumes[hi] - volumes[lo])
        if change > 0:
            changes.append((change, site, gaps, volumes, hi, lo))

    pockets = []
    for change, site, gaps, volumes, hi, lo in sorted(changes, key=lambda x: -x[0])[:count]:
        pockets.append(
            dict(
                residues=sorted(site.residues),
                center=site.center.tolist(),
                open_fraction=float(np.mean(gaps >= _PROBE)),
                clearance=gaps.tolist(),
                volume=volumes.tolist(),
                delta_volume=change,
                sasa=[],
                open=export(hi, site),
                closed=export(lo, site),
            )
        )
    if pockets:
        for i in range(n):
            areas = residue_sasa(atoms, read(i), len(ca))
            for pocket in pockets:
                pocket["sasa"].append(float(areas[np.asarray(pocket["residues"]) - 1].sum()))
    return dict(
        method="exploratory_cavity_changes",
        retained=n,
        probe_radius=_PROBE,
        window_radius=_RADIUS,
        closed_cutoff=_BLOCKED,
        pockets=pockets,
    )
