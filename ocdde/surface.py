"""Protein-only solvent-accessible surface and local free volume in angstroms."""

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from ._validation import finite, positive

# Bondi radii for the standard protein heavy atoms.
_VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
_PROBE = 1.4


def protein_radii(atoms):
    """Return protein heavy-atom rows and their van der Waals radii."""
    rows = np.array(
        [
            i
            for i, atom in enumerate(atoms)
            if atom.chain_id == "A"
            and atom.atom_name != "OXT"
            and atom.element.upper() not in ("H", "D")
        ],
        dtype=int,
    )
    if not len(rows):
        raise ValueError("Missing protein heavy atoms")
    try:
        return rows, np.array([_VDW[atoms[i].element.upper()] for i in rows])
    except KeyError as exc:
        raise ValueError(f"Unsupported protein element {exc.args[0]}") from exc


def _directions(count):
    """Equal-area Fibonacci sampling on the unit sphere."""
    index = np.arange(count)
    z = 1 - (2 * index + 1) / count
    angle = np.pi * (3 - np.sqrt(5)) * index
    rho = np.sqrt(1 - z**2)
    return np.stack([rho * np.cos(angle), rho * np.sin(angle), z])


_SPHERE = _directions(128)


def _protein_xyz(atoms, xyz, rows):
    coords = finite(xyz, 2, "atom coordinates")
    if coords.shape != (len(atoms), 3):
        raise ValueError("Expected one 3D coordinate per atom")
    return coords[rows]


def residue_sasa(atoms, xyz, length):
    """Approximate Shrake–Rupley area at each residue with any ligand removed."""
    positive(length, "length")
    rows, radii = protein_radii(atoms)
    coords = _protein_xyz(atoms, xyz, rows)
    residues = np.array([atoms[i].res_id - 1 for i in rows])
    if set(residues) != set(range(length)):
        raise ValueError("Protein residue numbering does not match the input sequence")
    expanded = radii + _PROBE
    tree = cKDTree(coords)
    limit = expanded.max()
    areas = np.zeros(length)
    for i, (center, radius) in enumerate(zip(coords, expanded, strict=True)):
        neighbors = tree.query_ball_point(center, radius + limit)
        delta = coords[neighbors] - center
        # Test for occlusion on the expanded sphere via spherical caps. The
        # strict comparison also excludes the central atom's own surface.
        offset = np.einsum("ij,ij->i", delta, delta) + radius**2 - expanded[neighbors] ** 2
        covered = delta @ _SPHERE > ((offset + 1e-10) / (2 * radius))[:, None]
        areas[residues[i]] += 4 * np.pi * radius**2 * (1 - covered.any(axis=0).mean())
    return areas


@lru_cache(maxsize=4)
def _window(radius):
    axis = np.arange(-np.floor(radius), np.floor(radius) + 1)
    grid = np.stack(np.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    return grid[np.einsum("ij,ij->i", grid, grid) <= radius**2]


def _free_volume(coords, radii, center, radius=6.0, probe=_PROBE):
    # Clip the window first to keep remote atoms out of the neighbor search.
    local = np.linalg.norm(coords - center, axis=1) <= radius + radii + probe
    points = _window(radius) + center
    for r in np.unique(radii[local]):
        tree = cKDTree(coords[local & (radii == r)])
        points = points[tree.query(points)[0] >= r + probe - 1e-10]
    return float(len(points))


def site_volume(atoms, xyz, center, radius=6.0, *, probe=_PROBE):
    """Estimate accessible volume within a spherical window on a 1 Å grid."""
    center = finite(center, 1, "center")
    if center.shape != (3,):
        raise ValueError("Expected a 3D site center")
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(probe) or probe < 0:
        raise ValueError("Expected positive radius and nonnegative probe")
    rows, radii = protein_radii(atoms)
    return _free_volume(_protein_xyz(atoms, xyz, rows), radii, center, radius, probe)
