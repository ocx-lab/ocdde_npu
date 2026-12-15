"""In-memory ensembles, frame records and atom selection in angstroms."""

from dataclasses import dataclass

import numpy as np


def _sites(atoms, name, length):
    rows = [i for i, a in enumerate(atoms) if a.chain_id == "A" and a.atom_name == name]
    if [atoms[i].res_id for i in rows] != list(range(1, length + 1)):
        raise ValueError(f"Expected exactly one {name} per residue in sequence order")
    return rows


def _heavy_rows(atoms, chain):
    rows = [
        i
        for i, a in enumerate(atoms)
        if a.chain_id == chain and a.element.upper() not in ("H", "D") and a.atom_name != "OXT"
    ]
    if not rows:
        raise ValueError(f"Missing heavy atoms for chain {chain}")
    if rows[-1] - rows[0] + 1 == len(rows):
        return slice(rows[0], rows[-1] + 1)
    return rows


@dataclass(frozen=True, slots=True)
class _Frame:
    """Keep sampler provenance separate from the three fields consumed by readouts."""

    atoms: tuple
    xyz: np.ndarray
    spread: int
    metadata: dict

    def __iter__(self):
        yield self.atoms
        yield self.xyz
        yield self.spread


@dataclass(frozen=True)
class Ensemble:
    """One polymer, optionally followed by a ligand. Residue numbers start at one."""

    sequence: str
    atoms: tuple
    xyz: np.ndarray
    regimes: np.ndarray
    ligand: str | None = None

    def __post_init__(self):
        xyz = np.asarray(self.xyz)
        if (
            not self.sequence
            or not xyz.size
            or xyz.ndim != 3
            or xyz.shape[1:] != (len(self.atoms), 3)
            or xyz.dtype.kind not in "iuf"
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("Inconsistent ensemble sequence or atom count")
        if np.shape(self.regimes) != (len(xyz),):
            raise ValueError("Supply one regime per frame")
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "regimes", np.asarray(self.regimes))

    def sites(self, name="CA"):
        rows = _sites(self.atoms, name, len(self.sequence))
        return self.xyz if len(rows) == len(self.atoms) else self.xyz[:, rows]

    def heavy(self, chain="A"):
        """Return heavy atoms and coordinates, using a view for contiguous chains."""
        rows = _heavy_rows(self.atoms, chain)
        atoms = self.atoms[rows] if isinstance(rows, slice) else tuple(self.atoms[i] for i in rows)
        return atoms, self.xyz[:, rows]

    @property
    def weights(self):
        return mixture_weights(self.regimes)


def mixture_weights(regimes):
    """Give every regime equal mass, uniformly across its retained frames."""
    labels = np.asarray(regimes)
    if (
        labels.ndim != 1
        or not labels.size
        or labels.dtype.kind not in "iufUS"
        or (labels.dtype.kind == "f" and not np.isfinite(labels).all())
    ):
        raise ValueError("Expected a nonempty vector of spread labels")
    _, index, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[index])


class _NoRetainedFrames(ValueError):
    """All requested samples failed the quality filter."""
