"""Shared in-memory sampler adapter. Coordinates and distances use angstroms."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

DEFAULT_DEVICE = "flagos"


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def stream_seed(seed, key):
    """Derive independent streams that stay fixed when the input order changes."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:4], "big")


def validate_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")


def normalize_sequence(sequence, *, rna=False):
    if not isinstance(sequence, str) or not sequence.strip():
        raise ValueError("Supply one nonempty sequence")
    sequence = sequence.strip().upper()
    alphabet = "ACGU" if rna else "ACDEFGHIKLMNPQRSTVWY"
    if not set(sequence) <= set(alphabet):
        raise ValueError("Expected standard one-letter residues")
    return sequence


def finite(values, ndim, name):
    x = np.asarray(values, dtype=float)
    if x.ndim != ndim or not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty finite {ndim}D array")
    return x


def coordinates(values, *, preserve_dtype=False):
    """Validate in bounded blocks. Streaming callers promote individual frames."""
    x = np.asarray(values, dtype=None if preserve_dtype else float)
    if x.ndim != 3 or x.shape[-1] != 3 or not x.size or x.dtype.kind not in "iuf":
        raise ValueError("Expected coordinates of shape (frames, sites, 3)")
    block = max(1, 65536 // (3 * x.shape[1]))
    for start in range(0, len(x), block):
        if not np.isfinite(x[start : start + block]).all():
            raise ValueError("Expected finite coordinates")
    return x


def positions(indices, size, minimum=1):
    a = np.asarray(indices)
    if (
        a.ndim != 1
        or len(a) < minimum
        or a.dtype.kind not in "iu"
        or len(set(a)) != len(a)
        or np.any(a < 1)
        or np.any(a > size)
    ):
        raise ValueError(f"Supply at least {minimum} distinct integer positions from 1 to {size}")
    return a.astype(int) - 1


def variant_items(variants):
    """Accept named ensembles or generate one at a time for large panels."""
    items = variants.items() if isinstance(variants, Mapping) else variants
    seen = set()
    for key, value in items:
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("Each variant needs a distinct nonempty name")
        seen.add(key)
        yield key, value
    if not seen:
        raise ValueError("Supply at least one named variant")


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


def _sampler():
    """Prefer the pinned OpenComplex2 package, keeping analysis imports lazy."""
    try:
        import opencomplex2 as ocsampler
    except ModuleNotFoundError as exc:
        if exc.name != "opencomplex2":
            raise
        try:
            import opencomplex as ocsampler
        except ModuleNotFoundError as legacy:
            if legacy.name != "opencomplex":
                raise
            raise ImportError("Install the OpenComplex2-FlagOS submodule (see README)") from exc
    return ocsampler


def _load_model(checkpoint, device, *, sp_size=1):
    # FlagOS kernels are precompiled with AscendC.
    options = {} if sp_size == 1 else {"sp_size": sp_size}
    if str(device).partition(":")[0] in ("flagos", "cpu"):
        options["compile"] = False
    return _sampler().load_model(checkpoint, device=device, **options)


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


def _spread_cycle(api, spread):
    """Use the sampler's parser when available, preserving order and repeats."""
    parse = getattr(api, "parse_spread", None) or getattr(
        getattr(api, "options", None), "parse_spread", None
    )
    if parse is not None:
        return tuple(parse(spread))
    # Compatible backends may expose only the model and chain classes.
    presets = {
        "static": 0,
        "low": 30,
        "low_medium": 32,
        "medium": 34,
        "medium_high": 37,
        "high": 41,
        "very_high": 45,
    }
    entries = (spread,) if isinstance(spread, (str, int)) else spread
    cycle = []
    for entry in entries:
        for part in str(entry).split(","):
            name = part.strip().lower().replace("-", "_").replace(" ", "_")
            if name == "idp":
                cycle.extend((37, 41, 45))
            elif name:
                cycle.append(int(name) if name.isdigit() else presets.get(name, name))
            else:
                raise ValueError("Empty spread name")
    if not cycle:
        raise ValueError("Supply at least one spread")
    return tuple(cycle)


class _NoRetainedFrames(ValueError):
    """All requested samples failed the quality filter."""


def _frames(
    sequence,
    *,
    model,
    num_samples,
    seed=42,
    ligand=None,
    rna=False,
    spread="low",
    quality=None,
    self_cond_iters=None,
    site=None,
):
    """Yield quality-filtered frames and check coverage when the stream ends."""
    positive(num_samples, "num_samples")
    sequence = normalize_sequence(sequence, rna=rna)
    if quality not in (None, "geometry", "probe", "mapper"):
        raise ValueError("Unknown quality filter")
    api = _sampler()
    cycle = _spread_cycle(api, spread)
    expected = len(set(cycle))
    if len(set(cycle[:num_samples])) != expected:
        raise ValueError("Choose enough samples to include every spread")
    polymer = api.RNA(sequence) if rna else api.Protein(sequence)
    target = polymer if ligand is None else api.Complex([polymer, api.Ligand(smiles=ligand)])
    kwargs = {}
    if self_cond_iters is not None:
        kwargs["options"] = api.InferenceOptions(self_cond_iters=self_cond_iters)
    atoms = selection = None
    attempted = Counter()
    kept = Counter()
    count = 0
    for count, frame in enumerate(
        model.sample(target, num_samples=num_samples, seed=seed, spread=spread, **kwargs), 1
    ):
        if count > num_samples:
            raise ValueError("Too many frames returned")
        attempted[frame.spread] += 1
        if quality == "geometry" and not (
            frame.metrics.valid_bonds_ratio >= 0.99 and frame.metrics.solve_loss <= 0.0005
        ):
            continue
        if quality == "probe" and not frame.metrics.valid_bonds_ratio > 0.99:
            continue
        if quality == "mapper" and not (
            0.99 < frame.metrics.valid_bonds_ratio <= 1.0 and 0 <= frame.metrics.solve_loss < 1.0
        ):
            continue
        if atoms is None:
            atoms = tuple(frame.atoms)
            selected_atoms = atoms
            if site is not None:
                selection = _sites(atoms, site, len(sequence))
                selected_atoms = tuple(atoms[i] for i in selection)
        if tuple(frame.atoms) != atoms:
            raise ValueError("Atom order changed between samples")
        xyz = np.asarray(frame.coordinates)
        if xyz.shape != (len(atoms), 3):
            raise ValueError("Coordinates do not match the atom list")
        if selection is not None:
            xyz = xyz[selection]
        if xyz.dtype.kind not in "iuf" or not np.isfinite(xyz).all():
            raise ValueError("Expected finite coordinates")
        kept[frame.spread] += 1
        yield selected_atoms, xyz, frame.spread
    if count != num_samples:
        raise ValueError(f"Sampler returned {count} frames, expected {num_samples}")
    if len(kept) != expected or kept.keys() != attempted.keys():
        details = ", ".join(f"{key}={kept[key]}/{n}" for key, n in attempted.items())
        error = ValueError if kept else _NoRetainedFrames
        raise error(
            f"Expected {expected} spreads, retained {len(kept)}. "
            f"Retained/attempted per spread: {details}. Try increasing num_samples."
        )


def sample(
    sequence,
    *,
    model,
    num_samples,
    seed=42,
    ligand=None,
    rna=False,
    spread="low",
    quality=None,
    self_cond_iters=None,
    site=None,
):
    """Sample an ordered complex. Use site to retain just one atom per polymer residue."""
    frames = _frames(
        sequence,
        model=model,
        num_samples=num_samples,
        seed=seed,
        ligand=ligand,
        rna=rna,
        spread=spread,
        quality=quality,
        self_cond_iters=self_cond_iters,
        site=site,
    )
    atoms, xyz, label = next(frames)
    # Copy each frame once, including samplers that reuse an output buffer.
    storage = np.empty((num_samples, *xyz.shape), dtype=xyz.dtype)
    storage[0] = xyz
    labels = [label]
    for _, xyz, label in frames:
        storage[len(labels)] = xyz
        labels.append(label)
    if len(labels) < num_samples:
        storage.resize((len(labels), *storage.shape[1:]))
    return Ensemble(sequence.strip().upper(), atoms, storage, np.asarray(labels), ligand=ligand)
