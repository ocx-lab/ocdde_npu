"""Shared input checks and deterministic stream keys for predictions and analyses."""

import hashlib
from collections.abc import Mapping

import numpy as np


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
    if not sequence.strip().isascii():
        raise ValueError("Expected standard one-letter residues")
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


def _validate_smiles_text(smiles: str) -> None:
    if (
        not isinstance(smiles, str)
        or not smiles
        or not smiles.isascii()
        or not smiles.isprintable()
        or any(c.isspace() for c in smiles)
    ):
        raise ValueError("Supply one nonempty SMILES string per ligand, without names or spaces")
