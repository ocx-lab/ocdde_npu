"""Normalize short user inputs before starting any sampler work."""

import re
from collections.abc import Mapping, Sequence

from ._validation import normalize_sequence


def _variant(reference, value):
    if not isinstance(value, str) or not any(c.isdigit() for c in value):
        return normalize_sequence(value)
    if not value.strip().isascii():
        raise ValueError("Expected ASCII substitution codes")
    result = list(reference)
    seen = set()
    for edit in value.strip().upper().split(","):
        match = re.fullmatch(r"([A-Z])([1-9][0-9]*)([A-Z])", edit.strip())
        if not match:
            raise ValueError("Use a full variant sequence or substitutions such as A2G")
        old, position, new = match.groups()
        i = int(position) - 1
        if i >= len(result) or reference[i] != old or i in seen:
            raise ValueError(f"Invalid or repeated substitution {edit!r} for the reference")
        seen.add(i)
        result[i] = new
    return normalize_sequence("".join(result))


def panel(values, *, reference=None):
    """Return distinct names and sequences, preserving caller order."""
    if isinstance(values, str):
        values = [values]
    if isinstance(values, Mapping):
        items = values.items()
    elif isinstance(values, Sequence):
        items = ((s, s) for s in values)
    else:
        raise ValueError("Supply a sequence list or a mapping of names to sequences")
    result = {}
    seen = set()
    for name, value in items:
        if not isinstance(name, str) or not name.strip() or name in result:
            raise ValueError("Each sequence needs a distinct nonempty name")
        seq = normalize_sequence(value) if reference is None else _variant(reference, value)
        if seq in seen or seq == reference:
            raise ValueError("Supply distinct sequences, excluding the reference")
        result[name] = seq
        seen.add(seq)
    if not result:
        raise ValueError("Supply at least one sequence in the panel")
    return result
