"""Shared in-memory sampler adapter. Coordinates and distances use angstroms."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, fields

import numpy as np

from ._ensemble import Ensemble, _Frame, _NoRetainedFrames, _sites
from ._provenance import _installation
from ._validation import (
    _validate_smiles_text,
    normalize_sequence,
    positive,
    validate_seed,
)

__all__ = ["Ensemble", "sample"]

DEFAULT_DEVICE = "flagos"


def _sampler():
    """Resolve the public sampler API only when needed."""
    try:
        import opencomplex2 as ocsampler
    except ModuleNotFoundError as exc:
        if exc.name != "opencomplex2":
            raise
        raise ImportError(
            "Install the OpenComplex2-FlagOS submodule with ligand support as in the README"
        ) from exc
    if (
        not callable(getattr(ocsampler, "parse_spread", None))
        or not hasattr(getattr(ocsampler, "Ligand", None), "heavy_atom_names")
        or not hasattr(getattr(ocsampler, "Protein", None), "residue_names")
        or not hasattr(getattr(ocsampler, "RNA", None), "residue_names")
    ):
        raise ImportError(
            "Install the pinned OpenComplex2-FlagOS build with parse_spread, polymer residue_names "
            "and Ligand.heavy_atom_names"
        )
    return ocsampler


def _execution_options(chunk_size, online_qkv):
    """Only memory controls are customizable. Each task supplies its own protocol."""
    if type(online_qkv) is not bool:
        raise ValueError("online_qkv must be a boolean")
    if chunk_size is None:
        if online_qkv:
            raise ValueError("online_qkv requires chunk_size")
        return {}
    settings = {"chunk_size": positive(chunk_size, "chunk_size")}
    if online_qkv:
        settings["online_qkv"] = True
    return settings


def _compile_flag(device, compile):
    kind = str(device).partition(":")[0]
    if compile is None:
        return kind not in ("cpu", "flagos")
    if type(compile) is not bool:
        raise ValueError("compile must be a boolean")
    if kind == "flagos" and compile:
        raise ValueError("FlagOS uses precompiled AscendC kernels. Disable torch.compile.")
    return compile


def _check_online_qkv(device, online_qkv):
    if online_qkv and str(device).partition(":")[0] == "flagos":
        raise ValueError("FlagOS uses fused QKV projections. Disable online_qkv.")


def _load_model(checkpoint, device, compile, *, sp_size=1):
    path = checkpoint if checkpoint is not None else os.getenv("OCDDE_CHECKPOINT") or None
    options = {} if sp_size == 1 else {"sp_size": sp_size}
    return _sampler().load_model(path, device=device, compile=compile, **options)


def _check_model(model):
    """Only the coordinator can advance workers when a task consumes a partial stream."""
    from .parallel import _Coordinator

    size = getattr(model, "sp_size", None)
    valid_grid = type(size) is int and (
        size == 1 or (size >= 2 and isinstance(model, _Coordinator))
    )
    if valid_grid and getattr(model, "is_master", True):
        return size
    raise ValueError(
        "Use a single-process model (sp_size=1) or enter parallel_sampler on all ranks"
    )


def _check_prediction(api, frame, offset, cycle, sp_size):
    """Validate the sample identity and spread before quality filtering."""
    if frame is None:
        raise ValueError(f"Received no prediction from the coordinator (sp_size={sp_size})")
    if getattr(frame, "sp_size", 1) != sp_size:
        raise ValueError(f"Expected a prediction with sp_size={sp_size}")
    index = getattr(frame, "sample_index", offset)
    if type(index) is not int or index < 0:
        raise ValueError("Expected a nonnegative integer sample_index")
    if hasattr(frame, "request_seed"):
        validate_seed(frame.request_seed)
    expected = cycle[index % len(cycle)]
    if not hasattr(frame, "spread"):
        raise ValueError("A sampled frame must report its spread")
    actual = frame.spread
    labels = api.parse_spread(actual) if isinstance(actual, str) else (actual,)
    if isinstance(actual, bool) or labels != (expected,):
        raise ValueError(f"Sample {index} returned spread {actual!r}, expected {expected}")
    return index, expected, actual


def _reported_options(api, reported, settings, index):
    """Verify overrides and snapshot only complete, validated OC2 options."""
    for key, requested in settings.items():
        value = reported.get(key) if isinstance(reported, Mapping) else getattr(reported, key, None)
        if value != requested or type(value) is not type(requested):
            raise ValueError(f"Sample {index} reported {key}={value!r}, expected {requested!r}")

    cls = api.InferenceOptions
    if type(reported) is cls:
        return reported
    # Never fill omitted fields with defaults or serialize arbitrary wrapper data.
    if isinstance(reported, Mapping) and reported.keys() == {f.name for f in fields(cls) if f.init}:
        return cls(**reported)
    return None


def _passes(frame, quality):
    if quality is None:
        return True
    metrics = getattr(frame, "metrics", None)
    if metrics is None:
        raise ValueError("Quality filtering requires sampler metrics")
    ratio = metrics.valid_bonds_ratio
    if quality == "probe":
        return 0.99 < ratio <= 1.0
    if quality == "mapper":
        return 0.99 < ratio <= 1.0 and 0 <= metrics.solve_loss < 1.0
    return 0.99 <= ratio <= 1.0 and 0 <= metrics.solve_loss <= 0.0005


def _alignment(a3m, sequence):
    """Resolve an optional path by exact, normalized sequence."""
    if isinstance(a3m, Mapping):
        if sequence not in a3m:
            raise ValueError("Provide an a3m entry for each sequence, using null for query-only")
        a3m = a3m[sequence]
    if a3m is not None and (not isinstance(a3m, (str, os.PathLike)) or not str(a3m).strip()):
        raise ValueError("Expected a nonempty a3m path or null")
    return a3m


def _panel_alignments(a3m, sequences):
    """Check all keys before the first draw. Never reuse a parent MSA for a variant."""
    if a3m is None:
        return None
    keys = {normalize_sequence(seq) for seq in sequences}
    if len(keys) > 1 and not isinstance(a3m, Mapping):
        raise ValueError("For multiple sequences, supply a3m as a mapping from sequence to path")
    return {seq: _alignment(a3m, seq) for seq in keys}


def _polymer(api, sequence, a3m, *, rna=False):
    chain = api.RNA if rna else api.Protein
    path = _alignment(a3m, sequence)
    return chain(sequence) if path is None else chain(sequence, a3m=path)


def _check_atoms(atoms, polymer, ligand):
    """Verify chain membership and all residue labels, including on site-only requests."""
    expected = {"A"} if ligand is None else {"A", "B"}
    if {a.chain_id for a in atoms} != expected:
        raise ValueError("Sampler chains do not match the requested polymer and ligand")
    residues = polymer.residue_names
    seen = set()
    for atom in atoms:
        if atom.chain_id == "A":
            i = atom.res_id
            if (
                type(i) is not int
                or not 1 <= i <= len(residues)
                or getattr(atom, "res_name", None) != residues[i - 1]
            ):
                raise ValueError(
                    "Sampler chain A residue labels do not match the requested sequence"
                )
            seen.add(i)
    if len(seen) != len(residues):
        raise ValueError("Sampler chain A is missing residues from the requested sequence")
    if ligand is not None:
        names = tuple(a.atom_name for a in atoms if a.chain_id == "B")
        if names != ligand.heavy_atom_names:
            raise ValueError("Sampler ligand atom names do not follow SMILES heavy-atom order")


def _frames(
    sequence,
    *,
    model,
    num_samples,
    seed=42,
    ligand=None,
    rna=False,
    a3m=None,
    spread="low",
    quality=None,
    self_cond_iters=None,
    site=None,
    chunk_size=None,
    online_qkv=False,
    start_request=None,
):
    """Yield quality-filtered frames and check coverage when the stream ends."""
    positive(num_samples, "num_samples")
    validate_seed(seed)
    sequence = normalize_sequence(sequence, rna=rna)
    if ligand is not None:
        _validate_smiles_text(ligand)
    if quality not in (None, "geometry", "probe", "mapper"):
        raise ValueError("Unknown quality filter")
    api = _sampler()
    cycle = api.parse_spread(spread)
    expected = len(set(cycle))
    if len(set(cycle[:num_samples])) != expected:
        raise ValueError("Choose enough samples to include every spread")
    polymer = _polymer(api, sequence, a3m, rna=rna)
    small_molecule = api.Ligand(smiles=ligand) if ligand is not None else None
    target = polymer if small_molecule is None else api.Complex([polymer, small_molecule])
    settings = _execution_options(chunk_size, online_qkv)
    if self_cond_iters is not None:
        settings["self_cond_iters"] = positive(self_cond_iters, "self_cond_iters")
    sp_size = _check_model(model)

    kwargs = {"options": api.InferenceOptions(**settings)} if settings else {}
    requested = asdict(kwargs["options"]) if settings else {}
    metadata = {
        "spread_schedule": list(cycle),
        "sampler_version": getattr(api, "__version__", "unknown"),
        "sampler_commit": _installation("opencomplex2", getattr(api, "__file__", None))[1],
        "uses_a3m": getattr(polymer, "a3m", None) is not None,
    }
    atoms = selection = None
    attempted = Counter()
    kept = Counter()
    labels = {}
    count = 0
    # Native OC2 uses one seed and consecutive indices. Only out-of-order
    # indices or alternate seeds from a wrapper need individual storage.
    prefix = 0
    extra_ids = set()
    last_options, recorded = None, {}
    request = None
    if start_request is not None:
        request = start_request(api, seed, cycle, quality, metadata["uses_a3m"], sp_size)
    frames = model.sample(target, num_samples=num_samples, seed=seed, spread=spread, **kwargs)
    for count, frame in enumerate(frames, 1):
        if count > num_samples:
            raise ValueError("Too many frames returned")
        index, code, actual = _check_prediction(api, frame, count - 1, cycle, sp_size)
        sample_seed = getattr(frame, "request_seed", seed)
        identity = (sample_seed, index)
        if (sample_seed == seed and index < prefix) or identity in extra_ids:
            raise ValueError(
                f"Duplicate sample identity: request_seed={sample_seed}, sample_index={index}"
            )
        if sample_seed == seed and index == prefix:
            prefix += 1
        else:
            extra_ids.add(identity)
        labels.setdefault(code, actual)
        attempted[code] += 1
        options, origin = requested, "request" if settings else "unknown"
        reported = getattr(frame, "sampling_options", None)
        if reported is not None:
            effective = _reported_options(api, reported, settings, index)
            if effective is None:
                options, origin = {}, "unknown"
            else:
                if effective is not last_options:
                    last_options, recorded = effective, asdict(effective)
                options, origin = recorded, "prediction"
        if atoms is None:
            atoms = tuple(frame.atoms)
            _check_atoms(atoms, polymer, small_molecule)
            selected_atoms = atoms
            if site is not None:
                selection = _sites(atoms, site, len(sequence))
                selected_atoms = tuple(atoms[i] for i in selection)
        elif tuple(frame.atoms) != atoms:
            raise ValueError("Atom order changed between samples")
        passed = _passes(frame, quality)
        if request is not None:
            request.observe(origin, options, passed, getattr(frame, "request_seed", None))
        if not passed:
            continue

        xyz = np.asarray(frame.coordinates)
        if xyz.shape != (len(atoms), 3):
            raise ValueError("Coordinates do not match the atom list")
        if selection is not None:
            xyz = xyz[selection]
        if xyz.dtype.kind not in "iuf" or not np.isfinite(xyz).all():
            raise ValueError("Expected finite coordinates")
        kept[code] += 1

        complete = origin == "prediction" and all(
            hasattr(frame, key) for key in ("sample_index", "request_seed", "sp_size")
        )
        yield _Frame(
            selected_atoms,
            xyz,
            code,
            dict(
                metadata,
                sample_index=index,
                sample_seed=sample_seed,
                spread=code,
                sp_size=sp_size,
                sampling_options=options,
                sampling_options_source=origin,
                replay_complete=complete,
            ),
        )
    if count != num_samples:
        raise ValueError(f"Sampler returned {count} frames, expected {num_samples}")
    if len(kept) != expected or kept.keys() != attempted.keys():
        details = ", ".join(f"{labels[key]}={kept[key]}/{n}" for key, n in attempted.items())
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
    a3m=None,
    spread="low",
    quality=None,
    self_cond_iters=None,
    site=None,
    chunk_size=None,
    online_qkv=False,
):
    """Sample an ordered complex. Use site to retain just one atom per polymer residue."""
    frames = _frames(
        sequence,
        model=model,
        num_samples=num_samples,
        seed=seed,
        ligand=ligand,
        rna=rna,
        a3m=a3m,
        spread=spread,
        quality=quality,
        self_cond_iters=self_cond_iters,
        site=site,
        chunk_size=chunk_size,
        online_qkv=online_qkv,
    )
    return _collect(frames, sequence, num_samples, ligand)


def _collect(frames, sequence, num_samples, ligand):
    atoms, xyz, label = next(frames)
    # Keep native float32 storage even when a sampler reuses its output buffer.
    # Integer coordinates on one frame do not imply integer precision on later frames.
    dtype = np.promote_types(np.float32, xyz.dtype)
    storage = np.empty((num_samples, *xyz.shape), dtype=dtype)
    storage[0] = xyz
    labels = [label]
    for _, xyz, label in frames:
        if xyz.dtype != storage.dtype:
            dtype = np.promote_types(storage.dtype, xyz.dtype)
            if dtype != storage.dtype:
                previous = storage
                storage = np.empty(previous.shape, dtype=dtype)
                storage[: len(labels)] = previous[: len(labels)]
                del previous
        storage[len(labels)] = xyz
        labels.append(label)
    if len(labels) < num_samples:
        storage.resize((len(labels), *storage.shape[1:]))
    return Ensemble(sequence.strip().upper(), atoms, storage, np.asarray(labels), ligand=ligand)
