"""Compatibility for the original sequence and precomputed input schemas."""

from collections.abc import Mapping
from dataclasses import asdict
from functools import partial
from inspect import signature

import numpy as np

from . import analysis
from ._geometry import _parse_ligand
from .affinity import predict_affinity
from .dimensions import (
    _pair_shift,
    _sampled_distribution,
    dimensions,
    idr_shift,
)
from .gfep import cleft_distances, cleft_shift
from .landscape import _projector, landscape
from .pockets import PROBES, cavity_graph, probe_response
from .poses import _orders, _sampled_poses, pose_recovery, pose_rmsd
from .prediction import TASKS, predict
from .sampling import DEFAULT_DEVICE, _frames, _load_model, coordinates, positive, sample, validate_seed
from .stability import _compare_contacts, _native_contacts
from .structure import rna_rmsf, shift_panel


def _dimensions(draw, sequence):
    """Estimate the radius of gyration of a disordered protein."""
    a = draw(sequence, spread="idp", quality="geometry", site="CA")
    return dimensions(a.sites(), regimes=a.regimes)


def _variants(draw, sequence, variants, *, repeats=2000, seed):
    """Estimate disordered-chain size and distance changes against a common parent."""
    generate = partial(draw, spread="idp", quality="geometry", site="CA")
    parent = generate(sequence)
    return idr_shift(
        parent, ((k, generate(v)) for k, v in variants.items()), repeats=repeats, seed=seed
    )


def _saxs(draw, sequence, variant, *, bins=100):
    """Compare two folded constructs through their heavy-atom pair distributions."""
    a = _sampled_distribution(draw(sequence, quality="geometry", stream=True), bins)
    b = _sampled_distribution(draw(variant, quality="geometry", stream=True), bins)
    return _pair_shift(a, b)


def _rna(draw, sequence, *, core=None, reference=None):
    """Calculate core-aligned RNA C1' fluctuations."""
    ensemble = draw(sequence, rna=True, spread="medium_high", site="C1'")
    return rna_rmsf(ensemble.sites("C1'"), core=core, reference=reference)


def _shift(draw, sequence, variants, *, draws=None, reference_samples=None, seed):
    """Measure structural shifts for a panel of supplied single substitutions."""
    wt = draw(sequence, num_samples=reference_samples, site="CA")
    panel = ((k, draw(v, site="CA")) for k, v in variants.items())
    return shift_panel(wt, panel, draws=draws, seed=seed)


def _stability(draw, sequence, variant):
    """Compare native-contact occupancies across a length change."""
    native = _native_contacts(draw(sequence))
    return _compare_contacts(native, draw(variant))


def _cleft(draw, sequence, variant, ligand, pairs):
    """Compare cleft geometry for one inhibitor and two matched kinase constructs."""
    if len(sequence) != len(variant) or not ligand:
        raise ValueError("Supply matched-length kinase sequences and one ligand")

    def distances(seq):
        return cleft_distances(
            draw(seq, ligand=ligand, self_cond_iters=2, site="CA").sites(), pairs
        )

    return cleft_shift(distances(sequence), distances(variant))


def _poses(
    draw,
    sequence,
    ligand,
    *,
    count=1000,
    mode="multipocket",
    references=None,
    permutations=None,
    cutoff=2.0,
    seed,
):
    """Select receptor-aligned poses, optionally comparing aligned references."""
    if mode not in ("multipocket", "altloc"):
        raise ValueError("Choose multipocket or altloc")
    parsed = _parse_ligand(ligand)
    if references is not None:
        references = coordinates(references, preserve_dtype=True)
        size = len(parsed.elements)
        parent = parsed.indices
        # Older callers supplied the complete formulation in SMILES order.
        if len(parent) != size and references.shape[1] == size:
            references = references[:, parent]
        if references.shape[1] != len(parent):
            raise ValueError("Reference atom count does not match the parent ligand")
        if permutations is not None:
            orders = np.asarray(permutations)
            if len(parent) != size and orders.ndim == 2 and orders.shape[1] == size:
                full = _orders(size, orders)
                index = np.full(size, -1)
                index[parent] = np.arange(len(parent))
                orders = index[full[:, parent]]
            permutations = _orders(len(parent), orders)
    spread = ("static", "low") if mode == "multipocket" else "static"
    frames = draw(sequence, ligand=ligand, spread=spread, quality="geometry", stream=True)
    out = _sampled_poses(frames, len(sequence.strip()), count, seed, parsed)
    if references is not None:
        rmsd = pose_rmsd(out["ligand_xyz"], references, permutations=permutations)
        out["recovery"] = pose_recovery(rmsd, cutoff=cutoff)
    return out


def _pockets(draw, sequence, *, graph=None, centers=None, classifier=None, probe_samples=None):
    """Measure probe responses and optionally apply a supplied classifier."""
    if graph is not None and centers is not None:
        raise ValueError("Supply a cavity matrix or per-frame sphere centers, not both")
    if classifier is not None and graph is None and centers is None:
        raise ValueError("A cavity graph or centers are required for classification")
    if probe_samples is None:
        probe_samples = [None] * 4
    if len(probe_samples) != 4:
        raise ValueError("Supply four probe sample counts")
    generate = partial(draw, spread="static", quality="probe", self_cond_iters=2)
    apo = generate(sequence)
    if centers is not None:
        graph = cavity_graph(apo, centers)
    holos = (
        generate(sequence, ligand=p, num_samples=n)
        for p, n in zip(PROBES, probe_samples, strict=True)
    )
    out = probe_response(apo, holos)
    if graph is not None:
        out.update(analysis._features(**out, graph=graph, classifier=classifier))
    return out


def _projection(
    draw, sequence, reference, center, components, *, kind="distances", seed, **settings
):
    """Project sampled Cα coordinates using an existing reference transform."""
    spread = (
        ("low_medium", "medium_high", "very_high")
        if kind == "distances"
        else ("low", "low_medium", "medium")
    )
    transform = _projector(len(sequence.strip()), center, components, kind)
    frames = draw(sequence, spread=spread, site="CA", stream=True)
    values, regimes = [], []
    for _, ca, label in frames:
        values.append(transform(ca))
        regimes.append(label)
    return landscape(reference, values, regimes=regimes, seed=seed, **settings)


_SAMPLED = {
    "dimensions": _dimensions,
    "idr_shift": _variants,
    "saxs_shift": _saxs,
    "rna_rmsf": _rna,
    "ensemble_shift": _shift,
    "stability": _stability,
    "cleft_shift": _cleft,
    "poses": _poses,
    "pockets": _pockets,
    "landscape": _projection,
}
LEGACY_TASKS = {
    **{name: fn.__doc__ for name, fn in _SAMPLED.items()},
    **{name: doc for name, doc in analysis.TASKS.items() if name not in _SAMPLED},
    "affinity": "Rank related ligands on one protein.",
}


def run(
    task, *, checkpoint=None, model=None, num_samples=None, device=DEFAULT_DEVICE, seed=42, **inputs
):
    """Run one task by name. Numeric analyses work without model dependencies."""
    if task in TASKS and (
        task not in LEGACY_TASKS or inputs.keys() & {"seq", "seq_a", "sequences"}
    ):
        return predict(
            task,
            checkpoint=checkpoint,
            model=model,
            num_samples=num_samples,
            device=device,
            seed=seed,
            **inputs,
        )
    if task not in LEGACY_TASKS:
        raise ValueError(f"Unknown task {task!r}. Choose from {', '.join(TASKS)}")
    validate_seed(seed)
    if "sequence" not in inputs:
        if checkpoint is not None or model is not None or num_samples is not None:
            raise ValueError("This analysis takes precomputed inputs only")
        return analysis.run(task, seed=seed, **inputs)
    if task == "affinity":
        results = predict_affinity(
            **inputs,
            checkpoint=checkpoint,
            model=model,
            device=device,
            seed=seed,
            num_samples=1000 if num_samples is None else num_samples,
        )
        return {"results": [asdict(r) for r in results]}
    if task not in _SAMPLED:
        raise ValueError("This task requires external annotations instead of a sequence")
    if not isinstance(inputs["sequence"], str) or not inputs["sequence"].strip():
        raise ValueError("Supply one nonempty sequence")
    if (checkpoint is None) == (model is None):
        raise ValueError("Supply exactly one of checkpoint or model")
    count = 30 if num_samples is None else positive(num_samples, "num_samples")
    handler = _SAMPLED[task]
    if task in ("ensemble_shift", "idr_shift"):
        panel = inputs.get("variants")
        if not isinstance(panel, Mapping) or not panel:
            raise ValueError("Supply variants as a nonempty mapping of names to sequences")
        if any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
            for k, v in panel.items()
        ):
            raise ValueError("Each variant needs a name and a sequence")
    if "seed" in signature(handler).parameters:
        inputs["seed"] = seed
    signature(handler).bind(None, **inputs)
    if model is None:
        model = _load_model(checkpoint, device)
    index = 0

    def draw(sequence, *, num_samples=None, stream=False, **options):
        nonlocal index
        draw_seed = (seed + index) % 2**32
        index += 1
        generate = _frames if stream else sample
        return generate(
            sequence,
            model=model,
            num_samples=count if num_samples is None else num_samples,
            seed=draw_seed,
            **options,
        )

    return handler(draw, **inputs)
