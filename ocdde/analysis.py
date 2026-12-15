"""Numeric and annotation-based analyses. No model or checkpoint is used."""

from dataclasses import asdict
from inspect import signature

from ._validation import validate_seed
from .affinity import score_affinity
from .dimensions import dimensions, go_effects, idr_shift, pair_distribution, pair_shift, radii
from .fidelity import ensemble_fidelity, pocket_fidelity
from .gfep import cleft_distances, cleft_shift, relative_shift, stability_shift
from .kinase import kinase_states, kincore_records, reverse_screen
from .landscape import landscape, project
from .ligands import fingerprint_similarity, gaussian_rms_w2
from .pockets import (
    cavity_graph,
    fit_pocket,
    mapper_features,
    pocket_features,
    pocket_scores,
    probe_response,
)
from .poses import pose_recovery, pose_rmsd, representatives
from .recovery import (
    endpoint_recovery,
    pocket_recovery,
    pose_occupancy,
    sampling_curve,
    structure_recovery,
)
from .screening import contact_consistency
from .stability import stability_from_ensembles
from .structure import aligned_rmsf, ensemble_shift, invariant_core, rna_rmsf, shift_panel
from .validity import pose_validity

__all__ = [
    "TASKS",
    "aligned_rmsf",
    "cavity_graph",
    "cleft_distances",
    "cleft_shift",
    "contact_consistency",
    "dimensions",
    "endpoint_recovery",
    "ensemble_fidelity",
    "ensemble_shift",
    "fingerprint_similarity",
    "fit_pocket",
    "gaussian_rms_w2",
    "go_effects",
    "idr_shift",
    "invariant_core",
    "kinase_states",
    "kincore_records",
    "landscape",
    "mapper_features",
    "pair_distribution",
    "pair_shift",
    "pocket_features",
    "pocket_fidelity",
    "pocket_recovery",
    "pocket_scores",
    "pose_occupancy",
    "pose_recovery",
    "pose_rmsd",
    "pose_validity",
    "probe_response",
    "project",
    "radii",
    "relative_shift",
    "representatives",
    "reverse_screen",
    "rna_rmsf",
    "run",
    "sampling_curve",
    "score_affinity",
    "shift_panel",
    "stability_from_ensembles",
    "stability_shift",
    "structure_recovery",
]


def _emd(reference, variant, *, draws=None, seed):
    return dict(emd=ensemble_shift(reference, variant, draws=draws, seed=seed))


def _profiles(ligands, contacts, matched, clearance):
    results = score_affinity(ligands, contacts, matched, clearance)
    return {"results": [asdict(r) for r in results]}


def _features(response, graph, packing=None, *, classifier=None):
    features = (
        mapper_features(response, graph)
        if packing is None
        else pocket_features(response, packing, graph)
    )
    out = dict(features=features)
    if classifier is not None:
        out["scores"] = pocket_scores(features, **classifier)
    return out


_ANALYSES = {
    "affinity": _profiles,
    "dimensions": dimensions,
    "idr_shift": idr_shift,
    "saxs_shift": pair_shift,
    "rna_rmsf": rna_rmsf,
    "ensemble_shift": _emd,
    "stability": stability_shift,
    "cleft_shift": cleft_shift,
    "pockets": _features,
    "go_effects": go_effects,
    "kinase_states": kinase_states,
    "reverse_screen": reverse_screen,
    "landscape": landscape,
    "poses": pose_recovery,
    "contact_consistency": contact_consistency,
    "pose_validity": pose_validity,
    "pose_occupancy": pose_occupancy,
    "fingerprint_similarity": fingerprint_similarity,
    "ensemble_fidelity": ensemble_fidelity,
    "pocket_fidelity": pocket_fidelity,
    "endpoint_recovery": endpoint_recovery,
    "pocket_recovery": pocket_recovery,
    "structure_recovery": structure_recovery,
    "sampling_curve": sampling_curve,
}


TASKS = {name: fn.__doc__ for name, fn in _ANALYSES.items()}
TASKS.update(
    saxs_shift="Compare normalized pair-distance distributions.",
    affinity="Score precomputed ligand contact profiles.",
    ensemble_shift="Compare matched coordinate ensembles by optimal assignment.",
    pockets="Transform probe features and optionally apply a classifier.",
)


def run(task, *, seed=42, **inputs):
    """Analyse precomputed values without loading or invoking a sampler."""
    if task not in TASKS:
        raise ValueError(f"Unknown analysis {task!r}. Choose from {', '.join(TASKS)}")
    validate_seed(seed)
    handler = _ANALYSES[task]
    if "seed" in signature(handler).parameters:
        inputs["seed"] = seed
    return handler(**inputs)
