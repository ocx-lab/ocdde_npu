"""End-to-end predictions from sequences, ligands and supplied variants."""

import os
from dataclasses import asdict
from functools import partial

from . import ligands as ligand_tasks
from ._complex import complexes
from ._geometry import _parse_ligand
from ._heads import map_pockets, score_head
from ._inputs import panel
from ._kincore import ADP, ATP, KinCoRe
from ._responses import probe_scores, rank_variants, reference_cleft, response, size_profile
from .affinity import _sample_series, _series
from .ensembles import cryptic_pockets, protein_ensemble, rna_ensemble
from .gfep import _cleft_indices, cleft_distances, cleft_shift
from .kinase import reverse_screen
from .modes import binding_modes, pose_validation
from .sampling import (
    DEFAULT_DEVICE,
    _frames,
    _load_model,
    normalize_sequence,
    positive,
    sample,
    stream_seed,
    validate_seed,
)
from .screening import screen
from .stability import _compare_contacts, _native_contacts
from .structure import aligned_rmsf


def _check_bins(bins):
    if positive(bins, "bins") < 2:
        raise ValueError("At least two bins are required")


class DDE:
    """Reuse one lazily loaded local sampler for any number of predictions."""

    def __init__(
        self,
        checkpoint=None,
        *,
        model=None,
        device=DEFAULT_DEVICE,
        num_samples=None,
        seed=42,
        affinity_head=None,
        mapper=None,
    ):
        validate_seed(seed)
        if num_samples is not None:
            positive(num_samples, "num_samples")
        if model is not None and checkpoint is not None:
            raise ValueError("Supply either model or checkpoint")
        self.checkpoint = checkpoint
        self.device = device
        self.num_samples = num_samples
        self.seed = seed
        self._model = model
        self._affinity_head = affinity_head
        self._mapper = mapper

    @property
    def model(self):
        if self._model is None:
            path = self.checkpoint or os.getenv("OCDDE_CHECKPOINT")
            if not path:
                raise ValueError("Supply a model, checkpoint or OCDDE_CHECKPOINT")
            self._model = _load_model(path, self.device)
        return self._model

    def _draw(self, seq, *, stream=False, ligand=None, **options):
        # Tie the random stream to the physical inputs, independent of panel order.
        seed = stream_seed(self.seed, f"{seq}:{ligand or ''}")
        generate = _frames if stream else sample
        return generate(
            seq,
            model=self.model,
            num_samples=self.num_samples or 30,
            seed=seed,
            ligand=ligand,
            **options,
        )

    def _require_samples(self, minimum):
        if self.num_samples is not None and self.num_samples < minimum:
            raise ValueError(f"This task requires num_samples of at least {minimum}")

    def predict(self, task, **inputs):
        """Dispatch only public prediction methods."""
        if task not in TASKS:
            raise ValueError(f"Unknown prediction {task!r}. Choose from {', '.join(TASKS)}")
        return getattr(self, task)(**inputs)

    def affinity(self, seq, ligands=None, *, ligand=None, method="gfep"):
        """Rank a ligand series or summarize a single complex."""
        if method not in ("gfep", "head"):
            raise ValueError("Choose gfep or head")
        seq = normalize_sequence(seq)
        if (ligands is None) == (ligand is None):
            raise ValueError("Supply ligand or ligands")
        parsed = _series(ligands if ligand is None else ligand)
        if method == "head":
            return score_head(self._affinity_head, seq, parsed, self.num_samples or 10, self.seed)
        results = _sample_series(seq, parsed, self.model, self.num_samples or 1000, self.seed)
        return dict(
            mode="relative_potency" if len(results) > 1 else "geometry_only",
            results=[asdict(r) for r in results],
        )

    def stability(self, seq, variants):
        """Rank supplied variants by the shift in native-contact occupancy."""
        seq = normalize_sequence(seq)
        variants = panel(variants, reference=seq)
        if len(seq) < 3:
            raise ValueError("Need at least three residues for non-adjacent native contacts")
        self._require_samples(2)
        native = _native_contacts(self._draw(seq))
        rows = [
            dict(variant=name, **_compare_contacts(native, self._draw(value)))
            for name, value in variants.items()
        ]
        return dict(results=rank_variants(rows))

    def binding_response(self, seq, variants, ligand, *, pairs=None):
        """Compare ligand-bound cleft geometry with a common reference."""
        seq = normalize_sequence(seq)
        variants = panel(variants, reference=seq)
        if len(seq) < 6 or any(len(value) != len(seq) for value in variants.values()):
            raise ValueError("Use matched sequences of at least six residues for cleft comparisons")
        parsed = _parse_ligand(ligand)
        draw = partial(self._draw, ligand=ligand, self_cond_iters=2)
        if pairs is None:
            self._require_samples(2)
            method = "reference_nearest_ca"
            pairs, reference, support = reference_cleft(draw(seq, stream=True), len(seq), parsed)
        else:
            _cleft_indices(pairs, len(seq))
            method = "specified_pairs"
            support = None
            reference = cleft_distances(draw(seq, site="CA").sites(), pairs)
        rows = []
        for name, value in variants.items():
            distances = cleft_distances(draw(value, site="CA").sites(), pairs)
            rows.append(dict(variant=name, **cleft_shift(reference, distances)))
        return dict(method=method, pairs=pairs, pocket_support=support, results=rank_variants(rows))

    def target_screening(self, sequences, ligand, *, min_valid_frames=1):
        """Rank kinase targets against automatic ATP and ADP references."""
        positive(min_valid_frames, "min_valid_frames")
        if min_valid_frames > (self.num_samples or 30):
            raise ValueError("min_valid_frames cannot exceed num_samples")
        targets = panel(sequences)
        _parse_ligand(ligand)
        annotator = KinCoRe()

        def condition(smiles):
            return {
                name: annotator.records(
                    self._draw(seq, stream=True, ligand=smiles, self_cond_iters=2)
                )
                for name, seq in targets.items()
            }

        return reverse_screen(
            condition(ligand), condition(ATP), condition(ADP), min_valid_frames=min_valid_frames
        )

    def contact_screening(self, sequences, ligand, *, min_valid_frames=2):
        """Rank proteins for one ligand by the consistency of atom contacts."""
        targets = panel(sequences)
        parsed = _parse_ligand(ligand)
        pairs = ((name, seq, parsed) for name, seq in targets.items())
        return screen(
            self._draw, pairs, attempts=self.num_samples or 30, min_valid_frames=min_valid_frames
        )

    def hit_screening(self, seq, ligands, *, min_valid_frames=2):
        """Rank a ligand panel for one protein by contact consistency."""
        seq = normalize_sequence(seq)
        pairs = ((None, seq, parsed) for parsed in _series(ligands))
        return screen(
            self._draw, pairs, attempts=self.num_samples or 30, min_valid_frames=min_valid_frames
        )

    def docking(self, seq, ligand, *, count=5, validate=False):
        """Return representative complexes as PDB with matching ligand SDF records."""
        if not isinstance(validate, bool):
            raise ValueError("validate must be a boolean")
        seq = normalize_sequence(seq)
        _parse_ligand(ligand)
        positive(count, "count")
        if len(seq) < 3:
            raise ValueError("Need at least three residues for receptor alignment")
        self._require_samples(2)
        frames = self._draw(
            seq, ligand=ligand, spread=("static", "low"), quality="geometry", stream=True
        )
        return complexes(frames, len(seq), ligand, count, self.seed, validate=validate)

    def binding_modes(self, seq, ligand, *, count=5):
        """Group sampled complexes by binding site and ligand pose."""
        self._require_samples(2)
        return binding_modes(self._draw, seq, ligand, count=count, seed=self.seed)

    def pose_validation(self, seq, ligand):
        """Check ligand geometry and receptor clashes across sampled poses."""
        self._require_samples(2)
        return pose_validation(self._draw, seq, ligand)

    def interaction_fingerprint(self, seq, ligand):
        """Estimate per-residue frequencies of protein–ligand interactions."""
        return ligand_tasks.interaction_fingerprint(self._draw, seq, ligand)

    def ligand_response(self, seq, ligand):
        """Compare the receptor with and without a ligand."""
        self._require_samples(2)
        return ligand_tasks.ligand_response(self._draw, seq, ligand)

    def ligand_comparison(self, seq, ligands):
        """Compare interaction patterns and pocket geometry across ligands."""
        self._require_samples(2)
        return ligand_tasks.ligand_comparison(self._draw, seq, ligands)

    def cryptic_pockets(self, seq, *, count=5):
        """Find candidate sites that open and close in ligand-free samples."""
        self._require_samples(2)
        return cryptic_pockets(self._draw, seq, count=count)

    def protein_ensemble(self, seq, *, count=5):
        """Cluster protein conformations and export representative structures."""
        return protein_ensemble(self._draw, seq, count=count, seed=self.seed)

    def rna_ensemble(self, seq, *, count=5):
        """Cluster RNA conformations and export representative structures."""
        return rna_ensemble(self._draw, seq, count=count, seed=self.seed)

    def pockets(self, seq, *, method="probe"):
        """Score residues by mean probe contact and report probe-induced changes."""
        if method not in ("probe", "mapper"):
            raise ValueError("Choose probe or mapper")
        seq = normalize_sequence(seq)
        if len(seq) < 2:
            raise ValueError("Need at least two residues for a probe response")
        self._require_samples(2)
        draw = partial(self._draw, spread="static", quality=method, self_cond_iters=2)
        if method == "mapper":
            return map_pockets(draw, seq, self._mapper, attempts=self.num_samples or 30)
        return probe_scores(draw, seq)

    def dimensions(self, seq, *, bins=220):
        """Estimate Cα radius of gyration and P(r) for a disordered protein."""
        _check_bins(bins)
        seq = normalize_sequence(seq)
        if len(seq) < 2:
            raise ValueError("Need at least two residues for a pair distribution")
        self._require_samples(3)
        ensemble = self._draw(seq, spread="idp", quality="geometry", site="CA")
        return size_profile(ensemble, bins)

    def conformational_response(self, seq_a, seq_b, *, bins=220):
        """Compare folded constructs by changes in Rg, P(r) and structural EMD."""
        _check_bins(bins)
        a, b = normalize_sequence(seq_a), normalize_sequence(seq_b)
        if min(len(a), len(b)) < 2:
            raise ValueError("Need at least two residues per sequence for pair distributions")
        draw = partial(self._draw, quality="geometry", site="CA")
        return response(draw(a), draw(b), bins, self.seed)

    def flexibility(self, seq, *, polymer=None):
        """Estimate residue-wise protein Cα or RNA C1' fluctuations."""
        if polymer is None:
            polymer = "rna" if isinstance(seq, str) and "U" in seq.upper() else "protein"
        if polymer not in ("protein", "rna"):
            raise ValueError("Choose protein or rna")
        rna = polymer == "rna"
        seq = normalize_sequence(seq, rna=rna)
        if len(seq) < 3:
            raise ValueError("Need at least three residues for core alignment")
        self._require_samples(2)
        site = "C1'" if rna else "CA"
        ensemble = self._draw(seq, rna=rna, spread="medium_high" if rna else "low", site=site)
        return dict(site=site, **aligned_rmsf(ensemble.sites(site), core="auto"))

    def kinase_conformation(self, seq):
        """Estimate KinCoRe state occupancies including unassigned frames."""
        seq = normalize_sequence(seq)
        annotator = KinCoRe()
        return annotator.conformations(self._draw(seq, spread="static", stream=True))


TASKS = {
    method.__name__: method.__doc__
    for method in (
        DDE.affinity,
        DDE.stability,
        DDE.binding_response,
        DDE.target_screening,
        DDE.contact_screening,
        DDE.hit_screening,
        DDE.binding_modes,
        DDE.pose_validation,
        DDE.interaction_fingerprint,
        DDE.ligand_response,
        DDE.ligand_comparison,
        DDE.cryptic_pockets,
        DDE.protein_ensemble,
        DDE.rna_ensemble,
        DDE.docking,
        DDE.pockets,
        DDE.dimensions,
        DDE.conformational_response,
        DDE.flexibility,
        DDE.kinase_conformation,
    )
}


def predict(
    task,
    *,
    checkpoint=None,
    model=None,
    num_samples=None,
    device=DEFAULT_DEVICE,
    seed=42,
    affinity_head=None,
    mapper=None,
    **inputs,
):
    """Run a single prediction. Use DDE directly to reuse the loaded sampler."""
    engine = DDE(
        checkpoint,
        model=model,
        num_samples=num_samples,
        device=device,
        seed=seed,
        affinity_head=affinity_head,
        mapper=mapper,
    )
    return engine.predict(task, **inputs)
