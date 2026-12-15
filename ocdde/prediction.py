"""End-to-end predictions from sequences, ligands and supplied variants."""

from dataclasses import asdict
from functools import partial

from . import ligands as ligand_tasks
from ._complex import complexes
from ._geometry import _measure, _parse_ligand
from ._heads import map_pockets, score_head
from ._inputs import panel
from ._kincore import ADP, ATP, KinCoRe
from ._provenance import RunMetadata
from ._responses import probe_scores, rank_variants, reference_cleft, response, size_profile
from ._validation import normalize_sequence, positive, stream_seed, validate_seed
from .affinity import _predictions, _series
from .ensembles import cryptic_pockets, protein_ensemble, rna_ensemble
from .gfep import _cleft_indices, cleft_distances, cleft_shift
from .kinase import reverse_screen
from .modes import binding_modes, pose_validation
from .parallel import _Coordinator
from .sampling import (
    DEFAULT_DEVICE,
    _check_online_qkv,
    _collect,
    _compile_flag,
    _execution_options,
    _frames,
    _load_model,
    _panel_alignments,
)
from .screening import screen
from .stability import _compare_contacts, _native_contacts
from .structure import aligned_rmsf


def _check_bins(bins):
    if positive(bins, "bins") < 2:
        raise ValueError("At least two bins are required")


class DDE:
    """Run task protocols and readouts with one local OpenComplex2 model.

    The harness accepts an existing model or lazily loads one on first use.
    Reuse the instance for sequential calls. Use predict(..., include_metadata=True)
    to record the sampler build and settings for a task.
    """

    def __init__(
        self,
        checkpoint=None,
        *,
        model=None,
        device=DEFAULT_DEVICE,
        num_samples=None,
        seed=42,
        a3m=None,
        affinity_head=None,
        mapper=None,
        chunk_size=None,
        online_qkv=False,
        compile=None,
    ):
        validate_seed(seed)
        if num_samples is not None:
            positive(num_samples, "num_samples")
        if model is not None and checkpoint is not None:
            raise ValueError("Supply either model or checkpoint")
        if model is not None and compile is not None:
            raise ValueError(
                "Set compile when loading a model. An injected model is already loaded"
            )
        self._execution = _execution_options(chunk_size, online_qkv)
        if isinstance(model, _Coordinator):
            device = model.device
            self._compile = model.compile
        else:
            self._compile = _compile_flag(device, compile) if model is None else None
        if model is None:
            _check_online_qkv(device, online_qkv)
        self._trace = None
        self.checkpoint = checkpoint
        self.device = device
        self.a3m = a3m
        self.num_samples = num_samples
        self.seed = seed
        self._model = model
        self._affinity_head = affinity_head
        self._mapper = mapper

    @property
    def model(self):
        if self._model is None:
            self._model = _load_model(self.checkpoint, self.device, self._compile)
        return self._model

    def _panel_draw(self, a3m, sequences):
        paths = _panel_alignments(self.a3m if a3m is None else a3m, sequences)
        return partial(self._draw, a3m=paths)

    def _draw(
        self,
        seq,
        *,
        stream=False,
        ligand=None,
        a3m=None,
        stream_key=None,
        num_samples=None,
        input_index=0,
        condition=None,
        **options,
    ):
        # Tie the random stream to the physical inputs, independent of panel order.
        seed = stream_seed(
            self.seed, stream_key if stream_key is not None else f"{seq}:{ligand or ''}"
        )
        num_samples = num_samples or self.num_samples or 30
        start_request = None
        if self._trace is not None:
            start_request = partial(
                self._trace.start,
                input_index=input_index,
                condition=condition or ("holo" if ligand is not None else "sequence"),
            )
        frames = _frames(
            seq,
            model=self.model,
            a3m=self.a3m if a3m is None else a3m,
            num_samples=num_samples,
            start_request=start_request,
            **self._execution,
            seed=seed,
            ligand=ligand,
            **options,
        )
        return frames if stream else _collect(frames, seq, num_samples, ligand)

    def _require_samples(self, minimum):
        if self.num_samples is not None and self.num_samples < minimum:
            raise ValueError(f"This task requires num_samples of at least {minimum}")

    def predict(self, task, *, include_metadata=False, **inputs):
        """Dispatch only public prediction methods."""
        if task not in TASKS:
            raise ValueError(f"Unknown prediction {task!r}. Choose from {', '.join(TASKS)}")
        if type(include_metadata) is not bool:
            raise ValueError("include_metadata must be a boolean")
        if not include_metadata:
            return getattr(self, task)(**inputs)
        previous = self._trace
        self._trace = RunMetadata()
        try:
            result = getattr(self, task)(**inputs)
            result["run_metadata"] = self._trace.report(task, self.seed, self._compile)
            return result
        finally:
            self._trace = previous

    def affinity(self, seq, ligands=None, *, ligand=None, method="gfep", a3m=None):
        """Rank a ligand series or summarize a single complex."""
        if method not in ("gfep", "head"):
            raise ValueError("Choose gfep or head")
        seq = normalize_sequence(seq)
        if (ligands is None) == (ligand is None):
            raise ValueError("Supply ligand or ligands")
        parsed = _series(ligands if ligand is None else ligand)
        a3m = self.a3m if a3m is None else a3m
        if method == "head":
            if a3m is not None:
                raise ValueError("The external affinity head does not accept a3m")
            return score_head(self._affinity_head, seq, parsed, self.num_samples or 10, self.seed)
        num_samples = self.num_samples or 1000
        ensembles = []
        for i, molecule in enumerate(parsed):
            frames = self._draw(
                seq,
                input_index=i,
                condition="ligand",
                ligand=molecule.smiles,
                stream_key=molecule.parent,
                stream=True,
                a3m=a3m,
                spread="low",
                num_samples=num_samples,
            )
            ensembles.append(_measure(frames, molecule, len(seq), num_samples))
        results = _predictions(parsed, ensembles)
        return dict(
            mode="relative_potency" if len(results) > 1 else "geometry_only",
            results=[asdict(r) for r in results],
        )

    def stability(self, seq, variants, *, a3m=None):
        """Rank supplied variants by the shift in native-contact occupancy."""
        seq = normalize_sequence(seq)
        variants = panel(variants, reference=seq)
        if len(seq) < 3:
            raise ValueError("Need at least three residues for non-adjacent native contacts")
        self._require_samples(2)
        draw = self._panel_draw(a3m, [seq, *variants.values()])
        native = _native_contacts(draw(seq, condition="reference"))
        rows = []
        for i, (name, value) in enumerate(variants.items()):
            scores = _compare_contacts(native, draw(value, input_index=i, condition="variant"))
            rows.append(dict(variant=name, **scores))
        return dict(results=rank_variants(rows))

    def binding_response(self, seq, variants, ligand, *, pairs=None, a3m=None):
        """Compare ligand-bound cleft geometry with a common reference."""
        seq = normalize_sequence(seq)
        variants = panel(variants, reference=seq)
        if len(seq) < 6 or any(len(value) != len(seq) for value in variants.values()):
            raise ValueError("Use matched sequences of at least six residues for cleft comparisons")
        parsed = _parse_ligand(ligand)
        draw = partial(
            self._panel_draw(a3m, [seq, *variants.values()]), ligand=ligand, self_cond_iters=2
        )
        if pairs is None:
            self._require_samples(2)
            method = "reference_nearest_ca"
            pairs, reference, support = reference_cleft(
                draw(seq, stream=True, condition="reference"), len(seq), parsed
            )
        else:
            _cleft_indices(pairs, len(seq))
            method = "specified_pairs"
            support = None
            reference = cleft_distances(draw(seq, site="CA", condition="reference").sites(), pairs)
        rows = []
        for i, (name, value) in enumerate(variants.items()):
            distances = cleft_distances(
                draw(value, site="CA", input_index=i, condition="variant").sites(), pairs
            )
            rows.append(dict(variant=name, **cleft_shift(reference, distances)))
        return dict(method=method, pairs=pairs, pocket_support=support, results=rank_variants(rows))

    def target_screening(self, sequences, ligand, *, min_valid_frames=1, a3m=None):
        """Rank kinase targets against automatic ATP and ADP references."""
        positive(min_valid_frames, "min_valid_frames")
        if min_valid_frames > (self.num_samples or 30):
            raise ValueError("min_valid_frames cannot exceed num_samples")
        targets = panel(sequences)
        draw = self._panel_draw(a3m, targets.values())
        _parse_ligand(ligand)
        annotator = KinCoRe()

        def condition(label, smiles):
            generate = partial(draw, stream=True, ligand=smiles, self_cond_iters=2, condition=label)
            return {
                name: annotator.records(generate(seq, input_index=i))
                for i, (name, seq) in enumerate(targets.items())
            }

        return reverse_screen(
            condition("inhibitor", ligand),
            condition("atp", ATP),
            condition("adp", ADP),
            min_valid_frames=min_valid_frames,
        )

    def contact_screening(self, sequences, ligand, *, min_valid_frames=2, a3m=None):
        """Rank proteins for one ligand by the consistency of atom contacts."""
        targets = panel(sequences)
        draw = self._panel_draw(a3m, targets.values())
        parsed = _parse_ligand(ligand)
        pairs = ((name, seq, parsed) for name, seq in targets.items())
        return screen(
            draw, pairs, attempts=self.num_samples or 30, min_valid_frames=min_valid_frames
        )

    def hit_screening(self, seq, ligands, *, min_valid_frames=2, a3m=None):
        """Rank a ligand panel for one protein by contact consistency."""
        seq = normalize_sequence(seq)
        pairs = ((None, seq, parsed) for parsed in _series(ligands))
        return screen(
            partial(self._draw, a3m=a3m),
            pairs,
            attempts=self.num_samples or 30,
            min_valid_frames=min_valid_frames,
        )

    def docking(self, seq, ligand, *, count=5, validate=False, a3m=None):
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
            seq, a3m=a3m, ligand=ligand, spread=("static", "low"), quality="geometry", stream=True
        )
        return complexes(frames, len(seq), ligand, count, self.seed, validate=validate)

    def binding_modes(self, seq, ligand, *, count=5, a3m=None):
        """Group sampled complexes by binding site and ligand pose."""
        self._require_samples(2)
        return binding_modes(partial(self._draw, a3m=a3m), seq, ligand, count=count, seed=self.seed)

    def pose_validation(self, seq, ligand, *, a3m=None):
        """Check ligand geometry and receptor clashes across sampled poses."""
        self._require_samples(2)
        return pose_validation(partial(self._draw, a3m=a3m), seq, ligand)

    def interaction_fingerprint(self, seq, ligand, *, a3m=None):
        """Estimate per-residue frequencies of protein–ligand interactions."""
        return ligand_tasks.interaction_fingerprint(partial(self._draw, a3m=a3m), seq, ligand)

    def ligand_response(self, seq, ligand, *, a3m=None):
        """Compare the receptor with and without a ligand."""
        self._require_samples(2)
        return ligand_tasks.ligand_response(partial(self._draw, a3m=a3m), seq, ligand)

    def ligand_comparison(self, seq, ligands, *, a3m=None):
        """Compare interaction patterns and pocket geometry across ligands."""
        self._require_samples(2)
        return ligand_tasks.ligand_comparison(partial(self._draw, a3m=a3m), seq, ligands)

    def cryptic_pockets(self, seq, *, count=5, a3m=None):
        """Find candidate sites that open and close in ligand-free samples."""
        self._require_samples(2)
        return cryptic_pockets(partial(self._draw, a3m=a3m), seq, count=count)

    def protein_ensemble(self, seq, *, count=5, a3m=None):
        """Cluster protein conformations and export representative structures."""
        return protein_ensemble(partial(self._draw, a3m=a3m), seq, count=count, seed=self.seed)

    def rna_ensemble(self, seq, *, count=5, a3m=None):
        """Cluster RNA conformations and export representative structures."""
        return rna_ensemble(partial(self._draw, a3m=a3m), seq, count=count, seed=self.seed)

    def pockets(self, seq, *, method="probe", a3m=None):
        """Score residues by mean probe contact and report probe-induced changes."""
        if method not in ("probe", "mapper"):
            raise ValueError("Choose probe or mapper")
        seq = normalize_sequence(seq)
        if len(seq) < 2:
            raise ValueError("Need at least two residues for a probe response")
        self._require_samples(2)
        draw = partial(
            self._draw, a3m=a3m, spread="static", quality=method, self_cond_iters=2, condition="apo"
        )
        if method == "mapper":
            return map_pockets(draw, seq, self._mapper, attempts=self.num_samples or 30)
        return probe_scores(draw, seq)

    def dimensions(self, seq, *, bins=220, a3m=None):
        """Estimate Cα radius of gyration and P(r) for a disordered protein."""
        _check_bins(bins)
        seq = normalize_sequence(seq)
        if len(seq) < 2:
            raise ValueError("Need at least two residues for a pair distribution")
        self._require_samples(3)
        ensemble = self._draw(seq, a3m=a3m, spread="idp", quality="geometry", site="CA")
        return size_profile(ensemble, bins)

    def conformational_response(self, seq_a, seq_b, *, bins=220, a3m=None):
        """Compare folded constructs by changes in Rg, P(r) and structural EMD."""
        _check_bins(bins)
        a, b = normalize_sequence(seq_a), normalize_sequence(seq_b)
        if min(len(a), len(b)) < 2:
            raise ValueError("Need at least two residues per sequence for pair distributions")
        draw = partial(self._panel_draw(a3m, [a, b]), quality="geometry", site="CA")
        return response(
            draw(a, input_index=0, condition="seq_a"),
            draw(b, input_index=1, condition="seq_b"),
            bins,
            self.seed,
        )

    def flexibility(self, seq, *, polymer=None, a3m=None):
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
        ensemble = self._draw(
            seq, a3m=a3m, rna=rna, spread="medium_high" if rna else "low", site=site
        )
        return dict(site=site, **aligned_rmsf(ensemble.sites(site), core="auto"))

    def kinase_conformation(self, seq, *, a3m=None):
        """Estimate KinCoRe state occupancies including unassigned frames."""
        seq = normalize_sequence(seq)
        annotator = KinCoRe()
        return annotator.conformations(self._draw(seq, a3m=a3m, spread="static", stream=True))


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
    a3m=None,
    affinity_head=None,
    mapper=None,
    chunk_size=None,
    online_qkv=False,
    compile=None,
    include_metadata=False,
    **inputs,
):
    """Run a single prediction. Use DDE directly to reuse the loaded sampler."""
    engine = DDE(
        checkpoint,
        model=model,
        num_samples=num_samples,
        device=device,
        seed=seed,
        a3m=a3m,
        affinity_head=affinity_head,
        mapper=mapper,
        chunk_size=chunk_size,
        online_qkv=online_qkv,
        compile=compile,
    )
    return engine.predict(task, include_metadata=include_metadata, **inputs)
