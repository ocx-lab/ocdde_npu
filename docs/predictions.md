# Prediction reference

Pass these fields as method arguments on a `DDE` instance, as keyword
arguments to `ocdde.predict(task, **fields)`, or as a JSON object to
`ocdde predict TASK request.json`. Python results contain NumPy arrays.
The CLI serializes arrays as lists and missing values as `null`.

## Inputs and defaults

- Use standard one-letter residues. Positions start at one. A ligand is a
  SMILES string. Give explicit stereochemistry when known.
- `variants` accepts a single string, a list, or a mapping from names to
  strings. Use full variant sequences for insertions and deletions.
  Substitutions use the original residue, one-based index and replacement,
  such as `A2G`. Separate multiple substitutions in one variant with commas.
  For example, `{"seq":"GAGGAG","variants":{"one":"A2G","two":"A2G,A5G"}}`.
  All edits refer to the supplied parent. Omit the parent from the panel.
- Set `checkpoint` or `OCDDE_CHECKPOINT` once, or pass an already loaded
  `model`. The CLI accepts `--checkpoint`, `--num-samples`, `--seed` and
  `--device`. Defaults are 30 attempts per ensemble, 1000 per ligand for
  gFEP affinity, 10 for the optional affinity head, seed 42 and device `flagos`.
  Use `cpu` for CPU inference. When using direct sequence flags, put optional
  settings in `--count`, `--validate`, `--method` or `--min-valid-frames` where
  applicable. When using JSON, include task settings in the JSON object.
- A request has one seed. Each sequence and ligand combination has its
  own repeatable stream, independent of panel order. Affinity uses the
  canonical parent ligand to derive the stream.
- The geometry filter requires a valid bond fraction of at least 0.99 and
  reconstruction loss at most 0.0005. Each requested spread must retain at
  least one frame. Increase the number of attempts if filtering removes
  a spread. Distances are in Å.

## Contact consistency

Use `contact_screening(sequences, ligand)` for multiple proteins and one
ligand. Pass a list of distinct protein sequences or a mapping of names
to sequences. This works without kinase annotations or nucleotide controls.
Use `hit_screening(seq, ligands)` to apply the same measure to one protein
and a list of distinct ligand SMILES. The latter direction is exploratory.

Each protein–ligand pair uses the low spread, two self-conditioning
iterations and the geometry filter. For each retained pose, OCDDE records
protein and parent-ligand heavy-atom pairs strictly closer than 4 Å.
It excludes terminal OXT. Atom indices stay fixed across poses. The
`score` averages the Jaccard similarity over all unordered pairs of poses.
For each pair, divide the size of the contact intersection by the size
of the contact union. Two empty sets contribute
zero. Contact-free poses remain in the denominator.

The result includes `attempted_per_pair` and `min_valid_frames`. Pairs
below this minimum (default 2) go into `excluded` with their retained counts.
An empty `results` list means no pair qualified. Each ranked row includes
`smiles`, optional `target`, `score`, `rank`, `retained`, `contact_frames`
and `mean_contacts` per retained pose. Higher scores indicate more consistent
contacts. Ties share average ranks. Treat scores as a structural screen.
Neither activity nor affinity follows from contact consistency alone.

## Relative scores

### affinity(seq, ligands)

Supply related SMILES in `ligands`, or one SMILES as `ligand`. Results stay
in input order. Each row in `results` includes `smiles`, `mean_matched_contact`,
`mean_clearance`, `relative_score` and `rank`. Higher scores rank first.
Ties share the minimum rank. A single ligand returns `mode="geometry_only"`
and null score and rank. Use at least two distinct parents for
`mode="relative_potency"`. Changing the panel changes the shared reference.
This is the default `method="gfep"`. See the
[scoring definition](../README.md#affinity-scoring).

### stability(seq, variants)

Sample the parent once and reuse its weighted native contacts and eight
state boundaries for all variants. Missing contacts retain their weight
in the denominator. Insertions incur a length correction. The parent needs
at least two frames and a contact between nonadjacent residues.

Equal-length sequences use fixed positions, including repeated residues.
At a substitution, only shared backbone atoms and Cβ can retain contacts.
Unchanged residues retain their full heavy-atom correspondence. When the
length changes, OCDDE aligns identical sequence blocks. Repeats can make
the placement of an insertion or deletion ambiguous.

Each row in `results` identifies the `variant` and includes `score`, `rank`,
`mean_reference_q`, `mean_variant_q`, `edges` and `shift`. Higher scores rank
as more stable. Variant and kinase rankings use average ranks for ties.

### binding_response(seq, variants, ligand)

Use matching residue positions and equal sequence lengths of at least six.
The default `reference_nearest_ca` method is exploratory. A reference frame
supports contact when at least two distinct residues have a heavy atom
within 4.5 Å of a parent ligand heavy atom. Counterions are excluded.
OCDDE selects the six Cα sites with the smallest mean distance to the
ligand across these frames. At least half of all reference frames, with
a minimum of two, must support contact with at least two of those six
sites. Otherwise the call stops before sampling variants.

`pocket_support` reports the number and fraction of supporting frames,
the total and required frame counts and the contact criteria. These are
geometric checks with no calibration to binding probability. Inspect the
returned one-based `pairs`. The pairing maximizes total mean Cα span.
Passing three established pairs with `pairs=[[...], ...]` selects
`specified_pairs`, skips automatic selection and returns null for
`pocket_support`.

All reference frames contribute to the mean spans and lower-quartile
distance thresholds. The same positions and thresholds apply to all
variants. Three strict below-threshold indicators give eight states.
Each row reports both occupancies, `thresholds`, per-state `shift` and its
negative mean as `score`. Results use descending scores. Interpret this as
a relative structural response. Its sign alone cannot establish a change
in affinity, resistance or free energy.

### target_screening(sequences, ligand)

Use a list of kinase sequences or a mapping of target names to sequences.
OCDDE samples each target with the supplied ligand, ATP and ADP. KinCoRe
provides the three structural indicators. Each condition uses its own
panel-wide upper quartile for APE10_DFG4. A missing distance leaves that
indicator off. The score compares the smoothed occupancy of the Type II
state (Spine-out, Saltbr-in and distance at or below the cutoff) with an
equal ATP/ADP reference. The output contains `thresholds`, ranked
`results` with target, score and rank, and `frame_counts[condition][target]`
for `inhibitor`, `atp` and `adp`. Each entry reports `total`, `valid`,
`skipped` and `with_distance` counts. Use multiple targets for a ranking.

OCDDE excludes `Spine-none` and `Saltbr-none` from both distance quartiles
and occupancies. `Saltbr-na` is a valid label with the salt bridge bit off.
Set `min_valid_frames` to require more than the default of one valid frame
per target and condition. If a target falls short, processing stops before
the next target. The error identifies the target, condition and counts.
One valid frame is the computational minimum. Check sampling stability
before interpreting a rank.

## Structures and residue profiles

- [Protein and RNA ensembles and cryptic pockets](ensembles.md) describes
  `protein_ensemble(seq)`, `rna_ensemble(seq)` and `cryptic_pockets(seq)`.
- [Binding modes and geometry checks](modes.md) covers
  `binding_modes(seq, ligand)`, `pose_validation(seq, ligand)` and the
  optional `validate=True` in `docking`.
- [Interactions and responses](ligands.md) details
  `interaction_fingerprint(seq, ligand)`, `ligand_response(seq, ligand)`
  and `ligand_comparison(seq, ligands)`.

### docking(seq, ligand)

The sampler cycles through static and low spreads. After geometry filtering,
OCDDE aligns each receptor to the first retained frame and clusters the
parent ligand heavy atoms. Counterions do not affect pose selection at fixed
parent coordinates. The exported structures retain all fragments. OCDDE
selects up to `count` representatives (default 5).
Each item in `complexes` contains the zero-based retained frame `index` and
`pdb` text for that same protein and ligand, chains A and B. The matching
`ligand_sdf` record uses the aligned chain B coordinates and the input
molecular graph. Use the SDF for downstream chemistry. PDB readers differ
in how they handle repeated CONECT entries and formal charges. Order follows
the retained frames. No confidence ranking is implied. Full frames are
spooled to a temporary file during selection and removed when the call finishes.

```python
from pathlib import Path

result = engine.docking("GAGGAG", "CCO", count=2)
for item in result["complexes"]:
    Path(f"complex_{item['index']}.pdb").write_text(item["pdb"])
    Path(f"ligand_{item['index']}.sdf").write_text(item["ligand_sdf"])
```

### pockets(seq)

OCDDE samples the apo receptor and four fixed probes on the static spread.
Each frame must have a valid bond fraction above 0.99. The apo ensemble
needs at least two retained frames. Each residue receives a smooth contact
value based on its closest heavy-atom surface gap for each probe and frame.
The `mean_probe_contact` score averages frames within each probe and then
weights probes equally. Higher values mean more frequent or closer contacts.
The scores are exploratory and have no probability calibration.

Results include `positions`, `scores`, `by_probe`, `probe_frames`, bond and
geminal `response` and apo `packing`. To apply a separately trained classifier
with an existing cavity graph, use the [pocket analysis](tasks.md#pockets).
For automatic graph generation, see the optional Mapper below.

### dimensions(seq)

For a disordered protein, the three spreads of the IDP preset have equal
mass after geometry filtering. Return `frames`, mean, root-mean-square and
standard error of Cα radius of gyration (`mean_rg`, `rms_rg`, `se_rg`), plus
bin centres `r` and the area-normalized Cα pair distribution `pr`. Use at least
two residues. Both size tasks default to 220 one-Å bins, with overflow
included in the last bin.

### conformational_response(seq_a, seq_b)

Compare related folded proteins with the low spread and geometry filtering.
Use all Cα positions for each chain's size and pair distribution. Results give
`mean_rg_a`, `mean_rg_b`, `delta_rg`, `r` and `delta_pr`. Differences are B
minus A. Use [pair_shift](tasks.md#saxs_shift) on heavy atoms for the separate
all-heavy-atom comparison.

The `emd` value is the mean optimally matched, rotation-aligned RMSD. Equal
lengths use position-wise correspondence. Different lengths use identical
sequence blocks. Repeats can make this correspondence ambiguous. The output
reports `matched_sites` and `emd_frames`. If fewer than three sites match,
`emd` is null. If frame counts differ, a seeded subset of the larger ensemble
matches the smaller count without replacement.

### flexibility(seq)

Protein uses Cα and the low spread. RNA uses C1′ and the medium-high spread.
A sequence containing U defaults to RNA. Set `polymer="rna"` for RNA made
only of A, C and G. At least three residues and two frames are needed.
OCDDE estimates an invariant core and fits frames on it. Results include
`site`, one-based `core` positions, `rmsf` for each residue, `mean_rmsf` and
`median_core_rmsd`.

### kinase_conformation(seq)

Sample the kinase on the static spread. Return `frames`, state `counts` and
`occupancies` for eight named states and `unassigned`. All frames contribute
to the denominator. A missing or invalid annotation raises an error.

## Kinase setup

Install the official KinCoRe standalone 3 distribution with its HMMs and
Python dependencies and put HMMER's `hmmsearch` on PATH. Use a trusted
installation path without spaces or shell characters. Set
`OCDDE_KINCORE` to its directory or `kinase_state.py`, or put that script
on PATH. Set `OCDDE_KINCORE_PYTHON` if the tool uses a different Python
environment. Choose a complete kinase domain that the tool can annotate.

Both kinase predictions call the tool on chain A of each frame in a
temporary directory. The tool must emit one `Labels` line per frame and
a matching `Distances` line for each usable screening frame. Temporary files
are removed after each frame. To work with existing annotations directly,
use [kinase_states](tasks.md#kinase_states) or [reverse_screen](tasks.md#reverse_screen).

## Optional trained readouts

OCDDE ships neither fitted coefficients nor a trained affinity head.
Requesting either method without its dependencies raises an error.
The two default methods remain available independently.

### Binding-site Mapper

Use `engine.pockets(seq, method="mapper")` or `--method mapper` with
fpocket 4.0 on PATH. Alternatively, set `OCDDE_FPOCKET` to the executable.
Provide the trained readout once with `DDE(mapper=params)` or set
`OCDDE_MAPPER` to a local JSON file containing only `coefficients`
(16 numbers) and `intercept` (one number).

Mapper keeps frames with a valid bond fraction in (0.99, 1] and a finite
solver loss in [0, 1). The default probe readout retains its bond-only
filter. Mapper requires at least two retained apo frames and at least
one per probe. It runs fpocket
once per retained ligand-free frame in a temporary directory, averages the
cavity graph and builds 16 features. The first eight columns are the four
probes in `ocdde.pockets.PROBES` order, each with bond and geminal responses.
The next eight propagate these responses through the cavity graph. Both
blocks use within-protein normalization before propagation and log1p after
it. The packing column of the 17-feature analysis is omitted.

The output adds `apo_frames`, `features` and `frame_counts`. Each entry
in `frame_counts` is keyed by `apo` or the probe SMILES and reports
`attempted`, `retained` and `dropped` counts. Its `scores` are fitted logits
minus the log of the sum of predicted positive probabilities for the receptor.
Use a readout fitted with the same probe order, graph and feature definition.
See [offline fitting](tasks.md#pockets) for fitting on your own labelled inputs.

### Affinity head

This adapter is available in Python. Supply a callable once using
`engine = DDE(affinity_head=predictor)`, then call
`engine.affinity(seq, ligands, method="head")`.
The adapter calls `predictor(seq, smiles, num_samples=n, seed=seed)` for
each ligand. The callable owns its model and any required preprocessing.
It must return a one-dimensional array of exactly `n` finite scores, with
larger values corresponding to stronger binding. The standard sampler
checkpoint alone does not provide this callable.

The default is ten predictions per complex. Override this with the engine's
`num_samples`. Each row in `results` contains the original `smiles`, the
arithmetic mean `score` and its descending `rank` in the supplied panel.
Ties share the minimum rank. A single ligand has a score and no rank.
Scale and calibration depend on the supplied predictor.
