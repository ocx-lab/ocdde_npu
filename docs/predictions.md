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
- An explicit `checkpoint` takes precedence over `OCDDE_CHECKPOINT`.
  Otherwise OC2 checks `OC2_CHECKPOINT` and then its package directory
  for `oc2_params.pt`. Passing a loaded `model` skips checkpoint lookup.
- The CLI accepts `--checkpoint`, `--num-samples`, `--seed`, `--device` and
  `--sp-size`. Defaults are 30 attempts per ensemble, 1000 per ligand for
  gFEP affinity, 10 for the optional affinity head, seed 42, device `flagos`
  and a grid width of 1. When using direct sequence flags, put optional
  settings in `--count`, `--validate`, `--method` or `--min-valid-frames` where
  applicable. When using JSON, include task settings in the JSON object.
- A request has one seed. Each sequence and ligand combination has its
  own repeatable stream, independent of panel order. Affinity uses the
  canonical parent ligand to derive the stream.
- The geometry filter requires a valid bond fraction of at least 0.99 and
  reconstruction loss at most 0.0005. Each requested spread must retain at
  least one frame. Increase the number of attempts if filtering removes
  a spread. OCDDE also checks each reported spread against the requested
  schedule at the original sample index before filtering. Distances are in Å.

## Execution settings

OpenComplex2 owns model loading, feature construction, sampling, reconstruction
and raw diagnostics. OCDDE chooses the task's spread schedule, self-conditioning
overrides, random streams, quality filters and readout. All native predictions,
including affinity, use the same streaming adapter. Affinity keeps every
requested frame so that all ligands have equal sample counts.

```python
import ocdde as dde

engine = dde.DDE(num_samples=6, chunk_size=128)
report = engine.predict("affinity", seq="GAG", ligands=["CO", "CCO"], include_metadata=True)
print(report["run_metadata"]["requests"])
```

- For a single process, pass an OC2 model with `sp_size=1` or let OCDDE load it.
  For [SP2 on Ascend 910C](../README.md#sp2-on-ascend-910c), enter
  `dde.parallel_sampler(sp_size=2)` on all four ranks and pass its sampler
  to `DDE(model=...)` on rank zero. Only rank zero reads the CLI request,
  consumes the predictions and writes the result. All ranks run OC2.
- Use a positive `chunk_size` (`--chunk-size`) to limit the number of tokens
  processed at once in network stages that support chunking. This option
  also works with `dde.sample`.
- FlagOS uses precompiled AscendC kernels and fused QKV projections.
  Leave `compile` and `online_qkv` off. FlagOS rejects `--compile` and
  `--online-qkv`. On CPU, `--compile` enables attention compilation and
  `--online-qkv` recomputes projections per tile with a positive `--chunk-size`.
  When supplying `model=`, configure compilation at model load time.
- A custom sampler must expose `sp_size=1` and accept `options` for tasks
  with explicit options or memory controls. Merge overrides with the supplied `InferenceOptions` and
  report the effective settings in each prediction's `sampling_options`.
  Supply an `InferenceOptions` instance or its complete `dataclasses.asdict`
  representation. OCDDE checks requested fields **before** filtering and
  validates complete mappings with the installed OC2 constructor. Mappings
  with missing or extra keys are recorded as `unknown` and cannot establish
  complete replay settings.
- Forward `request_seed` and `sample_index` on each frame. Within one draw,
  DDE rejects a repeated pair before quality filtering, even if the first
  frame failed the filter. Distinct indices may have identical coordinates.
  If a wrapper omits the seed or index, DDE uses the requested seed or
  zero-based stream position for the check. It cannot detect a replay
  hidden by missing indices. These frames have `replay_complete=False`.
- Forward the original `spread` and complete atom labels for every frame.
  DDE uses `opencomplex2.parse_spread` for the schedule and checks the
  reported spread before quality filtering, including single-spread requests.
  Chain A must cover every requested residue with one-based residue numbers
  and names matching OC2's `Protein.residue_names` or `RNA.residue_names`.
  Include chain B only for a ligand request. Keep its atoms in input SMILES
  heavy-atom order, including counterions. DDE checks the chain set, residue
  labels and `Ligand.heavy_atom_names` before filtering or selecting sites.
  Keep the atom order fixed across frames. Cache keys must include the full
  inputs since different ligands can share the same atom labels.
- Supply coordinates in angstroms. Collected ensembles keep OC2's `float32`
  precision and widen the array when a retained frame needs more precision.
  An integer first frame does not truncate later fractional coordinates.

## Run metadata

Use `include_metadata=True` with `engine.predict` or `dde.predict`, or add
`--include-metadata` to `ocdde predict`. The extra `run_metadata` field includes
the task, seed, package versions, available Git commits and SHA-256 fingerprints
of each package's top-level Python sources. The source fingerprint hashes
sorted filenames, each followed by a zero byte and the binary SHA-256 of
that file. Changes under `opencomplex2/ascend/` and compiled kernels are
outside this fingerprint. Keep the submodule commit and kernel build details
for replay.
Unavailable build fields are null. The parallel sampler reports the compilation
setting used at model load time. Other injected models report null for this field.
An external affinity head that bypasses OC2 has no OC2 record or draw requests.

Each entry in `requests` describes one draw in execution order. It includes
the requested and reported seeds, grid width (`sp_size`), spread schedule, filter, A3M usage,
attempted and retained counts and the [source of the sampling options](ensembles.md#replaying-a-representative).
If settings differ across frames, the source is `mixed` and the options are
null. The reported seed is null when missing or inconsistent across frames.
The record omits raw inputs, paths, URLs and weights. Keep the original
inputs, checkpoint digest and execution environment separately for replay.

Use `condition` and `input_index` together to match requests to the original
inputs. Indices start at zero and follow the input list or mapping insertion
order, even when DDE sorts the sampling order or ranks results. For example,
`ligand_comparison` on `["CO", "CCO"]` samples `CCO` first. The first request
therefore has `condition="ligand"` and `input_index=1`.

| Prediction | `condition` | What `input_index` selects |
| --- | --- | --- |
| `affinity`, `hit_screening`, `ligand_comparison` | `ligand` | Input ligand |
| `stability`, `binding_response` | `reference`, `variant` | Parent at 0 or position in `variants` |
| `contact_screening` | `target` | Position in `sequences` |
| `target_screening` | `inhibitor`, `atp`, `adp` | Same target index for all three conditions |
| `conformational_response` | `seq_a`, `seq_b` | First chain at 0, second at 1 |
| `pockets` | `apo`, `probe` | Apo at 0 or position in `ocdde.pockets.PROBES` |
| `ligand_response` | `holo`, `apo` | Same input at 0 for both conditions |
| Other single-input predictions | `sequence` or `holo` | Sole input at 0 |

## Optional alignments

Omit `a3m` for query-only sampling. For a single protein or RNA, supply an
unpaired A3M file with a matching uppercase query. Use lowercase insertions
only in hit rows. Pass a path to `DDE(a3m=path)`,
an individual prediction method, `ocdde.predict` or `ocdde.sample`.
A per-call path overrides the engine default.
Repeated draws for that sequence reuse the same path across ligand and
probe conditions. An external affinity head manages its own inputs and
does not accept `a3m`.

```sh
ocdde predict protein_ensemble --seq GAGGAG --a3m query.a3m
ocdde predict affinity --seq GAGGAG --ligand CCO --a3m query.a3m
```

For distinct sequences use a mapping keyed by **full uppercase sequence**,
including the reference and every resolved variant. Use `None` in Python or
`null` in JSON for a sequence with no alignment. Missing keys or a shared
path argument for a multi-sequence task raise an error before sampling.

```python
result = engine.stability("GAG", ["A2G"], a3m={"GAG": "parent.a3m", "GGG": None})
```

In a CLI request, supply a mapping in the JSON object. For one sequence use
either the JSON `a3m` field or `--a3m`. Paths are relative to the working
directory. Input files remain local.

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

For existing ensembles or native-contact fractions, use the
[offline stability functions](tasks.md#stability).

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
molecular graph. Check `stereochemistry_match` before using the SDF for
downstream chemistry. PDB readers differ
in how they handle repeated CONECT entries and formal charges. Order follows
the retained frames. No confidence ranking is implied. Full frames are
spooled to a temporary file during selection and removed when the call finishes.
Use `sample_index` and `sample_seed` to [replay the original prediction](ensembles.md#replaying-a-representative).

Every docking and binding-mode export checks the specified tetrahedral
and E/Z configurations after reading back the 3D SDF, even with
`validate=False`. The value is `true` for agreement, `false` for a mismatch
and `null` if no supported stereochemistry was specified. The SDF stores
`OCDDE_INPUT_SMILES` and `OCDDE_STEREOCHEMISTRY` (`match`, `mismatch` or
`unspecified`). A mismatch is also flagged in the SDF title. The exported
coordinates remain as predicted after alignment. A mismatch means a 3D
reader may interpret the pose as a different stereoisomer.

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
