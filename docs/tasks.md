# Analysis and compatibility reference

For predictions starting with sequences, see the
[prediction reference](predictions.md). Use `ocdde.analysis` for the
precomputed inputs below. You can call `analysis.run(task, **fields)`,
use `ocdde analysis TASK request.json` or pipe an object to
`ocdde analysis TASK -`. These routes never run a sampler.

The original `ocdde.run(task, **fields)` and `ocdde run TASK request.json`
interfaces also accept the legacy `sequence` schemas in this document.
The per-task sampling settings below apply to those compatibility calls.
Both CLIs return JSON. Python returns dictionaries with NumPy arrays.

For contact consistency, pose checks, reference recovery, sampling
curves and ensemble fidelity, see [additional offline analyses](#additional-offline-analyses).

## Conventions

- With `sequence`, pass `--checkpoint PATH` on the command line. In Python,
  pass exactly one of `checkpoint` or a loaded `model`. Use a single protein
  with standard one-letter residues, or A, C, G and U for RNA. Each `ligand`
  is a SMILES string. Positions in sequences start at one.
- Without `sequence`, omit model and sample-count options. Supply the
  precomputed fields below. You control the quality filtering and alignment
  of these inputs. No sampler import or network connection is needed.
- Coordinates have shape `[frames, sites, 3]` in Å. Site order must be stable
  across frames. Use matching residue or atom orders for comparisons.
  `regimes` gives one spread label per frame. If omitted for a coordinate
  trace, each frame has equal weight.
- Defaults are `--seed 42`, `--device flagos` and `--num-samples 30` per
  ensemble, except for affinity, which uses 1000 attempts per ligand.
  The sampler cycles through the requested spreads. Each additional
  ensemble gets the next seed, except in affinity, where the ligand
  determines its stream. Keep variant order stable for repeated runs.
- The geometry filter keeps frames with a valid bond fraction of at least
  0.99 and a reconstruction loss of at most 0.0005. Each requested spread
  must retain a frame. Small requests can fail this check. Inspect the
  reported counts and increase the sample count if needed.
- For access to generated coordinates in Python, use
  `dde.sample(sequence, model=model, num_samples=n)`. Its `Ensemble` exposes
  `xyz`, `atoms`, `regimes`, `sites("CA")` and `heavy(chain="A")`. The last
  method returns an atom record tuple and a coordinate array. The array
  may share memory with `xyz`. Copy it before editing. Chain A holds the
  polymer and chain B holds the optional ligand.
- `dde.sample` accepts spread codes, comma-separated names and ordered
  mixtures such as `spread=("idp", "low")`. A repeated entry in the cycle
  repeats sampling at that spread. The quality check requires a retained
  frame for each distinct spread after expanding presets.

## Ligand analyses

### affinity

Supply `sequence` and `ligands`, a SMILES string or list. The
[affinity guide](../README.md#affinity-scoring) describes the scoring
rule and the shorter CLI. The named task returns a `results` list in input
order. One ligand gives contact and clearance summaries. Two or more
distinct parents give a relative score and rank. Ranking compares scores
rounded to 12 decimal places. Ties share the best rank in the group.
Reported scores retain full precision.

For precomputed inputs, supply `ligands`, `contacts` of shape
`[ligands, frames, residues]`, and `matched` and `clearance` of shape
`[ligands, frames]`. Use the same receptor and equal frame counts.
`contacts` holds the maximum contact per residue. A surface gap g in Å gives
a contact of exp(−4 max(g, 0)²). `matched` averages the strongest eligible
contact over ligand heavy atoms, requiring complementary polar partners for
polar atoms. `clearance` is the minimum distance divided by the corresponding
sum of radii. See `ocdde.score_affinity` for the Python interface.

### poses

Supply `sequence` and `ligand`. The default `mode="multipocket"` combines
static and low spreads. Use `mode="altloc"` for static alone. After geometry
filtering, fit receptor Cα atoms to the first retained frame. The result
contains zero-based `indices` into the retained pool and aligned heavy-atom
`ligand_xyz` for the largest connected fragment. If the pool exceeds
`count` (default 1000), k-means selects
the closest member of each cluster to its centre.

`analysis.representatives` reads the SMILES stored by `dde.sample`.
For an ensemble constructed without this metadata, pass `ligand=smiles`
to identify the parent. Without a molecular graph, all chain B heavy
atoms participate.

Optional `references` have shape `[reference poses, ligand atoms, 3]` in
that same receptor frame. Supply `permutations` as rows of allowed zero-based
atom orders, including the identity if allowed. The default is identity only.
For salts, use parent atoms in SMILES order. The compatibility command
also accepts full-formulation references and permutations that keep
the parent fragment intact. It strips the other fragments before scoring.
The fit uses the full receptor. For pocket-specific fits or other atom
correspondences, supply a precomputed `rmsd` matrix with one row per
reference and one column per candidate.

A hit requires RMSD strictly below `cutoff` (default 2 Å). `complete` allows
a candidate to match several references. `distinct_complete` requires a
separate candidate for each. With sampled poses these fields appear under
`recovery`. With a supplied matrix they appear at the top level.

### pockets

Supply `sequence` to measure a receptor alone and with each of four probes.
The static spread and a valid bond fraction strictly above 0.99 apply to
all five ensembles. Optional `probe_samples` specifies four attempt counts
in the order of `ocdde.pockets.PROBES`. The apo count uses `num_samples`.
At least two apo frames must pass filtering to estimate the variance
of geminal distances. If fewer survive, the calculation stops before
sampling any probes. Each probe then runs separately against the same
retained apo ensemble.

The result gives `response` of shape `[residues, 4, 2]` for bond and geminal
distance changes and `packing` of length L for L residues. To obtain the
17-column feature matrix, supply one of the following.

- `graph` is a symmetric nonnegative L × L cavity matrix with a zero diagonal.
- `centers` contains one list per retained apo frame in the same coordinates
  and order. Each cavity in a list holds its fpocket alpha sphere centres as
  XYZ triplets. Use an empty list for a frame with no cavities.

For precomputed analysis, supply `response` and `graph` for the 16 Mapper
features. Including `packing` appends a normalized packing column for the
original 17 features. A `classifier` with the matching number of
`coefficients` and a scalar `intercept` adds
within-receptor `scores`. Fit it separately using `dde.analysis.fit_pocket(features,
labels)` with both binary classes from training receptors. Keep evaluation
receptors separate. The package includes no trained coefficients.

## Dimensions and conformations

### dimensions

Supply `sequence` for a disordered chain. The sampler uses the three IDP
spreads with geometry filtering. Alternatively supply `ca` and optional
`regimes`. Each spread has equal mass, distributed uniformly among its
retained frames. The output includes the retained frame count, arithmetic
mean `mean_rg`, root mean square `rms_rg` and sampling standard error
`se_rg` of the mean based on the total mixture variance. All radii use
equal Cα weights. With one frame the standard error is null.

### idr_shift

Supply `sequence` and `variants`, an object mapping names to full sequences.
Use one parent per request. For precomputed input, supply a `parent` record
with `ca` and optional `regimes`, and a `variants` mapping with one such
record per variant. Python also accepts `Ensemble` values.

The same mixture as in `dimensions` gives variant minus parent `delta_rg`.
The 95% conformational interval uses `repeats` bootstrap replicates (default
2000). Each replicate draws the total retained count with replacement using
the mixture weights. All variants share the same parent draw. The `delta_pr`
curve contains the first 110 bins after normalizing each Cα pair distribution
over 220 bins.

### saxs_shift

Supply `sequence` and a second full sequence as `variant`. Both use low
spread and geometry filtering. For precomputed input, supply heavy-atom
coordinates as `reference` and `variant`, with optional `reference_weights`
and `variant_weights`. The two constructs can have different atom counts.

Use `bins` (default 100) one-Å bins and collect overflow in the last bin.
The output gives bin centres `r`, both trapezoid-normalized distance
distributions and their variant minus reference difference `delta_pr`.
This geometric calculation does not simulate a scattering intensity curve.

### rna_rmsf

Supply an RNA `sequence` for medium-high spread or a C1′ trajectory as
`xyz`. Use at least two frames and three sites. Optional `reference` is
a single `[sites, 3]` array, defaulting to the first frame. Fit on all
sites, use a one-based `core` list, or choose `core="auto"` for iterative
trimming based on covariance ellipsoid volumes. The output gives the
selected sites, per-nucleotide `rmsf`, its mean and median core RMSD.

### ensemble_shift

Supply `sequence` and a mapping `variants` from names to full sequences,
each differing at exactly one position. The sampler uses low spread.
Optional `reference_samples` sets the parent count. The output reports
minimum-cost one-to-one Cα RMSD assignment costs (`emd`), values centred
on the supplied panel mean and their means by position.

For one precomputed comparison, supply `reference` and `variant` Cα arrays
to obtain `emd`. Use equal frame counts or specify `draws` to sample the
reference without replacement and the variant with replacement. The
assignment matrix grows quadratically with the number of matched frames.

### landscape

Supply `reference` and `samples` as two-column projections on the same
axes. Alternatively supply the reference projection plus `sequence`,
`center` (one value per feature) and `components` (two columns per
feature). The transform must match the chosen features in upper-triangle
row order.

- `kind="distances"` uses all Cα pairs in nm and low-medium, medium-high
  and very-high spreads.
- `kind="contacts"` removes two residues at each end, keeps pairs separated
  by more than two positions and uses exp(−distance in nm / 0.8). Spreads
  are low, low-medium and medium.

Each of the three sampled spreads contributes one third of the resampling
probability. That mass is shared equally by the frames of the spread, even
when the sample count is uneven. For precomputed projections, pass
`regimes` with one label per row of `samples` for the same equal weighting
across distinct spreads. Omit it to draw uniformly across rows. Reference
rows always have equal probability.

The BioEmu-style landscape comparison draws `resamples` points per surface
(default 1000000), adds Gaussian noise (`sigma=0.25`) and builds a square
grid (`bins=50` per axis) on the reference. `coverage` is the fraction of
reference cells below `cutoff` (default 4 kcal/mol above the minimum at
`temperature=300` K) occupied by the samples. The shared cells give
offset-adjusted `mae` and `rmse` in kcal/mol and a Pearson correlation.
Undefined statistics are null.

## Relative occupancy scores

All four occupancy scores, including affinity, use eight states. Both
distributions receive identical smoothing with a column-normalized
unit-decay kernel at mixing weight 1/8. The state shift is the smoothed
query probability divided by the smoothed reference probability, minus
one. Chain distance applies to stability and Hamming distance to the
three-bit states. These scores are dimensionless.

### stability

Supply a parent `sequence` and a `variant`, with at least two reference
frames. Both use low spread. Equal lengths use positional correspondence,
including shared backbone atoms and Cβ at substitutions. Length changes
use matching sequence blocks. Aligned residues contribute non-adjacent heavy
atom contacts strictly below 4.5 Å, weighted by squared reference frequency.
Missing contacts retain their weight in the denominator, with a length
correction for insertions. For precomputed input, pass one-dimensional
`reference` and `variant` native-contact fractions in [0, 1].

The reference defines the eight-bin partition. The result gives its
`edges`, both mean fractions, all state shifts and their negative mean
as the relative stability `score`.

### cleft_shift

Supply `sequence`, a same-length `variant`, one `ligand` and three `pairs`
of distinct one-based residue positions, six sites in total. Both complexes
use low spread. Alternatively supply `reference` and `variant` arrays with
one row of three matched Cα distances per frame. Each bit indicates a
distance strictly below its reference lower quartile. The result gives
thresholds, occupancies, shifts and their negative mean as a relative
cleft response. Compare matched constructs for the same ligand.

### reverse_screen

Supply three objects named `inhibitor`, `atp` and `adp` covering the same
target names. Map each target to a nonempty list of KinCoRe records. A
synthetic record looks like `{"Spine":"Spine-out","Saltbr":"Saltbr-in","APE10_DFG4":8.0}`.
Use `Spine-in` or `Spine-out` and `Saltbr-in`, `Saltbr-out` or `Saltbr-na`.
Use null for a missing APE distance.

Records marked `Spine-none` or `Saltbr-none` are skipped before computing
quartiles or occupancies. Other unknown labels raise an error. The optional
`min_valid_frames` setting defaults to one per target and condition.
`frame_counts[condition][target]` gives the total, valid, skipped and
valid-with-distance counts as `total`, `valid`, `skipped` and `with_distance`.

Each target can also hold the text of a KinCoRe log for that condition.
In Python, `dde.analysis.kincore_records(lines)` accepts an open text stream.
It matches `Labels` and `Distances` by the first and third fields. Every usable
label needs a distance record. Duplicates and unmatched distance records
raise an error. Separate targets and conditions before passing the records.

The three bits indicate Spine-out, Saltbr-in and a distance at or below
the 75th percentile across targets within that condition. Missing distances
and sentinel values of 900 or more leave the third bit off. Each condition
needs at least one valid distance. The score is the shift for state 111
relative to an equal mixture of ATP and ADP occupancies for that target.
Ranking compares scores rounded to 12 decimal places. Results sort from
highest to lowest with average ranks for ties and full-precision scores.

## Annotation summaries

### kinase_states

Supply `samples` as KinCoRe rows with `target` and `state`. Use a name
from `ocdde.kinase.STATES` or null for unassigned frames. The result gives
counts by target and the number of targets observed in each named state.

Optional `reference` rows covering the same targets add recall and Jaccard
over target–state pairs and per state. A `budget` integer or target-to-count
mapping enables sampling without replacement including unassigned frames
(`repeats=1000`). Supply paired angle fields such as `X_phi` and `X_psi`
in degrees from −180 to 180 for X, D, F or G in both panels. Shared targets
receive equal weight in periodic angle densities. The output gives
reference-to-sample KL and Jensen–Shannon divergence per state and site.

### go_effects

Supply one scaling exponent per region as `exponents` and a mapping
`annotations` from term names to boolean masks in the same order. Each
mask and its complement need at least two regions each. The result gives
both group sizes and Cohen's d, the annotated minus background mean divided
by the square root of the mean of the two sample variances.

```sh
printf '%s\n' '{"exponents":[0.4,0.6,0.5,0.7],"annotations":{"example":[true,false,true,false]}}' \
  | ocdde analysis go_effects -
```

## Additional offline analyses

These functions accept precomputed inputs only. They are available via
`ocdde.analysis`, `analysis.run` and `ocdde analysis`. All returned candidate
indices start at zero. Input positions in a `pocket` start at one.

### Contacts and ligand poses

| Function | Input and output |
| --- | --- |
| `contact_consistency(contacts)` | A list per pose of nonnegative integer pairs `[protein_atom, ligand_atom]` with consistent indexing. Use `[]` for an empty pose. Returns the [mean Jaccard score](predictions.md#contact-consistency) and counts for at least two poses. |
| `fingerprint_similarity(first, second)` | Two matched nonnegative frequency vectors or residue-by-type arrays in [0, 1]. Returns the cosine similarity or null if either is zero. |
| `pose_validity(ligand, ligand_xyz, protein_xyz, protein_elements)` | SMILES, heavy-atom coordinates and receptor elements. Returns the same seven [geometry checks](modes.md#existing-coordinates) as pose validation. |
| `pose_occupancy(candidates, reference)` | Matched ligand coordinates in a shared receptor frame. Supply an aligned reference pose or trajectory. Returns each candidate's RMSD to the mean reference pose, `hits` and `fraction` strictly below `cutoff` (default 2 Å). |

For symmetric ligands, supply the allowed zero-based `permutations`,
including identity. Before computing a reference mean, OCDDE reorders
each later reference frame to minimize distance to the first, keeping
the original order on a tie. Candidates are compared to that mean using
the supplied permutations. No ligand translation or rotation is fitted.

### Structural recovery and sampling budgets

- `sampling_curve(values, budgets)` computes the expected best value in
  each uniform draw without replacement. Pass distinct positive integer
  budgets up to the pool size. Set `higher_is_better=False` to minimize.
  Supplying `threshold` adds the probability of strictly exceeding it
  (strictly below for minimization). Tied values occupy distinct slots.
- `structure_recovery(metrics, budgets=None)` takes a mapping of per-candidate
  score vectors in the same order. Allowed keys are `tm_score`, `lddt`,
  `gdt_ts`, `gdt_ha` and `rmsd`. It minimizes RMSD and maximizes each other
  score independently. Each entry contains the best index, its score and
  the budget curve. These are reference-based upper bounds on selection.
- `endpoint_recovery(tm_a, tm_b, tm_pair, budgets=None)` takes two lists
  of TM-scores to two endpoints and their mutual TM-score. The full-pool
  `ensemble_tm` averages the two maxima. Recovery requires this value to
  exceed `0.55 + 0.45 * tm_pair`. The curve reports expected score and exact
  recovery probability using independent draws without replacement at each
  endpoint. The default budget is the smaller pool size. No padding is added.
- `pocket_recovery(reference, samples, pocket)` takes one reference
  `[sites, 3]`, candidate frames and matched pocket indices. Each candidate
  is fitted to the full receptor before evaluating pocket RMSD. It returns
  all RMSDs, the best index, minimum RMSD, the fraction strictly below
  `cutoff` (default 1.5 Å) and whether any candidate passed.

### Ensemble comparisons

Use `ensemble_fidelity(reference, samples)` for two receptor ensembles with
at least two frames each and at least three matched sites. Frame counts can
differ. Both fidelity functions validate coordinates in blocks and preserve
the input array precision until individual frames are processed. Each
frame is aligned on all sites to the first reference frame.
The output gives reference and sample RMSF, their mean absolute difference,
Pearson correlation (null for a constant profile) and `gaussian_rms_w2`.
The latter summarizes the site-wise 2-Wasserstein distances between 3D
Gaussians fitted with population covariance, as a root mean square in Å.
For existing moments use the Python helper
`analysis.gaussian_rms_w2(mean_a, cov_a, mean_b, cov_b)`.

Use `pocket_fidelity(reference, samples, pocket)` to restrict the readout
to a subset of sites after the same global fit. Optionally supply
`reference_sasa` and `sample_sasa`, one nonnegative total pocket area per
frame, to obtain the 1D Wasserstein distance `sasa_w1` in Å².
