# Stage 6 — Observing drain siltation from centimetre-scale imagery

*Middle Odaw, Accra. Scripts `31`–`33`, with `23` re-run against the result.*

---

## 1. Why this stage exists

Stage 5 established that the surveyed middle-Odaw drains are not undersized. At
full section the median segment conveys 0.61 m³/s against a 0.64 ha catchment
and tolerates 309 mm/h, and only 2.3% of the assessed network fails the ERA5
floor storm when clean. What governs failure is the state of the invert: at 75%
siltation the failing share becomes 25.8%, an elevenfold amplification.

That siltation fraction was **swept, not observed**. The entire consequence of
Stage 5 therefore sat on a parameter nobody had measured, and the project's
central claim — that Accra's flooding is anthropogenic, and the anthropogenic
term is refuse in the channel — was conditional on it. Stage 6 set out to
replace the sweep with a measurement.

Two obstacles were known in advance and neither went away.

**There are no labels for refuse.** Buildings had OpenStreetMap *and* Google
Open Buildings, and Stage 2 exploited their disagreement to bound label noise
before a single model was trained. For silt in a channel there is no second
source anywhere: no gazetteer, no independent remote-sensing product, no field
inventory that joins to a segment. Every label in this stage was produced by
visual interpretation of the imagery alone.

**Part of the network is invisible by construction.** 440 of the 2,107 surveyed
ways carry `drain:profile_covered=yes`, `tunnel=culvert` or `covered=yes`. A
culverted drain cannot be assessed from overhead imagery at any resolution.

---

## 2. What was built

### 2.1 Corridor extraction (`scripts/31`)

The survey gives the centreline of every drain, so there is no reason to tile
blindly. Each assessed segment is walked at 20 m spacing and a chip is cut at
every station, **rotated so the channel runs left-to-right** and sized to a fixed
10 m × 6 m of ground. The chip is thus a canonical view of a fixed length of one
drain, and is also the unit the obstruction fraction is later averaged over.

Chips are cut at **each scene's native resolution** — 2.01 to 5.20 cm — not at
the 5 cm the Stage-2 building model was trained at. A building is 10 m across;
the median surveyed drain is 0.50 m, which is 10 px at 5 cm and 25 px at
Alogboshie's 2.01 cm. Resampling to 5 cm would have discarded most of the signal
before the question was asked.

The scenes are read remotely via `/vsicurl`; nothing is bulk-downloaded. Stations
are grouped into a coarse spatial grid, one window is fetched per occupied cell
and cut up locally. The work proved **latency-bound rather than bandwidth-bound**
— a 20 m window at 3.22 cm is barely a megabyte and still took fifteen seconds,
because every `gdalwarp` re-opens the remote COG and re-reads its directory — so
the fetch was parallelised across ten concurrent readers, which reduced a
three-hour job to about forty minutes.

**2,436 chips on 633 segments** were produced across 610 fetch windows.

### 2.2 Annotation (`scripts/32`)

An ordinal scheme, separated by what is visible from above rather than by what
would be convenient hydraulically:

| code | class | meaning |
|---|---|---|
| `c` | clear | channel legible; invert, water or bare bed visible; nothing occupying an appreciable share of the width |
| `p` | partial | channel legible but refuse, sediment or rooted vegetation occupies part of the width, or plugs part of the length |
| `x` | choked | channel surface not legible for most of the chip: full-width refuse, a closed vegetation mat, or sediment to the lip |
| `n` | not visible | the channel cannot be assessed — roofed, culverted, slabbed over, under canopy, in deep shadow, or unidentifiable |

`n` is not a failure of the annotator; it is the measurement. The share of the
network resolving to `n` is the observability ceiling of the whole approach.

**Segments, not chips, were sampled.** Chips cut 20 m apart on one drain share
illumination, material, ground condition and often the same refuse; splitting
them at random across train and test would leak, exactly as tiles within a
single 512 m window did in Stage 2. 150 segments were drawn stratified by
community, and two chips taken from each.

**300 chips on 150 segments** were read.

| class | chips | share |
|---|---|---|
| clear | 72 | 24.0% |
| partial | 75 | 25.0% |
| choked | 6 | 2.0% |
| not visible | 147 | 49.0% |

### 2.3 The label-noise floor

A number without its floor is uninterpretable, and this project has made that
mistake before. 90 chips were re-presented blind, in a different order and
different company, and the two readings compared:

| comparison | raw agreement | Cohen κ |
|---|---|---|
| four classes | 0.833 | 0.752 |
| clear vs obstructed (n = 47 both passes found visible) | **0.851** | **0.698** |
| visible vs not visible | **0.922** | — |

This is a **test–retest by one interpreter, not two independent ones**. The
second reading cannot be fully blind to the first, so these figures are an
*upper bound* on label reliability and the true noise floor is worse. They are
the ceiling against which every model score below must be read.

---

## 3. Result: refuse is not reliably separable at this resolution

Two questions were asked of every chip, the second only where the first is yes.
All models are cross-validated with **segments held out whole**.

### Task 1 — is the channel observable from above?

| model | accuracy | balanced | AUC |
|---|---|---|---|
| majority class | 0.510 | 0.500 | 0.500 |
| photometric (16 hand-built features) | **0.650** | **0.650** | **0.701** |
| encoder (Stage-2 ResUNet, frozen) | 0.623 | 0.624 | 0.677 |
| both | 0.627 | 0.627 | 0.688 |
| *label floor* | *0.922* | | |

### Task 2 — obstructed or clear, among observable chips?

| model | accuracy | balanced | AUC |
|---|---|---|---|
| majority class | 0.529 | 0.500 | 0.500 |
| photometric | 0.575 | 0.571 | **0.626** |
| encoder (Stage-2 ResUNet, frozen) | 0.503 | 0.502 | 0.510 |
| both | 0.477 | 0.473 | 0.557 |
| *label floor* | *0.851* | | *κ 0.698* |

**The Stage-2 production encoder transfers to this task not at all.** Its
features reach AUC 0.510 — chance — on obstruction. This is a sharper negative
than Stage 2's cross-site transfer failure: there the representation degraded,
here it carries no signal whatsoever. A representation fitted to find buildings
at 5 cm has learned nothing that distinguishes refuse in a channel from an open
one, even on the identical imagery.

The hand-built photometric baseline does better, at AUC 0.626, but that is far
below the 0.851 the annotator agrees with themselves.

### The negative was tested, not assumed

A near-chance score is not yet a finding. Three competing explanations were
separated with the data in hand:

**(a) Resolution.** Nima is 5.2 cm and supplies over half the labels; Alogboshie
is 2.01 cm. If refuse were legible at 2 cm and not at 5 cm, this would be a
sampling limit rather than an impossibility.

| subset | photometric AUC | encoder AUC |
|---|---|---|
| fine, ≤ 3.6 cm (n = 71) | 0.672 | 0.595 |
| coarse, 5.2 cm (n = 82) | 0.583 | 0.622 |

Photometry gains at fine resolution; the encoder loses. The effect does not
survive a change of feature set, and neither subset comes near the label floor.
**Going to 2 cm does not rescue the task.**

**(b) Class boundary.** `partial` is the class the annotator was least sure of,
so the extremes should be easier. But only **6 chips of 300** were `choked` — the
comparison cannot be scored. That scarcity is itself a result: unambiguous
full-width blockage is rare in this sample, and almost all observed obstruction
sits in the ambiguous middle where the annotator's own agreement is weakest.

**(c) Label quantity.** If the score climbed with training-set size, the answer
would be more annotation.

| segments used | AUC (5 repeats) |
|---|---|
| 39 (40%) | 0.534 ± 0.114 |
| 59 (60%) | 0.642 ± 0.034 |
| 79 (80%) | 0.597 ± 0.043 |
| 99 (100%) | 0.626 |

Flat within noise. **More labels of this kind will not fix it.**

### Consequence for the deliverable

`scripts/33` emits a per-segment obstruction fraction from the hand labels and,
in a **separately named column**, the model's probability. The two are never
merged. A classifier at AUC 0.626 against a 0.851 ceiling cannot extend the
sample to the rest of the network, and blending its guesses into the hand reads
would produce a column that reads like a survey and is not one.

---

## 4. Result: what the readable network actually looks like

The hand reads *are* observations, on a random sample of segments. This is the
first direct observation of drain blockage in this network.

| | segments | length | |
|---|---|---|---|
| assessed network (Stage 5) | 652 | 45.2 km | |
| randomly sampled and read | 150 | 9.0 km | 19.9% of assessed length |
| — channel visible | 99 | 6.0 km | 67.1% of the sampled length |
| — invisible from above | 51 | 3.0 km | culverted, slabbed, roofed, under canopy |

At chip level, **153 of 300 stations (51.0%) could be read**. The gap between
that and the 67.1% of length is real: a segment counts as readable if any of its
stations was.

**Observed surface obstruction on the 99 readable segments: median 0.25, mean
0.29, 95% CI 0.23–0.34.**

That is between Stage 5's 25% and 50% swept levels, and nowhere near 75%.

### Re-running the hydraulics on what was observed

The imagery yields a **planform** quantity — the share of the visible channel
surface occupied — while Stage 5 consumes a fraction of **depth**. For a
rectangular section, 59% of the assessed network and 97% counting the
rectangular-elliptical ones, blocking a fraction *f* of the width to full depth
removes the same flow *area* as filling a fraction *f* of the depth, so in area
terms the substitution is close to exact. Because it is nevertheless an
assumption, the scale factor is swept rather than asserted.

Failure of the reference storm (20.8 mm/h) on the observable 6.0 km:

| invert condition | segments failing | length | share |
|---|---|---|---|
| clean | 1 | 0.04 km | 0.7% |
| observed × 0.50 | 1 | 0.04 km | 0.7% |
| observed × 0.75 | 1 | 0.04 km | 0.7% |
| observed × 1.00 | 3 | 0.22 km | 3.6% |
| **75% swept (Stage 5's scenario)** | **23** | **1.4 km** | **23%** |

**Stage 5's catastrophic scenario is not the observed state of the sampled
network.** At the blockage actually seen, essentially none of the readable
sample fails the floor storm; at the swept 75%, a quarter of it does. The
elevenfold amplification remains a correct statement about the *sensitivity* of
the network — and that sensitivity is the finding worth keeping — but it should
no longer be read as a description of present conditions.

---

## 5. Limitations, stated rather than absorbed

**The observation is of the surface, and is biased toward under-reading.**
Overhead imagery sees the top of the channel. Refuse bridging an otherwise clear
void overstates blockage; silt lying beneath standing water is invisible and
understates it. The second is the more likely and the more consequential: silt
is precisely what Manning's equation cares about and precisely what a nadir view
cannot see. The 0.29 figure should be read as a floor.

**Coverage is 13.3% of assessed length.** 19.9% of the network was sampled and
67.1% of that was readable. The result is a sample estimate, not a census.

**The observability figure is not independent of the survey.** The contact
sheets displayed the surveyed `COVERED` tag, which was noticed only after the
pass was complete. Segments tagged covered read as 0.06 observable against 0.60
for the rest — a contrast that is partly circular. `scripts/32` no longer shows
the tag. The figure that survives is the one for drains the survey calls *open*:
**only 60% of their stations could be read**, the remainder lost to roof
overhang, building lean in the orthomosaic, tree canopy and deep shadow. The
practical ceiling on overhead observation here is therefore well below the ~82%
that the culvert tags alone imply.

**The one available blind cross-check is null.** The annotator never saw the
surveyed `drain:material_smoothness` tag. Segments tagged rough or very rough
read at mean obstruction 0.328 against 0.277 for the rest — a difference of
+0.051, t = 0.77, not distinguishable. This neither corroborates nor refutes the
visual reads: the tag records invert finish and Stage 5 already found it does not
separate the fragile segments. But it means the obstruction reading stands on
the hand labels alone, with only a test–retest to support it.

**Every failure share is a lower bound.** The reference storm is the ERA5
floor, which Stage 5 established understates Accra's convective extremes.

**Alajo is effectively absent.** Its catalogue bounding box spans 3.9 × 3.2 km
around an irregular flown footprint covering a quarter of it, and that footprint
contains almost none of the surveyed drains. Assigning scenes by bounding box
had silently handed 150 segments to Alajo and lost them; assigning by *traced
flown footprint* returned them to Nima, where they are imaged well.

---

## 6. What would actually move this forward

Not more labels of this kind, and not finer imagery — both were tested and
neither helps. The binding constraints are that the signal is weak at the
surface and that half the channel cannot be seen at all.

- **Oblique or street-level imagery.** A nadir view cannot see into a 0.5 m
  channel between two buildings. A 45° view or a phone-camera survey along the
  drain would see the invert.
- **Multi-temporal differencing.** Refuse accumulates and is cleared. Two epochs
  over the same corridor would turn a hard absolute judgement into an easier
  relative one, and the Old Fadama change-detection machinery already exists.
- **Post-rainfall acquisition.** Standing water where a drain should be flowing
  is a far stronger and more directly hydraulic signal than refuse texture.
- **A second annotator.** The current floor is a test–retest and therefore
  optimistic. Two independent readers would bound it honestly, and would show
  whether the ambiguous `partial` band is a property of the imagery or of one
  interpreter.

---

## 7. Reproducing

```bash
bash -c 'source scripts/_env.sh && .venv/bin/python -u scripts/31_drain_corridors.py --jobs 10'
```

```bash
bash -c 'source scripts/_env.sh && .venv/bin/python -u scripts/33_channel_model.py --diagnostics'
```

```bash
bash -c 'source scripts/_env.sh && .venv/bin/python -u scripts/23_drain_capacity.py --observed-fill accra_flood/output/drain_obstruction.csv'
```

Chips and fetch windows are regenerable and gitignored. The hand labels are not
reproducible by construction and are versioned at
`accra_flood/middleodaw/channel_labels.csv`.
