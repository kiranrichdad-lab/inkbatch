# Review complete ink patches earlier

[Try the paired Focus Mode trial](https://kiranrichdad-lab.github.io/inkbatch/focus.html) · [Download the offline replay](docs/patches.html) · [Every call](evidence/patches.csv) · [Region selection trials](evidence/focus.csv) · [Sensitivity checks](evidence/patch_audit.csv) · [VC Reader checks](evidence/native_patch.json)

**27 December 2026 · Based on commit 398850a.** With Reader v3 halfway through, patch order completed 279 of 287 labelled, ink-bearing squares. The previous default completed 265 and simple area order completed 274. Choosing one region to finish first reduced the median wait for the selected region from eight to two additional calls. These measurements cover predicted maps. Human reading benefit remains untested.

![Three selected checkpoints showing weight, area, patch and public label maps](evidence/patch-comparison.png)

The figure illustrates gains at selected budgets. The totals below use fixed checkpoints across the entire sample. The maps use the original 0.50 threshold. Public labels supply the last column. Viewers can inspect every region, including delays, in the offline replay. The 384-pixel view preserves spatial adjacency and marks unsampled blocks in pale grey.

## Same work at halfway

Reader v3, with one call per tile and each surface stopped halfway. A square is eligible if it has at least 32 public positive pixels inside the validation mask. Completion requires all 1,024 threshold decisions to be stable even at unlabelled locations. The grid starts at the top left of each 128 × 128 region. Only full squares count.

| Surface | Calls | Eligible | Weight | Area | Patch | Earlier / later vs weight over the entire run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc. 814 | 7 of 14 | 85 | 77 | 77 | 77 | 24 / 0 |
| PHerc. 139 | 10 of 20 | 68 | 54 | 63 | 68 | 25 / 12 |
| PHerc. 1667 | 16 of 32 | 134 | 134 | 134 | 134 | 51 / 4 |
| Total | 33 of 66 | 287 | 265 | 274 | 279 | 100 / 16 |

All halfway gains over weight came from PHerc. 139. The 14 additional squares each had some overlap between predicted and labelled ink. Pooling just their labelled pixels gave 7,817 true positives, 2,748 false positives and 871 false negatives, for a Dice score of 0.812. That statistic describes these selected squares only. Predictions at mask boundaries can look substantially different from the labels.

At a quarter of the calls per scroll rounded down (3, 5 and 8 calls), the corresponding totals were 139, 141 and 144. PHerc. 814 improved from 4 to 21 at two calls, matching area. PHerc. 1667 improved from 96 to 114 at eleven calls, also exceeding area by 18. There are losses too. On PHerc. 139 at four calls the count fell from 35 to 25. Over the complete run, 100 eligible squares finished earlier, 171 tied and 16 finished later than weight order. Against area the counts were 65 earlier, 197 tied and 25 later.

### Sensitivity and negative results

| Half-budget measure | Weight | Area | Patch |
| --- | ---: | ---: | ---: |
| Reader v3 · 32 × 32 | 265 | 274 | 279 |
| Reader v4 · 32 × 32 | 265 | 274 | 274 |
| Argus v3 · 32 × 32 | 265 | 274 | 279 |
| Reader v3 · grid shifted 16 px on both axes, 169 eligible | 155 | 162 | 164 |
| Reader v3 · 64 × 64 with at least 128 labelled positives, 104 eligible | 94 | 98 | 101 |
| Reader v3 · horizontal or vertical pairs of complete eligible squares | 406 | 420 | 430 |
| Reader v3 · all 32 × 32 squares, including blank or unlabelled, 1,312 total | 815 | 808 | 815 |
| Reader v3 · entire 128 × 128 regions, 82 total | 40 | 38 | 39 |
| Reader v3 · labelled pixels with a stable decision | 647,078 | 652,354 | 659,097 |
| Reader v3 · disagreements with labels among those decisions | 98,844 | 101,828 | 102,335 |

The shifted test counts full squares strictly inside the original regions, so its denominator changes. Pairs count each adjacent edge once, including across touching region boundaries. Adjacent squares can belong to the same stroke. They do not establish successive letters. All three methods finish at the same model map. At halfway they show different subsets, so raw errors and coverage cannot establish a gain in accuracy. For unselected whole-region throughput, weight remains a reasonable default.

### Two changes in the implementation

1. Opt into `order="patch"`. Rank by total requested tile area including multiplicity, just as in area order. For ties, each requested region has its own 32 × 32 grid including clipped edges. Each square records the largest count of positive pixels (tile probability ≥ 0.50) observed there in a single completed tile. Sum those counts across the squares each candidate touches. Prefer the highest sum and then row order. This is an exploratory scheduling heuristic. It uses only previously available predictions, even when the output evaluation cutoff changes. It cannot change the overlap weights, scores, or threshold test. Empty hints fall back to area order. A computed schedule prefix is fixed. Its remaining suffix is provisional.
2. Call `prioritize(k)` to place outstanding dependencies of the selected zero-based region first. It returns the number of **additional** calls sufficient to finish every continuous score in that region. A new selection replaces the previous one. Passing `None` clears the preference. Other regions can wait longer. Total calls to finish the whole batch are unchanged.

```python
from inkbatch.progressive import Progressive

run = Progressive(surface, predict, boxes, order="patch")
start = len(run.order) // 4
preview = run.advance(start)
extra = run.prioritize(region_index)
selected = run.advance(start + extra)
finished = run.advance(len(run.order))
```

The standard CLI also accepts `--order patch` and `--focus 0` to select a region at the start. Without a specified call budget, initial focus stops when its dependencies have been evaluated. The optional VC Reader pilot below uses a later selection after one quarter. The [input restrictions](PROGRESSIVE.md) still apply.

### Focus experiment

Each of the 82 regions was chosen independently after the same quarter prefix per scroll and model. The comparison is continuation of automatic patch order versus finishing just the selected region next. Both endpoints require exact final probability scores throughout that region. Trials restore the prefix between selections. They do not represent 82 simultaneous speedups. Model-call counts are a proxy for waiting. No user timing or wall-clock speedup is claimed.

| Reader v3 | Regions still awaiting scores | Median automatic wait | Median focused wait |
| --- | ---: | ---: | ---: |
| PHerc. 814 | 16 | 5 | 2 |
| PHerc. 139 | 21 | 6 | 1 |
| PHerc. 1667 | 40 | 10 | 2 |
| All three | 77 | 8 | 2 |

Of those 77 selections, 73 were faster and four tied. Across all three models, 233 of 246 selections still required work, 219 were faster and 14 tied. The other 13 already had complete scores. In the CSV, score_auto is the equal-endpoint comparator. decision_auto counts when threshold decisions alone finish, which can be earlier.

## Try a region yourself

Open the [paired trial](https://kiranrichdad-lab.github.io/inkbatch/focus.html) in a browser. Pick a region and judge the two previews before revealing the methods. Select the one that helps you decide to inspect or skip the outlined region. A tie or waiting for more context is a valid answer. Review the completed map and labels before reporting what changed.

Each pair replays the original automatic and focused runs at the same cumulative call count. The checkpoint is when focus has completed that target. The neighbouring patches are the actual decisions available under each policy, so you can see where prioritisation costs context. All 246 combinations are available. Initial selection samples unfinished regions for the selected scroll and model. Left and right positions are random. A more complete centre can still reveal the method. The page records no answers on a server. The optional link opens a prefilled public GitHub issue for the reader to review and submit.

## Reproduction

Run from the repository root. See [data and model conditions](NOTICE.md), [setup and pinned weights](PROGRESSIVE.md#reproduction-and-scope) and the [verified file list](bench/sources.json). Omit both additional-model flags for Reader v3 alone. The HTML builder needs all models. Use new output directories.

```sh
python -m unittest discover -s tests
python -m bench.fetch cache
python -m bench.early cache results-baseline --additional models
python -m bench.patch_trial cache results-baseline results-patch --additional models
python -m bench.patch_audit results-patch
python -m bench.patch_view results-patch docs/patches.html
node bench/patch_view_check.cjs
python -m bench.focus results-patch docs/focus.html
node bench/focus_check.cjs
python -m bench.patch_plot results-patch comparison.png
```

The optional figure uses Arial fonts on macOS. Elsewhere pass `--fonts` pointing at a directory with Arial.ttf and Arial Bold.ttf. The HTML viewer has no font or network dependency. The Node test uses a stub DOM, validates decoded colours and counts, and cycles through all 246 region choices. It does not check browser layout.

A live patch-order preview and completion used local CPU inference in all nine combinations. Each completed float array matched the original, separately verified Lite baseline exactly. The original 675 recorded rows reproduced byte for byte. For the per-call comparison only, the runner substitutes a lookup of the current tile's scores and executes the scheduling and stitching logic. It checks every nonempty prefix in three orders under five thresholds from 0.30 to 0.70. All 2,970 repeated checks retained the correct final classification. They are dependent checks. The [timing file](evidence/patch_timing.csv) records a single warm run per case. Timings are indicative.

The study uses the same public sample during development and evaluation. We explored geometry, area tie-breaks and several ways of scoring observed positives on Reader v3 before selecting the rule. Reader v4 and Argus v3 were tested with the same rule. No labels are available to the scheduling code, but the 82 requested regions came from a validation-bearing sample. Training overlap is possible. The other models and shifted grid reuse the same three surfaces. The strongest next test is a blinded trial on different regions with readers recording whether they can correctly decide to inspect or defer sooner.

## VC Reader check

Follow the [Mac bridge instructions](bench/VC_READER.md) first. Use the existing library and cached files for this optional check.

```sh
for s in pherc0814-46527 pherc0139-w016 pherc1667-w029; do
  PYTHONPATH="$PWD" python bench/vc_pilot.py build/vcr/libinkreader.dylib cache "native-half-$s" --case "$s" --order patch
  PYTHONPATH="$PWD" python bench/vc_pilot.py build/vcr/libinkreader.dylib cache "native-focus-$s" --case "$s" --order patch --focus 0
done
python -m bench.patch_native . results-baseline results-patch native_patch.json
```

Six local Reader v3 runs through the VC Reader C library from the existing Apple Silicon VC3D c8f4980 build matched all 2,686,976 final score comparisons. The same locations appear twice. The preview masks also matched, and selecting region 0 completed it with one, one and three additional calls respectively. No modification to upstream software is required. These technical checks do not establish adoption or prize acceptance.

