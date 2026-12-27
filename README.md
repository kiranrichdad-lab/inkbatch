# InkBatch | Review scroll regions while inference runs

**[Use a VC3D selection to prioritise a patch](VC3D.md)** · Native project integration for the three pinned samples. The Python companion runs inference.

**[Try Focus Mode in your browser](https://kiranrichdad-lab.github.io/inkbatch/focus.html)** · [Replay every step](https://kiranrichdad-lab.github.io/inkbatch/patches.html) · [Results and reproduction](PATCHES.md)

Select a scroll and a region. Compare two previews at the same call budget before revealing which one prioritised your selection. A tie or a reason to wait would help refine the tool. No installation, sign-in or GPU is needed to compare views.

For Reader v3, focusing on one of 77 unfinished regions after a quarter of the run reduced the median wait for complete scores from eight additional model calls to two. Other regions can finish later. This is a scheduling measurement. We still need human reading trials.

Use patch order to break ties with observed predictions or choose one region to finish next. Reader v3 completed 279 of 287 qualifying patches at half budget compared with 265 for weight and 274 for area. The increase came from PHerc. 139. A reader trial is still needed.

![Selected checkpoints on three scrolls with controls and public labels](evidence/patch-comparison.png)

## Earlier experiments

[**Try the half-budget viewer**](https://kiranrichdad-lab.github.io/inkbatch/preview.html) · [Missing-block demo](https://kiranrichdad-lab.github.io/inkbatch/) · [Run on your own data](PROGRESSIVE.md) · [Report a reading trial](https://github.com/kiranrichdad-lab/inkbatch/issues/new?template=reading-trial.md)

At half the model calls, which predictions are already fixed? InkBatch schedules overlapping tiles across regions, marks only stable threshold decisions and resumes without repeating inference. It runs on local CPU and writes TIFF maps, probability bounds and a receipt. The browser replays measured runs with no installation.

![All 82 regions at half and full inference on three scrolls](evidence/early.png)

Across three real scrolls, Reader v3 at cutoff 0.50 gave **89.68% labelled coverage after 33 of 66 calls**. Waiting for all overlaps in the same order gave 80.84%. Simple area ordering reached 90.41% with bounds. No emitted decision reversed in [675 configurations](evidence/early.csv) across three models. Stable decisions can still disagree with public labels. At halfway the default order alone produced no additional complete 32 × 32 patches from the bounds. [See the controls, negative results and timing](PROGRESSIVE.md).

## When input blocks are missing

Replacing an absent scan block with zeros can change the model's decision on nearby papyrus. Hiding every output touched by that input also hides decisions that cannot change. InkBatch skips incomplete tiles and uses the remaining predictions to show where a threshold decision is stable. It marks the rest undecided. It does not recover missing CT or establish the presence of writing.

## Try the three-scroll experiment

**Download and open [docs/index.html](docs/index.html) in a current browser.** The single 3 MB file runs locally with no API or model installation. Withhold any of 82 blocks, vary the cutoff, compare the public labels, then restore the input. It replays measured model outputs. The Python package below runs inference on local data.

![Actual CT, zero fill, bounded decisions and restored references on three Herculaneum surfaces](evidence/replay.png)

Orange marks decisions that change after restoration. Mint marks extra positive decisions beyond blanket masking. Blue stripes mark withheld decisions. Dark hatching falls outside the sample. These three illustrative views are also the default examples in the demo. The tests below include every validation-bearing block in the three surfaces.

[Demo instructions and rebuild](DEMO.md) · [All 410 trial and cutoff rows](evidence/trials.csv) · [Test report](evidence/demo-checks.txt) · [Independent reading trial template](.github/ISSUE_TEMPLATE/reading-trial.md)

## Earlier fixed-area comparison

![Three public surfaces with zero fill, a conservative mask, partial decisions and restored model output](evidence/gaps.png)

Orange is a retrospective comparison with restored input. It is never used to decide what to show. Blue-grey means unknown. Figures show the most densely validated 2 × 2 block per surface with the top-left input withheld. Counts refer to the displayed views. Extra decisions are those kept beyond the conservative mask.

## Real data, simulated outages

We removed each of 82 validation-bearing 128 × 128 blocks individually from private copies, then restored it. Each trial included all requested regions on that scroll. Five pre-existing omitted chunks on PHerc. 814 always counted as unknown in bounds mode. The reference was the published array with those five keys zero-filled. Labels were used for evaluation only. All methods used the same Reader v3 INT8 model and Lite tile convention.

| Scroll / segment | Trials | Trials with neighbouring labelled flips | Mask coverage | Bounds coverage | Retained flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc. 814 / 46527 | 17 | 17 | 36.31% | 49.24% | 0 |
| PHerc. 139 / w016 | 23 | 22 | 73.26% | 77.57% | 0 |
| PHerc. 1667 / w029 | 42 | 40 | 84.61% | 87.78% | 0 |
| **Pooled** | **82** | **79** | **76.80%** | **81.34%** | **0** |

Coverage is the fraction of labelled pixel evaluations with a decision. Our mask control suppresses every pixel receiving any weight from an incomplete tile. Zero filling emits decisions everywhere and flipped 156,574 labelled decisions outside the removed blocks at 0.5. Of these, 94,636 moved from agreement with a public label to disagreement and 61,938 moved the other way. These are benchmark controls, not claims about any specific reader tool.

Of 22,894,051 repeated labelled evaluations, 17,582,586 survived masking and 18,623,020 survived bounding. The 1,040,434 additional decisions included 115,730 disagreements with public labels. Bounds withheld 4,271,031 evaluations. Across 42,303,488 output comparisons, every restored and zero-filled score fell within its bounds. No emitted decision flipped. The same 721,550 labelled locations recur, with more trials on larger surfaces.

A second grid implementation enumerated the parent canvas and checked the additional decisions per trial. Counting a location only once across outages, 276,501 labelled locations were retained at least once beyond the simple mask. Of 70,012 distinct extra positive calls, 51,829 coincided with labelled ink and 18,183 with labelled background. Training overlap is possible. The study establishes neither improved model accuracy nor new text.

[Combined counts](evidence/combined.json) · [Bounds trials](evidence/bounds.json) · [Restorations](evidence/gaps.json) · [Independent check](evidence/independent.json) · [Tests](evidence/tests.txt)

## Try PHerc. 814

Use Python 3.12. The example needs about 116 MB of inputs plus Python dependencies. Inspect [the manifest](bench/sources.json) and [source terms](NOTICE.md) first. No API key or remote compute is needed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m bench.fetch cache --only pherc0814-46527
python -m inkbatch cache/pherc0814-46527/surface cache/reader-v3-int8.onnx sparse-example.json preview --pool109 --bounds-only
```

Expect 10 evaluated and 4 skipped tiles and 81,639 undecided pixels among 278,528 outputs on the tested backend. The 17 TIFFs encode below 0.5 as 0, undecided as 127, and at least 0.5 as 255. Each NPZ stores float32 lower and upper arrays. See receipt.json for coordinates and missing keys. Use a new output directory. Never interpret 127 as a mid-probability ink measurement.

Ordinary scoring fails on missing input by default. Using --allow-missing instead enables zero fill and writes a separate -fill.tif for every request. White means exposure to an absent input in a contributing tile. Do not combine the two flags. Bounds mode requires a local, raw, full-depth uint8 Zarr v2 array with C order and zero fill. Both key separators are supported. For the 109-plane option, see [geometry and pooling](BATCHING.md). The example uses native depth order.

## Why the bounds work

Every output is a weighted average of tile probabilities. Weights are nonnegative, fixed by location and independent of scan values. Use the same denominator twice. For the lower endpoint set all unknown predictions to zero. For the upper endpoint set all of them to one. No incomplete tile runs through the model. Both passes preserve float32 addition order. If the lower endpoint reaches the cutoff, emit positive. If the upper endpoint is strictly below it, emit negative. Otherwise abstain. These are deterministic bounds, not confidence intervals.

This requires independent tile preprocessing, fixed coordinates, a deterministic predictor with outputs in [0,1] and no global postprocessing. A changed model, realignment or full-surface normalization invalidates the argument. Missing files may be intentional sparse background. Present but corrupted data, embedded zeros and errors introduced in rendering are outside the check. Bounds cannot indicate correctness of labels or readability.

## Use in a local review session

```python
from inkbatch import Refresh, Surface
from inkbatch.__main__ import load_model
import json
from pathlib import Path

src = Surface("cache/pherc0814-46527/surface", pool109=True, allow_missing=True)
boxes = json.loads(Path("sparse-example.json").read_text())
predict = load_model("cache/reader-v3-int8.onnx", threads=3)
review = Refresh(src, predict, boxes)
result = review.bounds()
states = result.decisions(0.5)
print(result.skipped, result.missing, states[0].shape)
```

For separate zero-filled previews use review.refresh(). This watches file identity, size and nanosecond modification and change times between requests. It returns scores and exposure masks and recomputes tiles touching changed chunks. The 82 restorations used 227 calls versus 2,042 for full refreshes and matched the original scores exactly. A cache already holding both versions can avoid even more work. The bounds method computes complete tiles afresh.

Publish complete chunks atomically between calls and keep the source quiescent during inference. Two metadata scans cannot guarantee a transactional snapshot. On storage with unreliable metadata use refresh(force=True) or reopen from a stable copy. Use one session per thread. Reopen for changed model, preprocessing or geometry. At the default 128-tile cap each cache holds up to 32 MiB of 256 × 256 float scores, plus temporary copies, region outputs, chunk buffers and runtime memory. Bound the region list too.

## Reproduce all checks

The full public inputs total about 447 MB. The benchmark verifies the SHA-256 manifest before loading the pinned upstream runner. Use Python with assertions enabled. Outages are simulated on temporary copies. Allow several minutes on CPU.

```sh
python -m bench.fetch cache
python -m bench.fetch cache --verify-only
python -m bench.run cache results
python -m bench.report results
python -m bench.controls cache results
python -m bench.gaps cache results
python -m bench.bounds cache results
python -m bench.summarize results
python -m bench.independent cache results
python -m bench.plates results
```

The last step creates plot inputs. On macOS with Swift run `swift bench/figure.swift results gaps.png`. For the earlier context comparison use `swift bench/context.swift results/panels before-after.png`. Rendering is independent of scoring. [Source terms and prior work](NOTICE.md) · [Additional batching tests](BATCHING.md) · [MIT code license](LICENSE). No upstream integration, external adoption or priority claim is implied.
