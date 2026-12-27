# Fixed-context batching | supporting experiment

[Main results and usage](README.md). This older experiment measured uncached requests. See the stronger cache and grouping controls below.

Run ink detection on many small regions of a papyrus without changing how the model sees their surroundings. Give InkBatch one list of rectangles. It runs each contributing parent tile once, blends its predictions into every matching output, and releases finished regions as it goes.

**82 regions, 227 separate model calls, 66 shared calls, zero changed score pixels.** This is an inference workflow improvement for a fixed model. It makes no claim of new text or a more accurate checkpoint.

![Three validation examples showing labels, crop-only scores, the separate full-context baseline and InkBatch](evidence/before-after.png)

### Three additional passes with matched controls

A simple cache keyed on normalized model input also used 66 calls. It made 227 normalizations compared with 66 batched. The grouped method used 70 calls. Median totals on the same Mac were 19.95 s cached, 18.13 s grouped and 17.77 s batched. The batch was slowest in one pass. Each method ran once in each order position, using a warmed CPU model and a fresh 48-chunk cache per surface. No universal speed advantage can be inferred. [Controls](evidence/controls.json) · [Original package rerun](evidence/recheck.json)

## Why this matters

While inspecting PHerc. 814, the response to a possible ink mark changed when the surrounding crop changed. A model sees different fibres, zero padding and normalization statistics when a small rectangle is cut out first. Running with parent context solves that problem, but nearby requests can repeatedly evaluate the same expensive 3D input tile.

VILLA already supports a single parent-context region. InkBatch contributes a sparse multi-region schedule, an ordered tile-to-region mapping, progressive output completion, and optional content-based reuse after edits. It slots into a Reader-style CPU inference workflow. See [sources and prior art](NOTICE.md).

## Evidence

The test used every 128 × 128 block with at least one validation pixel on all three surfaces with published validation masks in the aligned 9 µm collection. The boxes came from mask coverage alone. Prediction runs used no labels. Each comparison used Reader v3 INT8, 17 input planes, 256 × 256 tiles, stride 192, z-score normalization, and probability blending.

| Scroll / segment | Regions | Separate calls | Grouped calls | InkBatch calls | Different score pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc. 814 / 46527 | 17 | 54 | 16 | 14 | 0 |
| PHerc. 139 / w016 | 23 | 60 | 21 | 20 | 0 |
| PHerc. 1667 / w029 | 42 | 113 | 33 | 32 | 0 |
| **All** | **82** | **227** | **70** | **66** | **0 of 1,343,488** |

- **Independent requests.** Each request runs the upstream Vesuvius Lite tiler on the smallest parent-aligned tile rectangle that contains every contributing tile. This keeps the original tile origins and context. InkBatch used **70.9% fewer calls** and matched every float32 output on this CPU. The baseline shares the loaded model and a chunk cache. It does not share predicted tiles.
- **Grouped requests.** Combining four-neighbour connected blocks into five bounding rectangles is a strong alternative. InkBatch saved **5.7%** of model calls against it and returned just the requested areas, with no manual grouping or slicing. If most requests already form compact rectangles, expect small gains. See [the grouped comparison](evidence/grouped.json).
- **Updates.** In a separate replay, one real input block per scroll was temporarily zeroed in memory to simulate late data. Revisiting unchanged regions took zero additional model calls. Restoring the three blocks took **10** calls across the three surfaces instead of 66 and exactly recovered the reference. This test used a 512-tile in-session cache. The main comparison disabled prediction caching. [Replay results](evidence/revisit.json).

The median summed time per three-scroll pass was **57.89 s separate vs 16.72 s batched** on one Apple silicon Mac, ONNX Runtime CPU, three intra-op threads. Three observations per method, with reversed method order in pass 2. They include local chunk reads, pooling, inference and stitching. Downloads, startup, model loading, warm-up, scoring and file writing were outside the timer. Background work and filesystem caching were uncontrolled. Use call counts for the hardware-independent comparison. [Run 1](evidence/run1.json) · [Run 2](evidence/run2.json) · [Run 3](evidence/run3.json)

### Why avoid the tight-crop shortcut?

The second column in the figure shows what happens when each 128 × 128 crop is independently padded by Lite. The two rightmost columns preserve the same parent context. The measured accuracy difference below comes from context, while batching saves work at fixed context.

| Public validation area | Labelled pixels | Tight crop AP | Separate AP | InkBatch AP |
| --- | ---: | ---: | ---: | ---: |
| PHerc. 814 | 161,051 | 0.738 | 0.868 | 0.868 |
| PHerc. 139 | 178,146 | 0.608 | 0.677 | 0.677 |
| PHerc. 1667 | 382,353 | 0.505 | 0.734 | 0.734 |

AP is average precision over labelled pixels, with tied scores grouped. These are public validation areas. Training overlap with the checkpoint is possible. AP does not imply a probability that a mark is Greek. At cutoff 0.5, parent context recovered 39,150 additional labelled ink pixels and also flagged 4,167 more labelled background pixels than tight crops. The examples use the highest validation coverage contiguous 2 × 2 block per scroll, breaking ties in row-major order. Their coordinates are recorded in each run. The benchmark does not infer from a model's own output which areas to show.

## Run on your own surface

From this repository, use Python 3.12 and a virtual environment. The core requires NumPy. The CLI also uses Pillow and ONNX Runtime. The pinned file includes the benchmark codec.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m inkbatch parent.npy reader-v3-int8.onnx regions.json output
```

Use an existing 17 × height × width NPY stack in ZYX order. The CLI accepts a Reader-style ONNX model with one input shaped (1,1,17,256,256) and a full-size logit output. Regions are a JSON array of zero-based, half-open **[row start, row stop, column start, column stop]** rectangles. Use a new output directory.

```json
[[128, 256, 256, 384], [160, 300, 300, 460]]
```

Alternatively pass an uncompressed uint8 Zarr v2 **array directory** containing .zarray. Full-depth chunks, C order and zero fill are required. Both separator styles are supported. Use --pool109 for these 109-plane public surfaces. Use --reverse only when the input orientation calls for it. Missing blocks stop the run unless --allow-missing explicitly enables sparse zero fill. A missing download can otherwise resemble blank papyrus.

Each region has a float32 NPY score map and a uint8 grayscale TIFF. The final receipt.json records geometry, ordering, zero-fill locations, call counts, model digest and output stems. An interrupted directory without a receipt is incomplete.

### Use with a Vesuvius Lite runner

```python
from inkbatch import Engine, Surface
from vesuvius_lite.onnx_runner import ONNXInkRunner

runner = ONNXInkRunner("reader-v3-int8.onnx", threads=3)
source = Surface("surface.zarr/2", pool109=True)
session = Engine(runner.predict_probs, cache_tiles=128)
regions = [(128, 256, 256, 384), (160, 300, 300, 460)]
for index, scores in session.stream(source, regions):
    print(index, scores.shape)
print(session.stats)
```

The input may also be any array-like object exposing shape and ZYX slices on an already prepared slab. Use session.run for a list in input order. The streaming form returns indices at completion, even for duplicates. Calls within a session must be serial. Use a new engine if model weights or inference settings change. If local Zarr data change, clear the **source** chunk cache with source.clear() before the next request. A digest of the actual float32 slab and shape decides prediction reuse. Reads and hashing still occur on cache hits.

## Reproduce the comparison

The benchmark is optional. It downloads about 447 MB from the public Vesuvius S3 bucket, Hugging Face and GitHub, including a pinned Python runner and model. Review [the manifest](bench/sources.json) before running. The runner is hash-checked before import. No credentials or hosted compute are required.

```sh
python -m bench.fetch cache
python -m bench.fetch cache --verify-only
python -m bench.run cache results
python -m bench.report results
python -m bench.grouped cache results
python -m bench.revisit cache results
python -m inkbatch cache/pherc0814-46527/surface cache/reader-v3-int8.onnx example.json results-example --pool109 --allow-missing
```

Repeat bench.run with a different output path and --reverse-order to reverse the method order. The report writes summary.json and raw 256 × 256 uint8 panels in row-major order. The [case list](bench/cases.json) identifies each public surface and region. The comparison fails on a mismatch above 0.000001. The report and replay additionally demand exact equality. Different devices or numerical backends can introduce rounding differences.

The surface CT comes from level 2 in XY. Each plane is centred at source index 54 + 4k for k from −8 through 8, using depth weights [1, 2, 2, 2, 1] / 8 rounded to uint8. Labels and validation masks use plane 10 of their 21-plane arrays. Five absent PHerc. 814 context chunks returned HTTP 404 and are pinned as Zarr zero fill in the manifest. No validation requests were removed. The masks locate the evaluation blocks but never enter the inference engine.

## Limits and integration

- An unchanged parent, deterministic model and matching tiling conventions are necessary for numerical agreement. This backend implements Lite's z-score and probability mode. It does not reproduce whole-canvas antiflood postprocessing, mirror augmentation or every VILLA checkpoint.
- The scheduler visits only intersecting starts, including irregular last tiles. It stores one link per tile-to-region intersection and two float32 planes per live region. Many giant overlapping regions can still use substantial memory. Stream results or bound the batch.
- Disjoint regions sharing no tiles can save zero calls. If one full prediction is already available, crop it directly.
- This is a working, independent Python module. No upstream merge, community adoption or prize decision is claimed.

[License for code](LICENSE) · [Attribution and image terms](NOTICE.md)
