# Start reviewing before inference finishes

[Open the halfway viewer](https://kiranrichdad-lab.github.io/inkbatch/preview.html) · [All 675 results](evidence/early.csv) · [Wall times](evidence/time.csv) · [Python implementation](inkbatch/progressive.py)

When reviewing several nearby regions, a reader can see some final threshold decisions well before all overlapping tiles finish. InkBatch keeps unresolved pixels distinct from negative predictions. The user can stop or finish the run without computing any tile twice. This works on a fixed source, without damaging files or simulating an outage.

![Threshold maps for all 82 requested regions on the three scrolls at half and full inference](evidence/early.png)

The same 0.50 cutoff applies throughout. Each row shows all benchmark regions from one surface. Connected groups preserve their internal geometry. Gutters separate groups, so apparent adjacency across a gutter is meaningless. The overview uses nearest-neighbour sampling, at a different scale per row. The viewer includes the public labels, every tested model and all three orderings.

## Run on a Mac or CPU workstation

From the repository root, follow the [data terms](NOTICE.md). For the smallest example, use Python 3.12 with these commands.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m bench.fetch cache --only pherc0814-46527
python -m inkbatch.progressive cache/pherc0814-46527/surface cache/reader-v3-int8.onnx sparse-example.json first-look --pool109 --pin-fill --calls 7 --finish
```

The example uses five intentionally pinned absent keys under the published Zarr zero-fill convention. The example makes no claim about why the objects are absent. For your own data, omit `--pin-fill` unless you have verified the sparse convention. Missing files fail by default. When their contents are genuinely unknown use [bounds-only mode](README.md#try-pherc-814) instead.

After 7 of 14 calls, inspect `first-look/preview/region-0000.tif` through `region-0016.tif`. Black means below cutoff, white at or above, grey (127) pending. Of 278,528 requested pixels, 95,438 are pending on this backend. Each matching NPZ stores lower and upper probabilities. The adjacent receipt records the tile order, boxes, missing keys and model hash. With `--finish`, the same process finishes in the background of the review and writes `first-look/final/` after 14 total calls. Omit this option to stop at the preview. Run again with a fresh output directory. Reuse is in memory, within one process.

## Integrate in a reader

```python
from inkbatch import Surface
from inkbatch.progressive import Progressive
from inkbatch.__main__ import load_model

def review(surface_path, model_path, regions):
    surface = Surface(surface_path, pool109=True)  # strict, 109 raw planes
    predict = load_model(model_path, threads=3)
    session = Progressive(surface, predict, regions, order="weight")
    # Each rectangle is [row_start, row_end, col_start, col_end], ends excluded.
    n = len(session.order)
    yield session.advance((n + 1) // 2).decisions(0.5)
    yield session.advance(n).decisions(0.5)
```

Consume the first result in a worker and draw the non-grey pixels. Request the second when ready. A viewer that needs continuous scores should wait for the final arrays. The two endpoints agree exactly once all tiles are evaluated. The session accepts a maximum of 128 tiles by default and stores the computed tile scores. At 256 × 256 float32 that is at most 32 MiB for these scores, plus model, inputs, region buffers and bounds. One session per thread. Treat input, predictor and preprocessing as immutable. An interrupted call invalidates the session. Reopen it and discard old previews after any change. File metadata checks are a safeguard on a quiescent local filesystem, with no transactional guarantees.

## What determines a stable decision?

The original predictor outputs a probability from 0 to 1 for each tile pixel. InkBatch uses the upstream nonnegative overlap weights. For each unfinished tile, substitute 0 for the lower endpoint and 1 for the upper. The sum of weights is fixed. Both passes accumulate in the original row order even when prediction runs in a different order. Emit positive if the lower bound reaches the cutoff, negative if the upper bound falls below it, and pending otherwise. This argument requires independent tiles, a deterministic model, identical geometry and normalization, and no global processing after stitching. It concerns the threshold of this particular computation. It offers no protection against a model that confidently mistakes a fibre for ink.

The scheduling controls use the same predictor, boxes and budget. Raster order works row by row. Area order ranks by total requested tile area with multiplicity. Weight order ranks by the sum of each tile's fraction of the final blend at requested pixels. Ties break in row order. Neither ordering uses the labels. The controls for the same order can also wait until every overlapping tile is available. The benchmark verifies those masks directly from the geometry. These are implemented comparisons, not timing claims about third-party viewers.

## Results on real surfaces

We used every validation-bearing 128 × 128 region from the three surfaces in the pinned sample of the public aligned 9 µm set. There are 721,550 labelled positions per model. The PHerc. 139 label name is w016. The upstream mapping points to a CT path containing w029, recorded in [cases.json](bench/cases.json). The other surfaces are PHerc. 814 / 46527 and PHerc. 1667 / w029. Each trial uses the same 17 planes, z-score, 256 tile and 192 stride. The models are CPU INT8 exports under a common protocol, without model-specific tuning. Training overlap is possible. This is an inference experiment on a fixed sample.

At half the calls and a 0.50 cutoff, coverage is the fraction of labelled locations with a decision. Totals weight each labelled pixel equally. Waiting for every overlap uses identical completed tiles.

| Order | Wait for overlaps | Reader v3 bounds | Reader v4 bounds | Argus v3 bounds |
| --- | ---: | ---: | ---: | ---: |
| Raster | 36.77% | 40.92% | 40.83% | 41.61% |
| Weight (default) | 80.84% | 89.68% | 89.23% | 90.20% |
| Area | 81.15% | 90.41% | 90.03% | 90.87% |

Area order gave the most coverage at halfway in this sample. Comparing within the same order isolates the value of the bounds. For Reader v3 in weight order, 583,337 decisions became 647,078. All 63,741 additional decisions matched the completed model. Of those extra decisions, 4,295 disagreed with public labels. Overall 98,844 of 647,078 retained calls disagreed with labels. In area order 3,791 of 66,850 extra decisions disagreed with labels. No gain in recognition accuracy follows from coverage.

| Reader v3, weight order | Calls used / full | Labelled coverage | Preview time | Ordinary full batch | Preview and finish |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc. 814 | 7 / 14 | 88.3% | 1.53 s | 2.99 s | 2.97 s |
| PHerc. 139 | 10 / 20 | 88.5% | 2.23 s | 5.10 s | 4.49 s |
| PHerc. 1667 | 16 / 32 | 90.8% | 3.87 s | 7.83 s | 7.72 s |

One warm run per case on an Apple Silicon Mac with three CPU threads. Timings include scheduling, local array reads and stitching after model warmup. They exclude model loading, writing files and human review. The full batch ran second. The live weight schedule made 33 then 33 additional calls across three surfaces per model. This reduces work until the preview, with the same total model calls if completed. Wall times are illustrative.

### Does it expose whole patches sooner?

As an exploratory check, split each requested region into non-overlapping 32 × 32 squares. Require at least 32 positive validation pixels, leaving 287 squares. Count a square only if every pixel has a decision. In Reader v3 weight order at the first quarter budget rounded down (3, 5 and 8 calls), the bounds increased complete squares from 132 to 139. At half the calls both methods had 265. At three quarters rounded down the counts were 286 and 287. Area order reached 274 with or without bounds at halfway. Thus a sizeable pixel gain may add no whole patches. A square is a coverage proxy. A reading benefit requires a real user trial.

### Reproduction and scope

```sh
python -m unittest discover -s tests
python -m bench.fetch cache
python -m bench.early cache results-early
python -m bench.early_plate results-early early.png
node bench/viewer_check.cjs
```

For the optional three-model run, place the [Reader v4](https://huggingface.co/archie-fox/vesuvius-lite-onnx/resolve/283173c08d50e5fc6b4161edcec71bc639a38982/reader-v4-int8.onnx) and [Argus v3](https://huggingface.co/archie-fox/vesuvius-lite-onnx/resolve/283173c08d50e5fc6b4161edcec71bc639a38982/argus-v3-int8.onnx) files in a directory called models with their original names. The benchmark checks both SHA-256 digests before loading. No upload, remote inference or API key is required.

```sh
python -m bench.early cache results-all --additional models
python -m bench.viewer results-all preview.html
```

The figure uses only Reader v3. The viewer build requires all three. The Node check exercises the committed viewer's display function in a stub document. For inference, each live half-run and completion precedes a separate ordinary batch and the pinned Lite reference. The reference enumerates the parent grid independently and memoizes predictions for repeated normalized tiles. All nine completed maps exactly matched both references on this backend. Additional schedule and cutoff comparisons reuse the same tile scores. Five budgets (one tile and 25%, 50%, 75% and 100% rounded down), five cutoffs (0.30 through 0.70), three orders, three surfaces and three models give 675 configurations, including full-budget checks. None changed a retained classification at completion. These are repeated measurements, not 675 independent trials. All comparisons are against the corresponding model's own completed output.

[Report a reading trial](https://github.com/kiranrichdad-lab/inkbatch/issues/new?template=reading-trial.md). Record the model, order and budget. Was a candidate worth inspecting earlier? How long until you could make a decision using your usual workflow? A case with no benefit is useful.
