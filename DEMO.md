# InkBatch replay | Technical notes

## Use the offline file

Open [docs/index.html](docs/index.html) locally after downloading the repository. A GitHub source preview may display the HTML as text. The same file is the complete static site. Use a current browser with JavaScript, Canvas and gzip DecompressionStream support. The browser needs no installation, weights, account or network calls. Optional links open external documentation. No server receives the selected block, pointer positions or exported CSV.

1. Choose a scroll. The opening cases are PHerc. 814 block 01, PHerc. 139 block 05 and PHerc. 1667 block 25, chosen for illustration. The table covers all 82 trials. In PHerc. 814 block 01 at 0.50 there should be 2,652 neighbouring flips on labelled pixels.
2. Click a sampled square, choose a block from the list or step through the row-major order. The selected block is omitted from a private working copy during generation. The viewer replays one outage at a time. It cannot evaluate arbitrary new regions.
3. Switch between CT and public ink labels. Inspect a point by hovering over or tapping a prediction. With focus on a scan square, arrow keys inspect individual pixels. Shift moves 16 pixels. Enter or Space activates the focused square.
4. Compare zero fill, the full mask and InkBatch. Turn off the orange overlay to view each original zero-fill classification. Click Restore block. Underlying pre-existing omissions on PHerc. 814 remain. Re-selecting a block starts a new outage.
5. Use Export CSV for one trial. The URL fragment stores zero-based scroll, block, cutoff index and restoration state. The screen and exported trial numbers start at 1. Share only the fragment with the public demo URL, never a private filesystem path.

## What is measured

The common 384 × 384 viewport maximizes the number of sampled blocks in a 3 × 3 grid containing the chosen block. Ties favour centring the gap. Dark hatching is outside the sampled set. The first panel uses pooled plane 8 of 17, mapped in amber between the 1st and 99th percentiles per sampled surface. In label view grey cells lack labels. The actual Reader input uses all 17 planes.

The metric cards cover all sampled blocks on that surface, including disconnected regions outside the view. The results table always reports the fixed 0.50 benchmark regardless of the interactive cutoff. In the three-scroll illustration, counts refer only to displayed pixels, including unlabelled areas. Counts across outages repeat the same locations and cannot be interpreted as distinct letters. The mask is a constructed conservative control. Model errors against public labels remain possible even when a decision is stable.

For each outage and cutoff [trials.csv](evidence/trials.csv) gives the following fields.

| Field | Meaning |
| --- | --- |
| surface, trial, state, row, column, cutoff | Surface ID, one-based block, file state, zero-based upper-left Y and X on level 2, threshold |
| labelled, mask_kept, bounds_kept | Labelled population and retained labelled decisions under each policy |
| flips_labelled, flips_outside | Labelled zero-fill decisions different from the restored reference, and the subset outside the withheld 128 × 128 block |
| retained_flips | Reversals on all outputs where the bounds emit a decision |
| extra, extra_label_errors | Additional labelled decisions beyond masking, and their disagreements with public labels |
| extra_positive, extra_labelled_ink | Positive subset of extra decisions, and those with positive labels |
| flips_all | Changes over all outputs, including unlabelled pixels |

In restored mode the CSV compares the restored data with itself. Change counts are zero by definition and are marked N/A on screen.

## Rebuild or verify

From the root use Node 22 or newer for the static test. It needs no npm packages. The committed CSV and checks are required.

```sh
node demo/check.cjs
```

The Python benchmark in [README.md](README.md) produces cache and results. Complete that benchmark first to rebuild the replay. Use the same CPU backend and keep assertions enabled. The exporter verifies the previously recorded counts at 0.50, and stops if they differ. All temporary deletions and restores occur in disposable copies.

```sh
python -m demo.export cache results replay
python -m demo.build replay
node demo/check.cjs
```

The exporter checks original probabilities against the separate-context reference. For each outage it computes zero-filled outputs, independent bounds and the full exposure mask. It records exactly how many of 0.30, 0.40, 0.50, 0.60 and 0.70 each float32 value meets or exceeds. Therefore comparisons are exact at those five cutoffs only. The HTML does not interpolate scores. For each pixel a little-endian word stores the three 3-bit counts at bits 0, 3 and 6, with exposure at bit 9. Individual trial arrays store XOR deltas from the original word array. Gzip keeps the replay compact. The separate reference byte carries its bin count, label validity and ink label. JavaScript computes keep, abstain, change and agreement counts directly from those arrays.

The test checks the exported payload digests, all five cutoff counts, held-out versus restored consistency, regression against the prior 0.50 evidence and sampled display colours. The numerical checks use the saved Python reference and do not constitute independent researcher validation. The complete test counts are in [demo-checks.txt](evidence/demo-checks.txt). The optional print plate uses node demo/figure.cjs with @napi-rs/canvas 0.1.100 available. Fonts may vary. Neither verification nor viewing requires that package.

## Static publishing

The ready-to-serve folder is docs. For [GitHub Pages branch publishing](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site), use the repository's release branch and /docs. No custom Actions workflow, secrets, custom domain or paid hosting are needed. For public review, verify the page without a login, compare the opening example with the values above and test downloading the single HTML. Keep the licence and attribution in the repository. This package does not itself publish anything.
