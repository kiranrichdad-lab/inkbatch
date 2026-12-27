# Sources, changes and reuse

The MIT license applies to the original InkBatch software. The underlying scans, labels, model files and third-party code retain their own terms. The evidence image contains transformed data, including a label mosaic, crops and predicted scores, and is shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) subject to the source terms. No raw volumes, model weights or third-party Python modules are bundled.

## Data

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge. [Data and conditions](https://scrollprize.org/data).

Vesuvius Challenge, [9 µm ink labels](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um), aligned 21-slice collection. The benchmark extracts plane 10, pools the public CT arrays in depth and displays a grey mask outside the labelled area. The file manifest records the exact source URLs and checksums. Consult the upstream terms before redistributing derived data.

## Model and prior work

- [Reader v3 by domenicor046](https://huggingface.co/domenicor046/reader-v3), via the [archie-fox INT8 export](https://huggingface.co/archie-fox/vesuvius-lite-onnx), MIT. Model revision 283173c08d50e5fc6b4161edcec71bc639a38982.
- [Vesuvius Lite](https://github.com/archie-fox/vesuvius-lite/blob/e144673f16fbda5f8b9a69a1558f26cedbe0041b/vesuvius_lite/onnx_runner.py), by archie-fox, MIT. The optional reproduction command retrieves and imports this pinned module. Its tiler and CPU runner provide the reference. InkBatch preserves its per-tile z-score and window convention.
- [ScrollPrize VILLA](https://github.com/ScrollPrize/villa/blob/c8f498097390750cf514c4029281f332ed863a15/vesuvius/src/vesuvius/ink_detection/inference/infer.py) already supports parent-grid single-region inference. [Ink SDK](https://github.com/LimeGS/ink-sdk) also exposes a parent-region workflow. The contribution here is joint execution and selective reuse for a list of regions. No priority claim is made for overlap-add, caching, the parent grid, the model or the underlying data.

This project was developed and tested with AI coding assistance. It is independent of the Vesuvius Challenge organisers.

## Related tools and scope of the comparison

- [Chase Hendrick's inkpreview](https://github.com/ChaseHendrick/Scrolls/blob/main/docs/tools/inkpreview.md) already reuses patch predictions across views, with context from the parent canvas. A simple cache matches the batch model-call count here. The benchmark implements that control with Lite. It does not time inkpreview or VILLA.
- [VC3D audit](https://github.com/ChaseHendrick/Scrolls/blob/main/docs/tools/vc3d-audit.md) checks storage and render coverage. [VILLA issue 2058](https://github.com/ScrollPrize/villa/issues/2058) reports a separate remote-cache problem. InkBatch does not diagnose a network fault or repair remote objects. It operates downstream, on already rendered local arrays.
- The additional figure plots threshold decisions and their changes under a controlled outage using the same underlying public data. The same attribution and image terms apply. The terms for code do not grant rights over input data. No claim is made to have invented interval arithmetic or selective classification.


## Interactive replay and print plate

The MIT licence covers original program logic. The transformed CT plane, binary label views, decision maps and comparison graphics in docs/index.html and evidence/replay.png are credited to the sources above and presented under CC BY-NC 4.0 subject to the original terms. Changes include depth pooling, using a single central plane, per-surface display contrast, single-block outage experiments and colour-coded decisions. No raw 3D volumes or model weights are embedded. See [the replay documentation](DEMO.md) for encoding and interpretation.

## Half-budget viewer and inference

The data attribution and CC BY-NC 4.0 conditions above also apply to the transformed comparison plates in evidence/early.png and docs/preview.html. These show binary model decisions and public validation labels with separate masks for pending and out-of-sample positions. The derived measurements use the same source data. The original code is MIT licensed. Additional models are [Reader v4](https://huggingface.co/domenicor046/reader-v4) and [Argus v3](https://huggingface.co/ruiconte/argus-v3) as exported by [archie-fox](https://huggingface.co/archie-fox/vesuvius-lite-onnx/tree/283173c08d50e5fc6b4161edcec71bc639a38982). We redistribute no model weights. The preview uses the same input conventions across all three exports. No authors or organisations have endorsed the results.

## Patch review

The same data credits and CC BY-NC 4.0 terms apply to the transformed maps in docs/patches.html, docs/focus.html and evidence/patch-comparison.png. They display measured binary model decisions, first stable decision times and public labels at the original coordinates. Figures use nearest-neighbour sampling. No model weights or raw CT files are bundled.

## VC3D Focus projects

The same data attribution and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms apply to the transformed data in the companion research projects and native comparison figure, subject to original terms. The CT samples are depth-pooled and recentered in a local grid with gaps. The requested regions, threshold maps and masked validation data are stored as aligned Zarr volumes. 2D maps are repeated through depth for overlay display. The disagreement overlay compares the completed model to validation pixels only. The official VC3D application and its dependencies are separate software. No release binary, third-party headers, full scans or model weights are distributed in this package.
