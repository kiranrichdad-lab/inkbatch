# Run InkBatch through VC Reader on a Mac

Can a reviewer see a stable prediction before all overlapping tiles finish? [Compare three real surfaces in a browser](https://kiranrichdad-lab.github.io/inkbatch/preview.html) without downloading a model. To try the input path used in this experiment, read on.

This optional adapter calls the public VC Reader C API shipped inside the VC3D application. It samples an existing flattened Zarr array directly, then runs InkBatch with a local ONNX model. The model, bounds and schedule still belong to InkBatch. Nothing changes in VILLA or VC3D. No GUI extension, catalogue entry or upstream adoption is implied.

## The interoperability test

We compared two readers of the same local files using an Apple Silicon Mac, Python 3.12, CPU ONNX Runtime and the official VC3D build c8f4980 from 26 December 2026. The reference was the [InkBatch implementation tested before this adapter](https://github.com/kiranrichdad-lab/inkbatch/tree/d6e73ed004ed60d005c49e46aad5651a789ed5db). [Test code](verify_native.py) · [Results and hashes](vc_results.json) · [Input hashes](sources.json).

| Surface | Available CT chunks | Absent | In-bounds byte samples | Model tiles | Requested regions |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc. 814 / 46527 | 38 | 5 | 65,937,152 | 14 | 17 |
| PHerc. 139 / w016 | 69 | 0 | 123,224,064 | 20 | 23 |
| PHerc. 1667 / w029 | 112 | 0 | 200,015,872 | 32 | 42 |
| Total | 219 | 5 | 389,177,088 | 66 | 82 |

All available raw samples in the array extent matched, including edge chunks. Each 17-plane model tile also matched. The comparison uses the 109-depth array at XY level 2 as its own level zero. VC Reader takes XYZ geometry. The returned depth-major samples follow ZYX order. We read integer centres with nearest sampling, CPU only, zero coarser levels and disk cache writes off. The original depth pooling, normalization, tile geometry, model and thresholds stay fixed.

At half the calls, both readers produced identical interval endpoints and classifications at cutoffs 0.30 to 0.70 in steps of 0.10. On completion all 4,030,464 output scores matched byte for byte across three models and three surfaces. The nine runs use the same 1,343,488 requested locations per model. These checks concern numerical interoperability on this backend. They establish neither faster inference nor increased ink accuracy.

The five absent PHerc. 814 keys fail with strict reading. The published benchmark manifest pins their absence, so the pilot uses Zarr zero fill for those keys only. A separate Reader v3 check treats them as unknown and skips every affected tile. Never pin a failed download as an intentional zero on an unverified volume.

## Reproduce one run

Start in the root of the repository with the [ordinary InkBatch environment](../PROGRESSIVE.md) active. Read [source and model credits](../NOTICE.md). Use an existing trusted [VC3D release](https://github.com/ScrollPrize/villa/releases) and Apple command line tools. No installation or changes inside VC3D are necessary. The tested macOS arm64 ZIP was named `VC3D-c8f4980-2026-12-26-macos-arm64.zip`, SHA-256 `c8b8edd79925061de91ff55fe71c0bb1db076b123f06fa10c68dc65a4a02915f`. The latest tag moves. Newer releases require their own compatibility check.

Set the first line to the absolute path of the app. The commands retrieve one header at a fixed revision, check it, compile the local adapter and use only the PHerc. 814 sample. They do not fetch or install VC3D. The header also matched VILLA commit `9adb258d71716921549a73e20a0c6a15cc195cf9` when tested.

```sh
APP="/Applications/VC3D.app"
(
  set -e
  F="$APP/Contents/Frameworks"
  test -f "$F/libvc_reader_c.dylib"
  mkdir -p build/vcr
  curl -fsSL https://raw.githubusercontent.com/ScrollPrize/villa/c8f498097390750cf514c4029281f332ed863a15/vc_reader/include/vc_reader/vc_reader_c.h -o build/vcr/vc_reader_c.h
  echo '4b142fa9f6ac8490e89153bb864bb24526823ecbb44f67854d125e823579a391  build/vcr/vc_reader_c.h' | shasum -a 256 -c -
  clang -std=c99 -O2 -Wall -Wextra -Werror -dynamiclib -Ibuild/vcr bench/inkbatch_vcr.c -L"$F" -lvc_reader_c -Wl,-rpath,"$F" -o build/vcr/libinkreader.dylib
  python -m bench.fetch cache --only pherc0814-46527
  PYTHONPATH="$PWD" python bench/vc_pilot.py build/vcr/libinkreader.dylib cache results-vcr
)
```

Use a fresh output folder. At 7 of 14 calls, open the TIFFs under `results-vcr/preview/`. Black is below 0.5, white is at or above 0.5, grey (127) is pending. There were 95,438 pending pixels out of 278,528 on this machine. The same session continues to `results-vcr/complete/`, saving the final TIFFs and float scores. Compare matching files with the same region number. For a less predictable trial, select an unfamiliar region first. The output is a set of crops. Never stretch a crop to a full-surface overlay. The receipt gives [row start, row end, column start, column end] in the sampled level with exclusive ends.

## Repeat the comparison

```sh
python -m bench.fetch cache
PYTHONPATH="$PWD" python bench/verify_native.py build/vcr/libinkreader.dylib cache results-vcr-check.json
```

For the three-model comparison, add `--additional models` to the last command after following the [optional model instructions](../PROGRESSIVE.md#reproduction-and-scope). Run on a stable, local snapshot. Supported input is a single raw C-order, full-depth uint8 Zarr v2 level with zero fill, using 17 planes or 109 with pooling. XY chunk edges are capped at 512. Compressed stores, remote sources, raw scroll geometry and editing a live source are outside this trial. There is no fallback to another reader on native errors.

## What would genuinely help

Try a surface you already inspect. Record the region, model, order and the point when you would inspect, defer or discard it. Did the preview help you act earlier, or were enough strokes incomplete that you still needed the final map? A neutral or negative result is valuable. [Report a trial](https://github.com/kiranrichdad-lab/inkbatch/issues/new?template=reading-trial.md) with public references only.

Developed with AI coding assistance. See the [VC Reader interface](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/vc_reader/include/vc_reader/vc_reader_c.h) and [VC3D overlay code](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/volume-cartographer/apps/VC3D/overlays/InkDetectionOverlayController.cpp). VC3D, its libraries, the C header, weights and scan volumes are excluded from this code contribution.
