# Try InkBatch Focus Mode in VC3D

A reviewer can choose one 128 × 128 patch with VC3D's existing **BBox** control. The companion watches the private picker's saved project, asks the native project library for the selected volume and box, advances the remaining tiles for that region first and writes a new review project. The same CPU session then completes the rest. This is a local project integration. VC3D has no new toolbar button and the reviewer opens the generated output separately. No editor plugin, socket, remote service or changes to the signed app are required.

## Inspect the included samples

Use the separate projects archive for a quick review without inference. Extract the entire folder first. With VC3D available, open the **Review/inkbatch.vcproj** file under a scroll. Keep its sibling folders in place. The empty object store belongs to that sample. Use a disposable copy if making annotations.

1. Start with **pherc0139-w016**. Keep the CT volume active. In the XY view, use the focus location **1856, 320, 8**. If necessary, zoom in to the selected region.
2. In the volume overlay selector, compare **02-Auto** and **03-Focus** at equal work, then switch to **04-Complete**. Use nearest sampling, a full 0 to 255 window and high opacity. Use the grayscale map with intensity-based alpha disabled for a direct comparison. Each layer can also be selected as a volume.
3. **01-Preview** is the state before the request. On all four prediction layers, white (255) means predicted ink, dark (32) means predicted background, mid-grey (127) means pending, and black (0) is outside the sample. On **05-Labels**, black means no validation data. On **06-Disagreement**, white marks errors in the completed prediction on labelled pixels. Black on this last layer includes unlabelled locations.
4. Compare the same location in all layers. Check **pherc1667-w029** before judging. The completed model is frequently wrong on the labelled part of that patch.

| Sample | Region, zero-based | Local focus X, Y, Z | Auto and Focus calls | Pending pixels, Auto → Focus | Additional calls to target, Auto → Focus |
|---|---:|---|---:|---:|---:|
| PHerc. 814 / 46527 | 9 | 320, 320, 8 | 5 of 14 | 4 → 0 | 3 → 2 |
| PHerc. 139 / w016 | 12 | 1856, 320, 8 | 7 of 20 | 12,883 → 0 | 10 → 2 |
| PHerc. 1667 / w029 | 22 | 1984, 1472, 8 | 9 of 32 | 16,384 → 0 | 10 → 1 |

![Three Reader v3 comparisons, rendered from the actual Zarr values](evidence/vc3d/InkBatch-VC3D.png)

These are flattened, depth-pooled sample arrays. The 17-plane CT volume preserves only the requested regions. Gaps are padded with zeros. Decision maps are 2D and repeated at every depth for display. Neither their depth nor the unit voxel spacing denotes a physical ink thickness or calibrated distance. Use regions.json for exact local XYZ and parent row and column coordinates. Never overlay these demo grids on an unflattened scan. The w016 validation sample uses the w029 CT path specified in the upstream mapping.

## What the tests establish

The native helper uses [VC3D's project library](https://github.com/ScrollPrize/villa/blob/c8f498097390750cf514c4029281f332ed863a15/volume-cartographer/core/src/VolumePkg.cpp), including the same setFocusBounds operation as [the application](https://github.com/ScrollPrize/villa/blob/c8f498097390750cf514c4029281f332ed863a15/volume-cartographer/apps/VC3D/CState.cpp). It creates a new local store and project, reopens the saved selection and verifies that each overlay resolves. The watcher reads only its own newly created picker. Use a private directory with trusted data. C++ ABI compatibility is specific to the tested release.

- Nine live trials covered Reader v3, Reader v4 and Argus v3 on three surfaces. The representative target is the patch nearest the centroid of the requested patch centres, chosen from coordinates alone. Auto had a separate live run to the same call budget. Every focused run finished with byte-identical float32 scores to the corresponding full CPU benchmark across 4,030,464 comparisons. These are 1,343,488 positions repeated across three models. The native reader also matched 342,589,440 exported byte samples, including repeated display planes.
- An exhaustive test used the native library to write and reopen every selection. The automatic run generated fresh tile scores. Each alternative then replayed those scores from the same quarter prefix. Of 246 selections, 13 were already settled. Of the remaining 233, 219 finished earlier, 14 tied and none took more calls. The median additional count fell from 8 to 2. The 246 replays are dependent observations, not individual users or separate inference benchmarks.
- At the focused target's completion, 212 of 233 selections left more pixels pending outside the target than Auto at the same budget. The median increase across the 233 was 19,624. Total model work to finish everything is unchanged. Use Focus for a specific question and Auto for general coverage. No end-to-end speedup or improved reading accuracy has been established.
- A separate running watcher received an invalid multi-patch box, then a valid off-centre box saved by another process through the native setter, on all three surfaces. Each invalid request left the job waiting. Each valid request finished the correct patch and preserved the final scores. The 28 unit tests include axis order, padding, inclusive edges, invalid selections and a concurrent save.
- All nine relocated projects passed a four-second offscreen VC3D startup check. A missing project returned exit code 2. All three additional seven-volume review projects opened after relocation. Offscreen OpenGL was unavailable and a separate desktop screen capture failed. These startup checks do not establish visual rendering or mouse interaction. No human reviewer is counted.

## Accuracy and scope

The method reorders inference. It cannot fix a wrong model. The Reader v3 central patches disagreed with 2,574 of 16,384 labelled positions on PHerc. 814, 0 of only 464 on PHerc. 139, and 1,799 of 1,965 on PHerc. 1667. The latter two labelled subsets contain no positive labels. They do not establish whether predictions elsewhere in those windows are correct. Across the full three-surface validation mask, Reader v3 disagreed at 111,265 of 721,550 positions. These numbers apply to these samples and settings only. There is no claim of a new letter or word.

[Live trials](evidence/vc3d/trials.json) · [All selections](evidence/vc3d/native.csv) · [Validation](evidence/vc3d/validation.csv) · [Watcher checks](evidence/vc3d/watch.json) · [Startup](evidence/vc3d/startup.json) · [Review projects](evidence/vc3d/projects.json) · [Data and model credits](NOTICE.md)

## Run a new selection on Apple Silicon

Start in the source directory with Python 3.12, the [listed dependencies](requirements.txt), Apple command line tools and the trusted [VC3D release](https://github.com/ScrollPrize/villa/releases) already available. The tested arm64 archive was VC3D-c8f4980-2026-12-26-macos-arm64.zip, SHA-256 c8b8edd79925061de91ff55fe71c0bb1db076b123f06fa10c68dc65a4a02915f. The helper checks the native libraries against [pinned digests](bench/vc_headers.json) and rejects other builds. The first build downloads 40 verified public headers from VILLA, OpenCV and nlohmann/json into the specified local build directory. The sample fetch downloads verified public inputs including Reader v3. Skip fetch with an existing matching cache. Add --offline on later builds to reuse the local headers. No account or paid endpoint is used.

```sh
APP="/Applications/VC3D.app"
python -m bench.vc_build "$APP" build/native
python -m bench.fetch cache --only pherc0139-w016
P=build/native/bin/project
R=build/native/bin/libinkreader.dylib
python -m bench.vc_focus "$P" "$R" cache result-interactive --tag pherc0139-w016 --interactive
```

Use a fresh output folder for each session. Open result-interactive/Choose/inkbatch.vcproj, leave the CT base selected and keep BBox unchecked while entering both corners. For region 12, enter **1792, 256, 0** and **1919, 383, 16**, then enable BBox. Any smaller box wholly inside that region works. Select only once. The watcher polls for up to 30 minutes. It rejects disabled, out-of-region, cross-patch and wrong-volume selections. The first valid saved box triggers the job. Open result-interactive/Review/inkbatch.vcproj for the first completed patch, then Complete/inkbatch.vcproj for final predictions. Interactive runs skip the redundant Auto comparison. This pilot supports only the three pinned cases, and uses the five explicitly verified sparse zero-fill chunks on PHerc. 814. Do not treat arbitrary missing downloads as background.

## Repeat the full test

With the same shell variables, follow the [model instructions](PROGRESSIVE.md#reproduction-and-scope) for the two optional exports in models/. The first two commands below prepare the data and reference runs. Use fresh output directories and run with Python assertions enabled.

```sh
set -eu
python -m bench.fetch cache
python -m bench.early cache baseline --additional models
python -m unittest discover -s tests
for model in reader-v3 reader-v4 argus-v3; do
  for tag in pherc0814-46527 pherc0139-w016 pherc1667-w029; do
    python -m bench.vc_focus "$P" "$R" cache "runs/$model-$tag" --tag "$tag" --model "$model" --models models --baseline baseline
  done
done
python -m bench.vc_matrix "$P" "$R" cache models runs baseline audit
python -m bench.vc_watch_check "$P" "$R" cache watch --baseline baseline
python -m bench.vc_boot "$APP/Contents/MacOS/VC3D" runs startup.json
python -m bench.vc_review "$P" "$R" cache runs portable
python -m bench.vc_plate portable comparison.png /System/Library/Fonts/Supplemental
```

## Independent trial

Choose an unfamiliar patch first. Record the time from selection to a confident decision, then compare with your ordinary workflow at the same budget. Report whether the patch was useful, misleading or inconclusive. Record any wait for the next project and any missing overlay. An example where it wastes time is valuable. [Share a trial or bug report](https://github.com/kiranrichdad-lab/inkbatch/issues/new?template=reading-trial.md).
