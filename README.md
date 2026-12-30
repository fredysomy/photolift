# PhotoLift

**PhotoLift** turns overhead smartphone captures of physical photo prints into clean, upright, quality-checked JPEGs — with burst-pair stacking, duplicate handling, and a manual review queue.

It finds the print’s four edges, perspective-corrects it, corrects sideways/upside-down photos, checks quality, handles Open Camera `_0`/`_1` burst pairs, and sends anything doubtful to a local Streamlit review queue instead of silently exporting a bad crop.

The design priority is **reliable crops over aggressive automation**: any low-confidence detection, incomplete print, implausible aspect ratio, multiple boundaries, blur, glare, or bad exposure goes to manual review.

---

## Quick start

Requirements: Python 3.11+ (tested on Python 3.14) and a desktop browser for the review UI.

```bash
cd photolift
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Process a folder

```bash
python -m scanner.processor --input input --output output
```

Add an optional empty-board reference for better boundary detection:

```bash
python -m scanner.processor \
  --input input \
  --output output \
  --background config/background_reference.jpg
```

The folder is scanned recursively for `.jpg`, `.jpeg`, and `.png` files (case-insensitive) unless `--no-recursive` is passed. Input files are only read; they are never renamed, edited, or deleted.

### 2. Open the manual review queue

```bash
streamlit run app.py
```

Streamlit prints a local URL (normally `http://localhost:8501`). Run it from the project root, or point it at another queue with:

```bash
PHOTO_SCANNER_QUEUE=/path/to/review/queue.json streamlit run app.py
```

### Try it with the bundled synthetic dataset

```bash
python scripts/generate_samples.py
python -m scanner.processor \
  --input sample_data/input \
  --output sample_output \
  --background sample_data/background.jpg \
  --no-auto-orient
streamlit run app.py
```

This generates 16 synthetic `_0`/`_1` burst captures and writes the review queue to `review/queue.json`. Expected result with `--no-auto-orient`: **5 auto-exported**, **4 needs review**, **7 duplicate rejections**, **0 errors**, **3 stacked exports**. `--no-auto-orient` is used for the demo because the synthetic prints contain no real faces, so vision-based orientation would conservatively hold them for review. The synthetic sample is regenerated deterministically by the script.

---

## What it does

### Boundary detection

`scanner/detector.py` works on a resized copy (`detection_max_dimension`, default 1200 px) and proposes quadrilateral candidates from several independent methods:

- optional background subtraction against an empty-board reference (Lab colour distance),
- colour segmentation against a smooth, border-estimated Lab background surface,
- Canny edges with morphological closing,
- adaptive thresholding in both polarities,
- global Otsu thresholding in both polarities.

It does **not** just take the largest contour. Every candidate must pass validation:

- convex quadrilateral, inside the frame with a margin (touching the edge indicates a cut-off photo),
- area between `minimum_photo_area` and `maximum_photo_area`,
- plausible overhead perspective (interior angles, opposite-side balance),
- aspect ratio close to one of `expected_aspect_ratios`,
- inside-vs-surrounding-ring appearance contrast (rejects contours around details inside the print),
- edge support along the proposed perimeter.

Candidates from different methods are clustered by overlap. The best-supported cluster becomes the detection; cross-method agreement increases confidence. A second disjoint, strongly supported cluster adds `multiple_boundaries`. The background reference is optional; without it, border colour, Canny, adaptive threshold, and Otsu still run.

### Perspective correction

`scanner/perspective.py`:

- orders corners clockwise as **TL → TR → BR → BL** using polar-angle sorting around the centroid, rotated to start at the top-left-most corner,
- validates convexity and rejects degenerate/crossing quads,
- estimates the print size from the **average of opposite sides** and uses `cv2.getPerspectiveTransform` + `cv2.warpPerspective`,
- never forces a preset size or stretches to an arbitrary aspect ratio.

### Quality checks

`scanner/quality.py` flags:

| Flag | Meaning |
|---|---|
| `detection_failed` | No plausible photograph boundary found |
| `incomplete_visibility` | A plausible boundary touches/crosses the frame edge |
| `multiple_boundaries` | Two disjoint, strongly supported photo-like regions |
| `orientation_uncertain` | Upright orientation could not be determined confidently; held for manual rotation |
| `implausible_aspect_ratio` | Shape is plausible but matches no expected print ratio |
| `low_contrast` | Plausible shape but inside barely differs from the board |
| `low_confidence` | Cluster confidence below `minimum_confidence` |
| `blurry` | Interior Laplacian variance below `blur_threshold` |
| `bad_exposure` | Severe under/over-exposure or clipped/dark fractions |
| `glare_suspected` | Clipped near-neutral highlight area above the configured limit, or a large compact interior highlight patch |
| `low_resolution` | Crop’s shorter side is below `min_crop_side_px` |
| `unreadable_image` | File cannot be decoded (reported as an error item) |

Sharpness is measured on the crop interior (a thin outer band is excluded so the crisp crop edge does not mask a blurry print) after resizing to at most 1000 px. The blur threshold is calibrated for this normalized measure.

If any flag is present, the image receives **no output file** and is placed in the manual-review queue. A user can still inspect, correct, and explicitly accept it.

### Two-frame burst handling and stacking

Open Camera burst files normally look like `IMG_20261230_142653_0.jpg` and `IMG_20261230_142653_1.jpg`.

`scanner/deduplication.py` compares:

- **consecutive captures** in capture-time order (EXIF `DateTimeOriginal` + subsecond, falling back to file mtime), and
- explicit `_0`/`_1` files sharing the same base name, even if not adjacent in sort order.

A pair is grouped only when its combined 64-bit DCT perceptual hash (60%) and difference hash (40%) similarity meets `duplicate_similarity_threshold`. **Captured-close-in-time alone never groups images**: a `_0`/`_1` pair containing two different photographs stays separate. When a `_0`/`_1` pair’s similarity is below the threshold, a warning is logged and both images are treated as separate photos.

For a duplicate group:

- the preferred frame is chosen first from clean, successfully detected frames, then by a composite of sharpness, exposure, and detection confidence;
- the preferred frame keeps its original filename; the other frame is not exported;
- the other frame is copied byte-for-byte to `rejected/duplicates/` and recorded in the report with `duplicate_of` and `duplicate_similarity`;
- nothing is automatically deleted. Cleanup is explicit in the review sidebar.

#### Stacking (`_0` + `_1`)

When a clean duplicate frame is available, `scanner/stacking.py` fuses the two captures by default:

1. ECC affine registration on grayscale crops (sub-pixel alignment); if independent crop corners differ too much, it retries using the winner’s corners on the second frame,
2. mean brightness/colour matching so auto-exposure drift does not create a ghost,
3. quality-aware blending: second-frame weight is at most `stack_second_weight` (default 0.5), scaled by the relative composite quality; if the partner is blurry/glared/questionable or registration fails, the sharper clean single frame is used instead,
4. optional output scaling via Lanczos + gentle unsharpening (`stack_output_scale`).

**Resolution reality check:** two 12 MP frames do not create genuine 2× detail. Stacking mainly reduces uncorrelated sensor noise and recovers a little fine detail. With the default `stack_output_scale: 1.0`, stacked output stays at native crop resolution. Setting `stack_output_scale` to `2.0` produces a file with exactly double pixel dimensions for convenience, but that extra size is interpolation/sharpening, not new real detail. Keep `1.0` for the most honest pixels. Registration failure is recorded in `stack_info.reason` and falls back to the preferred single frame.

### Automatic upright orientation

`scanner/orientation.py` detects whether a perspective-corrected print is upright, sideways, or upside-down and rotates it by the needed multiple of 90° clockwise. It uses Apple's **on-device Vision framework** through `scanner/vision_orientation.swift`, compiled automatically once into `~/Library/Caches/photolift/` (no network access, no model download).

Decision order:

1. **People direction (primary).** Vision face `roll` gives an orientation vote for each detected face. The vector from each detected person box's centre to its associated face adds an independent body-direction vote. This resolves tilted faces and mixed group photos. A result is accepted when the winning rotation has at least 55% of the vote weight and at least 66% support.
2. **Text direction (fallback).** If people cues are absent or ambiguous, Vision OCR runs at 0°/90°/180°/270°; only horizontal text-line boxes count. A clearly dominant horizontal-text orientation is accepted.
3. **No confident cue → manual review.** The image is not guessed: it gets the blocking flag `orientation_uncertain` and no output file, and its preview is shown unrotated so the reviewer can choose the rotation. A wrong orientation is treated the same as a wrong crop.

If macOS/Swift is unavailable (or `auto_orient` is disabled), orientation checking is skipped without blocking exports, and a warning is logged in the batch output. `--no-auto-orient` disables it for one run. In the review UI, the detected rotation is pre-selected in the **Rotation** dropdown and the crop preview is shown upright; the reviewer can still override it.

#### Correcting outputs from an earlier batch

To apply the same auto-orientation logic to outputs that already exist (including manually accepted ones), without re-detecting boundaries:

```bash
python -m scanner.orientation --queue review/queue.json --dry-run   # preview
python -m scanner.orientation --queue review/queue.json             # apply
```

Export/manual-accepted files that are confidently misoriented are rotated in place (JPEG 98, EXIF kept). Previously auto-exported files whose orientation is ambiguous are moved back to **Needs review** with `orientation_uncertain`; manually accepted files are never moved back, only rotated when a confident correction is found. Input originals are never touched.

### Output sharpening

`scanner/enhance.py` adds a gentle, configurable luminance-only unsharp mask to final outputs:

- works only on the **L channel** of Lab, so edges get crisper without colour fringing,
- uses noise coring (`output_sharpen_threshold`) so low-level sensor noise is not amplified,
- runs **after** stacking and orientation, immediately before JPEG saving,
- is applied to both automatic exports and manual **Accept crop** saves,
- never affects quality checks: blur/exposure checks still run on the unsharpened crop, so sharpening cannot hide a blurry source,
- previews in the review UI are intentionally unsharpened; the caption shows the sharpening that will be applied on save.

Defaults are deliberately moderate: `output_sharpen_amount: 0.35`, `output_sharpen_radius: 2.0`, `output_sharpen_threshold: 1.5`. Set the amount to `0` to disable, or raise it to `0.45–0.6` for more bite.

Existing outputs can be sharpened once without re-detecting or recropping (markers in `queue.json` prevent double application):

```bash
python -m scanner.enhance --queue review/queue.json --dry-run   # preview counts
python -m scanner.enhance --queue review/queue.json             # apply once
```

Only `exported` and `manually_accepted` outputs with existing files are touched; inputs are never modified. `--force` re-applies even if an output already carries the same sharpening marker. Both rotation-based auto-orientation and sharpening are applied in-place atomically with JPEG quality 98 and EXIF preserved.

### Output, EXIF, and orientation

- Accepted files are saved as JPEG at `jpeg_quality` (default **98**, `subsampling=0`, optimized) with atomic writes.
- JPEG/JPEG originals keep their filename; `.png` inputs become `<stem>.jpg`. Name collisions get `_2`, `_3`, … suffixes. `.jpeg` is preserved as `.jpeg`.
- EXIF orientation is applied to pixels when loading, so every stage works on the visually upright image.
- Output EXIF is cloned from the source where possible; Orientation is set to `1` (normal) and pixel dimensions are updated. Other EXIF fields (camera, timestamp, GPS, etc.) are carried over. If an EXIF block cannot be written, the image is still saved and a warning is logged.
- Automatically detected upright rotation is applied after stacking, so stacked pixels are never rotated relative to each other.
- Rotation selected in review is applied after perspective correction (90° clockwise etc.).
- Manual acceptance writes the native perspective-corrected crop (with the rotation chosen in the UI); stacking is **not** re-applied to a manual edit (the UI says so).

---

## Review UI

Run `streamlit run app.py`.

- **Sidebar:** status filters (`Needs review`, `All photographs`, `All images`, `Exported`, `Duplicates`, `Rejected / errors`) with counts, image selector, **← Previous / Next →** buttons, CSV report download, workspace paths, and the rejection-copy cleanup tool. `All photographs` lists every real photo — including auto-exported and manually accepted ones — and excludes duplicate losers, so it is the view to use when checking every crop one by one. **Accept crop**, **Reject image**, and duplicate restore automatically advance to the next image in the current view.
- **Main area:** status, confidence, aspect ratio, sharpness, glare fraction, detection method/agreement, auto-orientation evidence, warnings, duplicate or stack details.
- **Original + detected boundary:** overlay with the current boundary (green, labelled `TL/TR/BR/BL`), up to three alternative boundaries (orange), and a caption with debug-overlay path.
- **Crop preview:** live perspective-corrected and rotated crop with native and delivered dimensions. The preview is unsharpened; final saves apply output sharpening and the caption reports the current sharpening settings.
- **Adjust corners manually:** draggable coloured handles directly on the original, plus eight exact pixel inputs. Changes are validated (inside image, convex, non-crossing) and saved only when valid. Invalid edits show a warning and revert to the last valid corners.
- **Rotation:** 0°, 90° clockwise, 180°, 270° clockwise. For newly processed items this is pre-set to the detected upright rotation; when `orientation_uncertain` is set the reviewer picks the rotation manually.
- **Accept crop:** writes the JPEG-98 output with EXIF, removes the item from `Needs review`, records any flags it was accepted despite, and advances to the next image in the current view.
- **When detection fails:** **Accept full frame** saves the complete original image without cropping (sharpening and JPEG 98 still apply); **Start manual inset box** places a 5% inset quadrilateral so the reviewer can drag the corners onto the photograph, rotate, and then use **Accept crop**. Neither original images nor anything else is overwritten until you choose an action.
- **Reject image:** copies the original to `rejected/manual/`, removes any output for that item, and marks it manually rejected.
- **Retry detection with different parameters:** per-image sensitivity, minimum area, aspect tolerance, minimum confidence, and optional uploaded background reference. The queue/report/debug overlay update immediately. A clean retry still waits for **Accept crop**.
- **Duplicates:** show the duplicate relation and whether the frame contributed pixels to stacking; **Restore as an independent photograph** reruns detection and puts the frame back into the queue.
- **Cleanup:** the checkbox + **Delete rejection copies** button deletes only the copies in `rejected/duplicates/` and `rejected/manual/`. Input originals are never touched; cleanup is blocked if the rejected folder overlaps the input folder.

### Persistence and re-running the batch

`review/queue.json` is the source of truth for the UI and the CSV report. Manual accept/reject decisions are preserved across batch re-runs when the original file’s size and mtime are unchanged. Manually accepted outputs are not overwritten by the automatic pipeline; rejected items stay rejected. Unaccepted corner edits or retries persist in `queue.json`, but a new batch run recomputes those non-manual items.

If you change an input file, its queued manual decision is discarded for that file and it is processed fresh.

---

## Configuration

Edit `config/settings.json`.

| Key | Default | Description |
|---|---|---|
| `background_reference` | `null` | Optional path (relative to the project/working directory, or absolute) to an empty-board capture. Missing/unreadable references log a warning and are ignored. |
| `detection_sensitivity` | `0.5` | 0–1. Higher lowers mask/Canny thresholds: finds lower-contrast boundaries but admits more noise. |
| `minimum_photo_area` | `0.08` | Minimum fraction of the full frame a candidate must cover. |
| `maximum_photo_area` | `0.90` | Maximum fraction; larger regions are rejected. |
| `expected_aspect_ratios` | `[1.0, 1.25, 1.3333, 1.4, 1.5, 1.6667, 1.7778]` | Allowed print ratios (long/short), covering square, 5:4, 4:3, 7:5, 3:2, 5:3, 16:9. |
| `aspect_ratio_tolerance` | `0.10` | Relative tolerance against the nearest expected ratio. |
| `duplicate_similarity_threshold` | `0.90` | Combined pHash/dHash similarity needed to group burst candidates. |
| `jpeg_quality` | `98` | Output JPEG quality (1–100). |
| `blur_threshold` | `45.0` | Minimum normalized interior Laplacian variance. Increase to send more images to review. |
| `minimum_confidence` | `0.72` | Minimum detection confidence for automatic export. |
| `glare_max_fraction` | `0.05` | Maximum clipped highlight fraction; a compact interior highlight patch at half this fraction also flags. |
| `detection_max_dimension` | `1200` | Longest side used internally for boundary detection. Full-resolution pixels are always used for the output warp. |
| `frame_margin_fraction` | `0.01` | Required margin between corners and frame edges before a photo is called cut off. |
| `min_crop_side_px` | `400` | Crops with a shorter side below this are flagged `low_resolution`. |
| `stack_burst_pairs` | `true` | Fuse a clean duplicate frame into the preferred frame. Set `false` to export the best single frame only. |
| `stack_second_weight` | `0.5` | Maximum contribution of the second frame to the fused result (0–1). |
| `stack_output_scale` | `1.0` | 1.0–2.0. Output size multiplier after stacking/fusion; >1 is Lanczos upscaling, not true extra detail. |
| `auto_orient` | `true` | Automatic upright-orientation detection (macOS Vision faces/body + text fallback). Ambiguous images go to review. |
| `output_sharpen_amount` | `0.35` | 0–2.0. Luminance unsharp-mask strength applied when saving final images. 0 disables; 0.45–0.6 gives more bite. |
| `output_sharpen_radius` | `2.0` | 0.2–10.0 px. Gaussian radius of the unsharp mask; larger values sharpen broader edges. |
| `output_sharpen_threshold` | `1.5` | 0–30. Noise floor: detail below this luminance difference is not sharpened. |

CLI convenience: `--background PATH` overrides `background_reference`, and `--no-auto-orient` sets `auto_orient` to false, without editing the JSON.

### Calibration tips

- Use an empty-board reference captured with the same lighting and resolution; it makes boundary detection strongest. It is optional.
- If good prints keep going to review with `blurry`, lower `blur_threshold`; if blurry captures look acceptable, raise it.
- If a legitimate print size is flagged `implausible_aspect_ratio`, add its long/short ratio to `expected_aspect_ratios`.
- If tightly framed prints are flagged `incomplete_visibility`, reduce `frame_margin_fraction` (but keep it large enough to catch genuinely cut-off prints).
- If clean scans are flagged `low_confidence`, check the debug overlay first. Prefer lowering `minimum_confidence` slightly or improving lighting/background contrast over weakening geometry checks.
- `glare_suspected` can be triggered by prints with large pure-white areas; this is intentional conservatism. Tune `glare_max_fraction` only after reviewing examples.
- No-face, no-text photos (e.g. landscapes) are held with `orientation_uncertain` because upright direction cannot be inferred reliably; rotate them in three clicks in the review UI. Set `auto_orient: false` or pass `--no-auto-orient` if you prefer the old behavior.

---

## CLI reference

```text
python -m scanner.processor --input DIR --output DIR
    [--config config/settings.json]
    [--background PATH]
    [--no-auto-orient]
    [--rejected rejected]
    [--review review]
    [--debug debug]
    [--no-recursive]
```

| Option | Default | Meaning |
|---|---|---|
| `--input` | required | Folder of JPG/JPEG/PNG captures |
| `--output` | required | Folder for accepted high-quality JPEGs and `processing_report.csv` |
| `--config` | `config/settings.json` | Settings JSON; built-in defaults are used with a warning if the default file is missing |
| `--background` | from settings | Empty-board reference override |
| `--no-auto-orient` | off | Skip automatic upright-orientation detection for this run |
| `--rejected` | `rejected` | `duplicates/` and `manual/` preserved copies |
| `--review` | `review` | Queue, previews, logs (`review/logs/processing.log`), and UI state |
| `--debug` | `debug` | Per-image detection overlays (`*.debug.jpg`) |
| `--no-recursive` | off | Only look directly inside `--input` |

`--output`, `--review`, `--debug`, and `--rejected` must not be inside `--input`. A non-zero exit code indicates a fatal batch/config error; individual unreadable images are reported as `error` rows and do not stop the batch.

---

## Files and folders

```text
photolift/
├── input/                         # your original captures (never modified)
├── output/                        # accepted JPEGs + processing_report.csv
├── rejected/
│   ├── duplicates/                # byte-identical copies of duplicate losers
│   └── manual/                    # copies of manually rejected originals
├── review/
│   ├── queue.json                 # queue state, detections, quality, manual decisions
│   ├── previews/                  # crop previews for review items (*.preview.jpg)
│   ├── logs/processing.log        # batch log (in addition to console output)
│   └── components/corner_editor/  # self-contained draggable-corner widget
├── debug/                         # detection overlays (*.debug.jpg)
├── config/settings.json
├── scanner/
│   ├── config.py                  # Settings dataclass, validation, JSON loading
│   ├── models.py                  # result dataclasses/status constants
│   ├── image_io.py                # orientation-aware loading, EXIF, atomic JPEG writing, capture timestamps
│   ├── detector.py                # masks, validation, clustering, confidence, overlay
│   ├── perspective.py             # corner ordering, aspect-preserving warp, rotation
│   ├── quality.py                 # blur/exposure/glare/resolution/flag checks
│   ├── deduplication.py           # pHash/dHash, consecutive + _0/_1 burst grouping
│   ├── stacking.py                # ECC registration, colour match, fusion, optional upscale
│   ├── orientation.py             # auto-orientation voting, Vision helper, existing-output fixer
│   ├── vision_orientation.swift   # on-device macOS Vision helper (compiled automatically)
│   ├── enhance.py                 # luminance unsharp mask + existing-output sharpening utility
│   ├── processor.py               # batch orchestration, report/queue, CLI
│   ├── state.py                   # queue persistence, path handling, CSV report
│   └── synthetic.py               # deterministic synthetic scans for tests/demo
├── scripts/generate_samples.py
├── tests/
├── app.py                         # Streamlit manual-review UI
├── requirements.txt
├── pyproject.toml                 # pytest + ruff config
└── README.md
```

### CSV processing report

`output/processing_report.csv` has one row per input image, in capture-time order (errors last). Columns:

`id, filename, status, status_label, reasons, confidence, detection_method, aspect_ratio, area_fraction, sharpness, composite_score, glare_fraction, crop_width, crop_height, rotation_cw, orientation_suggestion_cw, orientation_source, orientation_confirmed, orientation_confidence, sharpen_applied, sharpen_amount, sharpen_radius, sharpen_threshold, stacked, stack_frames, stack_correlation, stack_output_scale, duplicate_of, duplicate_similarity, used_for_stack, manual, output_path, source_path, capture_time, message`

`review/queue.json` contains the full state behind the report and the UI. Both are rewritten atomically and kept in sync by batch runs and review actions.

---

## Tests

```bash
pytest -q
```

The suite (84 tests) covers:

- corner ordering (unstructured, small rotations, 90° rotation, invalid/bow-tie shapes),
- perspective warp correctness, aspect preservation, rotation reversibility,
- detector accuracy against known synthetic quads, blank-board failure, cut-off detection, multiple-boundary flag, overlay non-mutation,
- quality flags for clean/blurry/glare/blank/low-resolution/bad-exposure cases,
- EXIF orientation and metadata preservation/fallback,
- perceptual hashes, burst-pair grouping, mismatched `_0`/`_1`, non-grouping of merely close-in-time images,
- stacking alignment/noise reduction, disabled mode, flagged-partner downweighting, 2× output option,
- orientation face-roll/body-direction/OCR voting, ambiguity handling, disabled/unavailable backend behavior, orientation-aware pipeline export and review routing, existing-output rotation/move-to-review/dry-run utility,
- luminance sharpening strength/noise floor/colour stability, zero-amount no-op, existing-output sharpening markers/idempotence/dry-run,
- end-to-end sample batch counts/statuses/output side effects, duplicate preservation, report/EXIF, manual-decision persistence across rerun, corrupt-file isolation, recursive discovery, output-name collision rules, empty input,
- config validation.

A session fixture regenerates `sample_data/` automatically if it is missing.

### Validation on the provided real test folders

- On the first 70-image Samsung Galaxy S23 folder (35 `_0`/`_1` pairs, 4000×3000), with `--no-auto-orient`: 70 processed, **33 auto-exported** (32 two-frame stacks, 1 single frame), **2 sent to manual review**, **35 duplicate frames** preserved, **0 errors**, originals unchanged.
- On the 43-image folder used to validate auto-orientation: 4 duplicate frames preserved, **35 upright outputs** (34 auto-exported + 1 manually accepted, all confirmed upright by a second orientation pass), and **4 held for review** with `orientation_uncertain` because face/body/text cues were genuinely ambiguous or absent. Input files were never modified.

These outcomes are conservative by design: ambiguous orientation is reviewed, not guessed.

---

## Known limitations and intentional choices

- **No hallucinated detail / no generative upscaling.** Stacking two frames reduces noise; it does not double optical resolution. `stack_output_scale: 2.0` is an honest Lanczos upscale plus mild sharpening. Output sharpening is a traditional unsharp mask; it improves edge acutance but cannot recover detail that was never captured, and excessive amounts can produce halos.
- **Automatic orientation is conservative and macOS-specific.** It uses Apple Vision face/body direction plus horizontal-text fallback, entirely on-device. Ambiguous or cue-less photos (no people, no usable horizontal text) are not guessed; they go to manual review with `orientation_uncertain`. On non-macOS systems or without Swift/Xcode command-line tools, orientation checking is skipped with a warning and does not block exports.
- **One physical photograph per capture is assumed.** Two real photos on the board trigger `multiple_boundaries` and review.
- **Glare is conservative.** Large clipped neutral areas (including pure-white print content) can be flagged for review.
- **Aspect ratios are a whitelist.** Unusual print shapes need to be added to `expected_aspect_ratios` or they will be held for manual review.
- **Partial visibility at the frame boundary is always flagged.** Overhead captures should leave a small margin around every print.
- **Two-frame stacking is a fusion, not multi-frame super-resolution reconstruction.** It aligns, exposure-matches, and blends a second clean frame; the single preferred frame is always the fallback.
- **Manual acceptance intentionally bypasses automatic flags.** That is why it always requires an explicit click and is recorded with any overridden flags.
- **Stale copies are never auto-deleted.** If a later batch no longer classifies a previously rejected file as a duplicate, its old copy in `rejected/duplicates/` remains until you confirm cleanup in the sidebar.
- **Cleanup only deletes copies under `rejected/duplicates/` and `rejected/manual/`.** It refuses to run if those paths overlap the input directory.
