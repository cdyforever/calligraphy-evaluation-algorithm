<div align="center">

<img src="docs/banner.svg" alt="Calligraphy Evaluation Algorithm" width="100%">

<br>

![Python](https://img.shields.io/badge/Python-3.7%20--%203.9-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.8-005CED?logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-5C3EE8?logo=opencv&logoColor=white)
![Release](https://img.shields.io/badge/models-v1.0-c8102e)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey)

[简体中文](README.md) · **English**

</div>

---

> [!NOTE]
> This English document is a condensed version of the [Chinese README](README.md), which is the authoritative reference. Chinese comments and identifiers in the source code are kept as-is.

## Table of Contents

- [Overview](#overview)
- [Highlights](#highlights)
- [Quick Start](#quick-start)
- [Input and Output](#input-and-output)
- [API Reference](#api-reference)
- [Pipeline](#pipeline)
- [Scoring](#scoring)
- [Models](#models)
- [Project Layout](#project-layout)
- [Algorithm Review and Optimization Notes](docs/ALGORITHM_REVIEW.md)
- [Known Issues and Limitations](#known-issues-and-limitations)
- [Contributing](#contributing)

---

## Overview

`calligraphy_evaluation` is a **handwriting evaluation library for Chinese characters**. Given a user's writing — either a dot-matrix pen trajectory or a photo of a practice sheet — it compares the strokes against a standard-character template and returns a **total score, per-dimension scores, a star rating, problem labels, and natural-language comments**.

Evaluation happens at four levels:

| Level | What is measured | Typical problems |
| :--- | :--- | :--- |
| **Character** | Bounding-box height/width, area, centroid, contour IoU | Character too large, written too high |
| **Component** | Component contour, relative position and direction between components, intra-component stroke spacing | Left/right components too close, top/bottom components misaligned |
| **Stroke** | Stroke length, position, direction, topology between strokes (detached / connected / tangent / crossed) | Horizontal stroke too short, vertical stroke slanted, strokes that should be separate are joined |
| **Segment** | Length ratio, angle and curvature of each corner-delimited segment | Wrong fold angle, wrong curvature on a falling stroke |

Beyond Chinese characters, the same framework evaluates **pen-control drills, pinyin and symbols** using skeleton-shape similarity, with no deep model involved.

## Highlights

- **Two input modalities** — real-time trajectories from a dot-matrix pen SDK, or offline evaluation of practice-sheet photos (layout analysis + stroke extraction).
- **Stroke-level alignment** — a CNN stroke embedding plus trajectory geometry build a cost matrix; the Hungarian algorithm (`munkres`) solves the assignment, so strokes written backwards still match.
- **Explainable** — every deduction traces back to a dimension, a stroke and a segment, with labels such as `more` / `less` / `shake` / `mis_direct`.
- **Comments included** — label-driven text generated from a corpus, covering overall, structure, stroke, stroke order and stroke count.
- **Rejects invalid samples** — wrong characters and wrong stroke counts are caught before scoring and reported with a specific reason instead of a low score.
- **CPU-only inference** — all models load as ONNX or Caffe; no GPU required.

## Quick Start

> [!IMPORTANT]
> A full evaluation depends on a **standard-character template library** (MySQL) and a **user writing record store** (MongoDB). Neither is included in this repository, and the connection settings live in `calligraphy_evaluation/config.py`, so **a cloned copy cannot run a complete evaluation out of the box**. If you only want to read the code or reuse individual algorithm modules, skip step 3.

### 1. Install dependencies

```bash
git clone https://github.com/cdyforever/calligraphy-evaluation-algorithm.git
cd calligraphy-evaluation-algorithm

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install aiohttp              # imported by core.py, missing from requirements.txt
```

Python **3.7 – 3.9** is recommended. `requirements.txt` pins old versions (`scikit-learn~=0.24.1`, `scipy~=1.6.2`, `pillow==8.2.0`) that may need adjusting on Python 3.10+.

### 2. Download the models

Model files are not committed (~336 MB); they are published as GitHub Release `v1.0`:

```bash
python download_models.py
```

The script downloads all 9 files into `calligraphy_evaluation/models/` and skips files that already exist. You can also download them manually from [Releases](https://github.com/cdyforever/calligraphy-evaluation-algorithm/releases/tag/v1.0).

### 3. Configure the databases

Point `MYSQL_CONFIG`, `MONGO_CONFIG` and `STD_CHAR_VERSION` in `calligraphy_evaluation/config.py` at your own template and record databases. The standard-character schema is `StdCharInfo` in [`resource/static/models.py`](calligraphy_evaluation/resource/static/models.py).

### 4. Run an evaluation

```python
import asyncio
from calligraphy_evaluation import EvaluateSingleCCharWriting

evaluator = EvaluateSingleCCharWriting()

# norm_stroke_dicts: trajectory normalised into the cell, origin at the top-left corner
result = asyncio.run(evaluator(
    norm_stroke_dicts,
    char_id='肚',
    page_id=67178,
    pos=(0, 5, 5),
))

print(result['score']['total'])   # total score
print(result['num_star'])         # star rating
print(result['comment'])          # per-dimension comments
```

## Input and Output

### Input

**Single-character evaluation** takes a normalised trajectory (`norm_stroke_dicts`); **whole-page evaluation** takes raw SDK data (`app_data`). Both share the same point structure:

```jsonc
{
  "strokes": [                                  // one array = one stroke
    [
      { "y": 0.2265, "x": 0.5907, "width": 0.5779, "timestamp": 1672898808.9342 },
      { "y": 0.2260, "x": 0.5916, "width": 0.6141, "timestamp": 1672898808.9363 }
      // ...
    ]
  ],
  "pageId": "67178"
}
```

| Field | Meaning |
| :--- | :--- |
| `x` / `y` | Dot-matrix coordinates, roughly within `[0, 1]` after normalisation |
| `width` | Pressure coefficient, determines rendered stroke thickness |
| `timestamp` | The SDK records only the first and last point of each stroke; interior points are filled in with `np.linspace` |

Internally each stroke is a `np.float32` array of shape `(N, 4)` with column order **`[y, x, press, time]`**; legacy three-column data is zero-padded on read.

**Photo evaluation** takes a base64 image string (`img_base64`), either a single-cell patch or a whole practice sheet.

### Output

The result is a dict with these main keys:

| Key | Type | Meaning |
| :--- | :--- | :--- |
| `score` | dict | Per-dimension scores and the total, see [Scoring](#scoring) |
| `num_star` | int | Star rating derived from the total score |
| `labels` | dict | Label tree for the seven dimensions; keys end with `_label` |
| `metric` | dict | Raw differences against the template for the same seven dimensions |
| `comment` | dict | `ensemble` / `structure` / `stroke` / `order` / `stroke_num` / `validity` |
| `app_labels` | dict | `invalid` (invalidity type) and `stroke_order` (whether the order is correct) |
| `meta` | dict | Template info: character name, component names, stroke names, structure type |
| `details` | dict | Per-item scores and weights (requires `detail=True`) |
| `feat` | dict | User / aligned user / standard features (requires `feat=True`) |
| `track` | list | User stroke trajectories (requires `track=True`) |
| `img_b64` | str | Rendered writing image (requires `images=True`) |
| `eval_type` | str | `char` / `track` / `pinyin` |
| `page_id` `pos` `char_id` `write_type` | — | Result location, written by the `run()` wrappers |

When the writing is judged invalid, `score`, `num_star`, `labels` and `metric` are all `None`, and `comment.validity` explains why — for example which stroke is missing or extra.

## API Reference

All entry points live in the top-level `calligraphy_evaluation` namespace.

| Entry point | Input | Use case |
| :--- | :--- | :--- |
| `EvaluateSingleCCharWriting` | Normalised trajectory + `char_id` | Single-character trajectory |
| `EvaluateCopybookCCharsWriting` | Raw SDK page trajectory | Whole-page trajectory |
| `EvaluateSingleMixedWriting` | Normalised trajectory | Mixed character/symbol content, routed by `char_id` |
| `EvaluateSingleScrawlWriting` | Normalised trajectory | Pen-control drills, pinyin, symbols (geometric similarity) |
| `EvaluateSingleCCharPatch` | Single-cell image base64 | Single-character photo |
| `EvalCopybookPagePhoto` | Whole-page photo base64 | Whole-page photo, including layout analysis and cell cropping |
| `EvaluateSinglePinyinPatch` | Single-cell image base64 | Pinyin photo |
| `SummarizeBatchResults` | List of evaluation records | Batch summary: common problems, greatest progress, radar scores |
| `CountBatchProblems` | List of evaluation records | Count occurrences of each problem across a batch |

## Pipeline

### Trajectory evaluation

```mermaid
flowchart LR
    A["SDK trajectory<br/>norm_stroke_dicts"] --> B["Preprocessing<br/>timestamps · denoise · join broken strokes<br/>resample · Savitzky-Golay smoothing"]
    B --> C["Validity check<br/>IsInvalidWriting"]
    C -->|invalid| Z["Return reason<br/>extra / missing stroke · wrong character"]
    C -->|valid| D["Stroke matching<br/>MatchStroke"]
    D --> E["Feature extraction<br/>character · component · stroke · segment"]
    E --> F["Alignment<br/>align_cchar_wd"]
    F --> G["Seven-dimension evaluation<br/>Evaluator"]
    G --> H["Scoring<br/>Rater"]
    G --> I["Comments<br/>Commentator"]
    H --> J["Result dict"]
    I --> J
    Z --> J
```

**1. Preprocessing** (`WritingData`, `optim=True`)
Fill in timestamps → `FilterNoise` (normalise pressure, join broken strokes, split off low-pressure pen-lift trails, drop tiny accidental touches) → remove head/tail burrs → resample per unit length and apply Savitzky-Golay smoothing → drop strokes more than 85% covered by earlier strokes.

**2. Validity check** (`IsInvalidWriting`)
`charmodel.onnx` confirms the written character matches the template (for left-right and top-bottom structures the first component is compared as well), then stroke counts are compared. The result is one of `INVALID_TYPE`: `none` / `std_lib` (template not in the library) / `ocr` (recognised as a different character) / `more_strokes` / `less_strokes` / `redo_invalid`.

**3. Stroke matching** (`MatchStroke`)
Pairs each user stroke with a template stroke:

1. Affine-transform the user strokes into the template's coordinate frame (by bounding-box area and centroid);
2. `stroke_match.onnx` produces 512-d stroke embeddings; inner products give appearance similarity;
3. Take the first, middle and last point of each stroke for the trajectory distance, using the smaller of the forward and reversed sums — so **reversed strokes still match**;
4. Combine into `distance / sqrt(1 + cosine)`, pad to a square matrix, and solve with `Munkres`.

The assignment determines the order in which all later features are computed, and stroke-order correctness is judged from it.

**4. Feature extraction** (`ComputeEvalFeature`)
Corner detection is the key step: fit a B-spline and resample at uniform arc length, intersect candidate corners across several (sampling gap, angle threshold) pairs and cluster them, map back to raw track indices, then merge corners that are too close. From that the module derives bounding boxes, centroids and convex hulls for the character and its components; arc length, radians, segment length ratios and curvature histograms for each stroke; and pairwise stroke topology (detached / connected / tangent / crossed).

**5. Evaluate, score, comment**
`Evaluator` produces metrics and labels for seven dimensions; `Rater` maps differences to scores with Box-Cox statistics and aggregates them; `Commentator` selects corpus sentences from the labels. See the next section.

### Photo evaluation

```mermaid
flowchart LR
    A["Whole-page photo"] --> B["Enhancement<br/>adaptive threshold · remove edge shadows"]
    B --> C["QR decoding<br/>WeChatQRCode"]
    C -->|not found| C2["Orientation<br/>orient.onnx"] --> C
    C --> D["Parse page_id<br/>srow / nrow"]
    D --> E["Layout type<br/>compact / dissected / lzz …"]
    E --> F["Cell detection<br/>TextLineAnalyze / BoxAnalyze / LzzAnalyze"]
    F --> G["Per-cell binarisation<br/>pencil / pen / blue pen branches"]
    G --> H["Stroke extraction<br/>StrokeExtractWithPrior"]
    H --> I["Trajectory pipeline"]
```

**QR code** (`QRDetector`): high-fill-ratio candidate zones are proposed on the right side of the page, then decoded with OpenCV contrib's `WeChatQRCode` (`detect.caffemodel` + `sr.caffemodel`), falling back to `cv2.QRCodeDetector` with perspective correction. The payload looks like `page_id#srow_nrow` or `page_id#region_srow_nrow`.

**Layout analysis** (`ParseCopybookPhoto`): the `book_id` routes to one of five layouts (continuous rows, single whole box, dissected grid, practice paper, practice paper with a stroke-order strip); connected components, contours and DBSCAN clustering then locate each cell's four corners, which are perspective-warped to 224×224.

**Per-cell processing** (`crop_blocks`): illumination normalisation first, then the writing medium (pencil / black pen / blue pen) is inferred from colour statistics; red and green printed grid lines, centre lines and borders are erased, and cells with too little ink are discarded.

**Stroke extraction** (`StrokeExtractWithPrior`): the template character is colour-coded by stroke category into 24 colours and averaged with the user image, then fed to `stroke_extract_prior.onnx` for instance segmentation; masks go through NMS-with-merge, are skeletonised into trajectories, and `StrokeRank` reorders them to the template order, fixes direction, and tries merging or splitting when stroke counts disagree.

## Scoring

### The seven dimensions

| Dimension | Key | Main metrics |
| :--- | :--- | :--- |
| Character | `ensemble` | `distance`, `delta_h`, `delta_w`, `delta_area` |
| Component | `component` | `distance`, `delta_h`, `delta_w`, `delta_area`, `delta_overlap` |
| Structure | `structure` | `included_radian`, `delta_dist`, `delta_mv` |
| Stroke | `stroke` | `delta_len`, `std_len`; segments add `delta_ratio`, `delta_curv` |
| Stroke relation | `strokes_relation` | `delta_rel` |
| Stroke spacing | `inter_strokes` | `delta_dist`, `avg_delta_dist` |
| Stroke order | `order` | `delta_order` |

### Total score weights

The total is a weighted sum of five components (`functions/eval/param.py`):

| Component | `score` key | Weight | Notes |
| :--- | :--- | :---: | :--- |
| Overall | `ensemble` | 0.10 | Whole-character contour |
| Structure | `structure` | 0.40 | Component contour 0.25 · component relation 0.45 · stroke relation 0.30 |
| Stroke | `stroke` | 0.30 | Stroke length 0.2 · trend 0.4; segment length 0.3 · curvature 0.4 · angle 0.3 |
| Stroke count | `stroke_num` | 0.10 | Always 1 (wrong counts are rejected earlier) |
| Stroke order | `stroke_order` | 0.10 | Whether the writing order is correct |

`total = Σ(weight × score) / Σ(weight)`. All scores lie in `[0, 1]` rounded to three decimals. `structure` is `None` for single-component characters with no structural relations.

### From difference to score

Contour, stroke and segment differences (`delta_*`) are mapped through a Box-Cox transform:

```
y     = (|x|^λ - 1) / λ                  # Box-Cox
y_s   = (y - y_mean) / y_std             # standardise
grade = 1 - y_s / (y_s_max - y_s_min) * 1.25 - 0.625
grade = clip(grade, 0, 1) ** 0.375       # clip, then compress the high end
```

`λ`, `y_mean`, `y_std`, `y_max` and `y_min` are fitted on real samples (see `scripts/statis_script.py`), separately for character, component, adjacent structure, enclosing structure, stroke and segment. Differences beyond the upper bound `y_max` score zero.

Curvature tolerance also depends on stroke type: `SEG_CURVATURE_TOLERANCE_COEF_FOR_STROKE` gives a per-segment scale factor — `1.0` for straight strokes such as 横 and 竖 (strictest), `0.1` for 点 (most lenient), and `0.5 / 0.25 / 0.1` for the first, middle and final segments of multi-segment folds.

Stroke relation, overlap, stroke spacing and stroke order use a linear mapping instead: `score = 1 - clip(|x| / max_x, 0, 1) ^ factor`.

### Defect-amplifying weights

Except at the total-score level, sub-items are aggregated with **dynamic weights** rather than fixed coefficients:

```
w_i   = (1 - score_i) ^ factor * coef_i   # lower score, larger weight
score = Σ(w_i * score_i) / Σ(w_i)
```

So **the more severe a problem, the more it affects the result**. The `base` parameter pulls weights toward uniform to avoid a single item dominating; `factor > 1` amplifies the effect, and the stroke-spacing level (`DEFECT_ITS_FACTOR = 2.0`) is the only one above 1.

Stroke aggregation uses the template stroke length `std_len` as the coefficient, so longer strokes weigh more. An extra or missing head or tail segment costs 2.5% each.

### Implementation details worth knowing

- **The total-score level uses fixed coefficients**, with no defect amplification — inconsistent with the other levels.
- **Missing structure score inflates the total**: when `structure` is `None` the weight denominator drops from 1.0 to 0.6; the actual effect depends on the score distribution.
- **Stroke-count score is always 1**: wrong stroke counts are rejected during the validity check and never reach scoring.
- **Component statistics are unused**: `COMPONENTS_STATIS` never takes effect because of an initialisation-order bug, so components share `ENSEMBLE_STATIS` with the character.
- **Comments report only the single worst issue** per category — component, structure, stroke relation, stroke spacing, stroke and segment each contribute at most one comment.

### Star rating

`num_star` is mapped from the total score by fixed intervals:

| Total score | `(0.90, 1.00]` | `(0.85, 0.90]` | `(0.80, 0.85]` | `(0.70, 0.80]` | `(0.60, 0.70]` | `(0.50, 0.60]` | `(0.30, 0.50]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rating | 10 | 9 | 8 | 7 | 6 | 5 | 4 |

Intervals are left-open, right-closed. A total of ≤ 0.30 is not covered and yields `None` (see [Known Issues](#known-issues-and-limitations)).

### Batch summary

`SummarizeBatchResults` adds three things on top of per-character evaluation:

- **Common problems** (`problems`): aggregated along a problem tree (order, invalid, overall, component, component relation, stroke relation, stroke, segment); a problem must appear **≥ 3 times** to count, and the top 5 by sample count are kept per category.
- **Greatest progress** (`progress`): the difference between the lowest and highest score for the same character across attempts, taking the largest.
- **Radar scores** (`radar`): stroke count and order are **correctness rates**, while overall, structure and stroke are **mean scores**; a summary sentence is generated from them.

`CountBatchProblems` further deduplicates common problems by comment text and counts them, for class-level statistics.

## Models

Nine files, about 336 MB in total, all fetched by `python download_models.py`.

| File | Size | Loaded in | Purpose |
| :--- | ---: | :--- | :--- |
| `charmodel.onnx` | 109.4 MB | `match_char/ocr_model.py` | 256-d glyph embedding plus cosine similarity against the whole standard-character list. Used for validity checks, pinyin similarity and restricted-vocabulary OCR |
| `stroke_extract_prior.onnx` | 176.6 MB | `stroke_extract/stroke_extract.py` | Stroke instance segmentation conditioned on a colour-coded template prior (photo evaluation) |
| `trajectory.onnx` | 36.6 MB | `photo_process/trajectory.py` | Stroke-likelihood map, a fallback when pencil binarisation fails |
| `orient.onnx` | 6.8 MB | `photo_process/rotate_image.py` | 4-class page orientation (0/90/180/270), used to rotate and retry when QR decoding fails |
| `stroke_match.onnx` | 5.9 MB | `match_strokes/stroke_match_model.py` | 512-d stroke embedding driving stroke assignment and merge/split decisions |
| `detect.caffemodel` + `.prototxt` | 1.0 MB | `photo_process/qr_detector.py` | QR detection (OpenCV `WeChatQRCode`) |
| `sr.caffemodel` + `.prototxt` | 0.03 MB | `photo_process/qr_detector.py` | QR super-resolution (OpenCV `WeChatQRCode`) |

> [!NOTE]
> The code also references two models that are **not published in the release**: `stroke_extract.onnx` (the legacy `StrokeExtract`, commented out in `core.py`) and `ppocr_qp.onnx` (the `ocr_paddle/` package, which has no callers). Instantiating either class will fail because the file is missing.

## Project Layout

```
calligraphy_evaluation/
├── core.py                 # Public entry points: trajectory + photo evaluation
├── znxz.py                 # Batch summary: common problems, radar scores
├── config.py               # Database connections, STD_CHAR_VERSION, model directory
├── functions/
│   ├── label.py            # Label and enum definitions
│   ├── algorithm/          # Core algorithms
│   │   ├── check_char_validity.py   # Writing validity check
│   │   ├── filter_noise.py          # Denoising, joining broken strokes
│   │   ├── match_strokes/           # Stroke assignment (ONNX + Munkres)
│   │   ├── match_char/              # Glyph verification and restricted OCR
│   │   ├── match_segments.py        # Segment assignment
│   │   ├── geom_feat/               # Corners, stroke/component/character geometry
│   │   ├── stroke_extract/          # Stroke extraction from images and reordering
│   │   ├── photo_process/           # QR code, layout analysis, cell cropping
│   │   ├── trace_control.py         # Pen-control similarity
│   │   └── radical_feature/         # Radical features (exported but not yet wired in)
│   ├── preprocess/         # Data parsing and feature assembly
│   │   ├── parser.py                # Trajectory / template / page parsing
│   │   ├── to_feat.py               # Feature computation entry point
│   │   └── custom_type/             # WritingData, EvalFeature, Evaluation, …
│   ├── eval/               # Evaluation, scoring, comments
│   │   ├── evaluator.py             # Seven-dimension evaluation
│   │   ├── rater.py                 # Scoring and star rating
│   │   ├── commentator.py           # Comment generation
│   │   └── language/                # Comment corpus
│   └── utils/              # Rendering, geometry helpers, copybook generation
├── resource/               # Data access layer
│   ├── static/             # MySQL: standard characters, pages, lessons
│   └── dynamic/            # MongoDB: user writing records
└── scripts/                # Offline tooling
    ├── export_resource_script.py    # Import standard characters and page resources
    ├── statis_script.py             # Fit Box-Cox scoring parameters
    ├── to_coco_format.py            # Export COCO-format training data
    ├── check_wd_script.py           # Manual annotation and result inspection
    └── gen_copybook/                # Generate copybook images and JSON
```

## Known Issues and Limitations

**Security**

- `config.py` **hardcodes remote MySQL and MongoDB hosts, usernames and plaintext passwords**, and connections are opened at import time. Rotate these credentials and read them from environment variables before publishing the repository.
- The `List` / `Dict` fields in `resource/__init__.py` and the result serialisation in `core.py` use `eval()` to parse strings, which is a code-execution risk; `json.loads` would be safer.

**Data dependencies**

- The standard-character library is not shipped. Before evaluating you must prepare the `StdCharInfo`, `PageInfo` and `PageTempInfo` tables in MySQL and make sure `STD_CHAR_VERSION` matches the stored version, otherwise you get "标准字未入库".
- `STD_CHAR_VERSION` is a hardcoded version string, and `StdCharInfo` uses `char_id` as its primary key, so multiple versions of one character cannot actually coexist in the same table.

**Code status**

- `scripts/check_wd_script.py`, `statis_script.py` and `visual_script.py` still import renamed-away APIs (`EvaluateSingleNormWriting`, `ParseSingleNormWriting`, `EvaluatePageWriting`) and cannot run as-is.
- `transfer_db_schema_version.py` depends on a `user_writing_conn` package that is not in this repository.
- The `ocr_paddle/` package and `stroke_extract/test_comment.py` have no callers; `radical_feature/` is exported but not wired into evaluation.
- Stroke matching cannot handle a sample that has both extra and missing strokes (noted in the source comments).
- Comment point selection for segment length ratio mistakenly uses the angle attention array (a typo in `commentator.py`).
- Relative stroke-position evaluation (`STROKE_POS_*` constants and score items) is commented out and does not affect scoring.
- `Rater.score_to_rank` does not cover totals ≤ 0.30, so `num_star` returns `None` instead of 0.
- `requirements.txt` omits `aiohttp`; the six scripts under `gen_copybook/` contain a large amount of duplicated code.

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feat/your-feature`
3. Commit your changes: `git commit -m "feat: describe your change"`
4. Push the branch: `git push origin feat/your-feature`
5. Open a Pull Request

If you find an algorithm problem or want to discuss evaluation criteria, please open an [Issue](https://github.com/cdyforever/calligraphy-evaluation-algorithm/issues).

---

<div align="center">
<sub>For commercial use or redistribution, please confirm the licence terms with the maintainer — the repository does not yet include a LICENSE file.</sub>
</div>
