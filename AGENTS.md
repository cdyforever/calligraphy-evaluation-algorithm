# AGENTS.md

## Repository Overview
Calligraphy evaluation engine (`calligraphy_evaluation`) using geometric feature extraction, ONNX Runtime models, and rule-based rating/commenting.

## Branch & PR Rules
- Default branch is `master`. Use feature branches and PRs unless the repository owner explicitly requests a direct push to `master`.
- Do not commit model binaries under `calligraphy_evaluation/models/` (downloaded via `python download_models.py` from GitHub Release `v1.0`).
- Never commit database hosts, usernames, or passwords in `calligraphy_evaluation/config.py`.

## Verification Commands
- Syntax check (all 114 Python files):
  `python3 -m compileall -q calligraphy_evaluation download_models.py`
- Offline core slice (L2, no DB required):
  Run `WritingData` + `StdCharWritingData` + `ComputeEvalFeature` + `Evaluator` + `Rater` + `Commentator` (and `ComputeTracesSimilarity`) on synthetic strokes by importing submodules directly, bypassing eager imports in `calligraphy_evaluation/__init__.py`, `functions/algorithm/__init__.py`, and `functions/eval/__init__.py`.
- ONNX model verification (L2):
  Download Release `v1.0` weights via `python download_models.py`, then verify `IsInvalidWriting` (`charmodel.onnx`) and `onnxruntime.InferenceSession` across all 5 `.onnx` models.
- Full pipeline (local L1):
  Install `requirements.txt` (requires `opencv-contrib-python` for `createHausdorffDistanceExtractor` and `wechat_qrcode`, plus `peewee-async==0.7.2` for `PooledMySQLDatabase`), run `python download_models.py`, configure MySQL/MongoDB in `config.py`, and run `EvaluateSingleCCharWriting`.

## Known Module Boundaries & Invariants
- Importing `calligraphy_evaluation` eagerly instantiates ONNX models in `core.py` and DB pools in `resource/`. Keep pure geometry and scoring modules free of DB/ONNX imports.
- `morphology.skeletonize` outputs must be normalized with `(mat > 0).astype(np.uint8) * 255` before OpenCV calls (`cv2.dilate`, `cv2.threshold`) for `scikit-image>=0.20` compatibility.
- Legacy scripts (`scripts/check_wd_script.py`, `statis_script.py`, `visual_script.py`) reference renamed APIs and are currently broken; `ocr_paddle/` and `radical_feature/` are unwired.
