# Phase 07 — Integration and quality verification

This record summarizes local verification completed for the FastAPI backend
and React frontend. Local execution is not equivalent to a remote CI run or a
public deployment.

## Automated checks

- Backend: `python -m pytest -q` — **80 passed**, one
  `StarletteDeprecationWarning` related to `httpx` and `starlette.testclient`.
- Frontend: `npm run lint` — passed with no lint errors or warnings.
- Frontend: `npm run build` — passed; Vite emitted an advisory for a generated
  chunk larger than 500 kB.
- `git diff --check` — passed. Git reports a line-ending conversion warning
  for `tests/test_api.py` on Windows; it is not a whitespace-check failure.

The final backend run includes API coverage for invalid uploads, mocked
successful predictions, result metadata, image artifact routes, and missing
results/artifacts. Regression tests also verify that loader failures are
wrapped as `ModelLoadError`, inference-time `RuntimeError` returns a sanitized
500 response, and unsupported model names remain 400 responses.

## Live integration checks

After confirming local ports were free, the backend and Vite development
server were started for verification and stopped afterward. The following
were exercised:

- `/api/v1/health` and `/api/v1/models`.
- Image upload and model selection in the browser UI.
- Successful local U-Net and YOLO11-seg predictions.
- Result metadata and overlay, fire-mask, smoke-mask, and original-image
  artifact routes, including image dimension checks.
- API-connected status and rendered result tabs in the frontend.

Observed live UI result IDs:

- YOLO11-seg: `6db373fc724743de85c861774dfdfda5`.
- U-Net: `3cf0b73fcdaf4dc5a9e699d21703fb47`.

Separate direct API verification IDs from the same WSL run:

- U-Net: `2d5158b7e98040a58291138091c2dbf4`.
- YOLO11-seg: `a4cea849d39741c2af1e5593b781664f`.

These IDs refer to local generated output that is not tracked.

## Defects corrected during final integration review

- The model registry now distinguishes `ModelLoadError` from inference-time
  exceptions. Loader failures (including missing checkpoints) are logged and
  returned as a generic `503`; inference-time `RuntimeError` is logged and
  returned as a sanitized `500`. Unsupported model names remain `400`.
- U-Net's loader previously derived `src/` from the checkpoint path using an
  incorrect parent index. That could resolve outside the repository and fail
  to import `firesight` in a fresh WSL runtime. It now uses the configured
  `PROJECT_ROOT / "src"` path. Live WSL inference with the actual checkpoint
  succeeded after the correction.

## CPU latency smoke benchmark

One 256 × 256 image was used per model, with an additional warm-up followed
by five measured requests. Results are one-machine, warm-request latency
observations, not an accuracy or general performance evaluation:

| Model | Mean server processing (seconds) | Mean HTTP round-trip (seconds) |
|---|---:|---:|
| U-Net | 0.264585 | 0.320822 |
| YOLO11-seg | 0.520781 | 0.574217 |

The backend configuration selected CPU. First-request timings that include
model loading are not comparable to these warm means.

## Remaining verification

- The latest observed remote run (`46235806564`, commit
  `d83b213873fcbd4b2e11cb38c0757a839a7c70fb`) failed during test collection
  because the committed workflow did not install PyTorch. The current worktree
  changes the workflow to install CPU PyTorch and the segmentation extra, but
  that change has not run remotely because no push is performed here.
- The `httpx`/Starlette deprecation warning remains non-blocking.
- The Vite bundle-size advisory remains non-blocking.
- Local prediction success verifies application integration, not segmentation
  accuracy. See [Phase 05 evaluation evidence](PHASE_05_DATASET_AND_EVALUATION.md).
