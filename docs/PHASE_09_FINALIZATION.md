# Phase 09 — Repository finalization

## Status

**PARTIALLY COMPLETE.** Local finalization checks passed. The latest
observable remote workflow failed before the local dependency fix; a new
remote run requires the owner's authorized push or pull request.

## Verified locally

- `git diff --check` passes.
- The full backend test suite passes: 80 tests, one non-blocking
  Starlette/httpx deprecation warning.
- Frontend lint and production build pass; Vite reports a non-blocking
  large-chunk advisory.
- The CI workflow explicitly installs CPU-only PyTorch and the segmentation
  extra required by tests.
- The workflow uses Python 3.12 and runs the backend pytest suite; it does not
  currently define a frontend lint/build job. Those frontend checks were run
  locally in WSL for this review.
- `requirements.txt` and `pyproject.toml` both include the plotting dependency
  used by the training-history utility; the Python dependency ranges are not
  pinned by a lockfile.
- `.gitignore` excludes environment files, datasets, model weights, training
  runs, prediction outputs, and generated reports/plots.
- Static review found `NotImplementedError` placeholders in the separate
  package-level predictor adapters in `src/firesight/models/segmentation.py`.
  This scaffold is not used by the active FastAPI or frontend inference path;
  it remains an explicitly documented limitation, not a blocker for the
  verified app workflow.
- No commit or push was made as part of this phase.

## Remaining before final GitHub readiness

1. Owner reviews the working-tree changes and authorizes the coordinated
   commit/push.
2. Observe GitHub Actions after that push or pull request. The latest observed
   run (`46235806564`, commit `d83b213873fcbd4b2e11cb38c0757a839a7c70fb`)
   failed at test collection because the workflow did not install `torch`.
   The local workflow update installs CPU PyTorch and segmentation extras.
3. Address any remote-only failure before declaring final CI verification.

Existing ignored datasets, checkpoints, and generated result files were
preserved; no broad cleanup was performed. Phase 10 public deployment remains
out of scope.
