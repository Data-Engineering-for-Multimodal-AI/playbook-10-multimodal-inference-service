# Changelog

## Unreleased

### Added
- `/metrics` exports a `camera_drift_score` histogram: each frame's camera embedding distance
  from the training mean, divided by the training mean distance. Models trained before this change
  still load and serve, without the score (#11, @henrivalle).

## v1.1.0 (2026-11-26)

Nothing the book shows has changed.

### Added
- `make infer [EPISODE=..] [FRAME=..]`: the book's curl request to the running service.
- `make check-data DIR=...` and `make evaluate DIR=...`: check a folder of your own demonstrations
  in the RLBench layout (frames, telemetry pickles through the safe loader, LFS pointers, counts)
  and score the three versions on them (`scripts/own_episodes.py`, `tests/test_own_data.py`).
- Three measured experiments: `make try-canary-traffic`, `make try-camera-drift`,
  `make try-latency-breakdown` (`experiments/`). None needs the server or Docker.
- README: numbered Run it steps, time tiers, Try this, Use your own data, What you end up with,
  Before production, What it costs.
- CI: the Run it steps (serve, infer, both canaries), Try this 1-3, the own-data checks, and the
  time to first output in a clean devcontainer.
- `make setup` and `make run`. `make setup` installs the locked dependencies and downloads the
  RLBench demonstrations. `make run` trains the three manifests on CPU and replays a short canary
  (`simulate_canary.py --max-samples 5 --canary-traffic 20.0`), then exits. `make serve`,
  `make smoke`, `make clean` and the other existing targets are unchanged.
- `.devcontainer/` so the repo opens in GitHub Codespaces with dependencies and data installed.
- CI: a weekly scheduled run, a `make run` step, and a job that builds the devcontainer and runs
  `make run` inside it.
- `DATA_SOURCES.md`: the datasets and models this playbook uses, with their licenses and citations.
- `make run` writes `.playbook-done` when it passes (ignored by git). `make card` in the
  organization's `.github` repository reads these files and draws a completion card.

### Changed
- README: "What you'll build" is now "How it works", and "Quick start" is now "Run it the way the
  book does", with the same commands.
- README opening: a title that says what you'll do, three sentences on why, the example and what you'll do, then the data engineering problem and what you'll work with.
- Book page numbers now match the printed book (they were Early Release page numbers).
- README: a header image (light and dark), badges for CI, Python, license and Codespaces, a diagram at
  the top of "How it works", and a footer that links the book, all playbooks, and the previous and
  next playbook.
- README: a Troubleshooting section with three common problems and their fixes.
- Dependencies: security patch releases (opentelemetry-api 1.45.1 to 1.45.2).

## 2026.10.1 (2026-10-27)

Checked against the book (Early Release, pages 410–416).

### Fixed
- The book's `python service.py` and `docker run -p 8000:8000 multimodal-inference` (pages 414–415)
  failed to start on a fresh clone: since 2026.10 the service trains when it has no weights, and
  there was no data. It now starts with an untrained model and a warning, as the first edition did;
  `/health` reports `"trained"`. CI runs the image without mounts.

### Changed
- The tests and CI run the canary command as printed (`--max-samples 5`).
- README: page numbers; notes on the printed canary and Docker commands.

## 2026.10 (2026-10-25)

Maintenance update. The code as printed in the book is tagged `first-edition`.

### Fixed
- Telemetry was never used.
  - The joint positions in `low_dim_obs.pkl` sit in `Demo._observations`, which the loader skipped, so every request used zeros.
  - The service now reads the joint positions at the frame it serves.
- `/infer` unpickled any file path a client sent, which allowed code execution through a crafted pickle.
  - Paths are now limited to the data folder (`RLBENCH_DATA`).
  - The loader accepts only RLBench and NumPy classes.
- Bad requests returned 500. They now return 400 (outside the data folder), 404 (missing) or 422 (unusable file).
- `/metrics` sent Prometheus text with the OpenMetrics content type.
- Inference blocked the event loop (async endpoint); it now runs in FastAPI's thread pool.
- Deprecations: `@app.on_event` (now lifespan) and torchvision `pretrained=True` (now `weights=`).
- `download_sample_data.py` downloaded nothing. It now downloads the RLBench `push_buttons` demonstrations from a pinned revision, verifies the SHA-256 and keeps only the files the service reads.

### Changed
- **A trained model.**
  - Before: the fusion head kept random weights, so each restart produced different actions.
  - `train.py` now trains it by behaviour cloning: camera frame plus joint positions, predicting the expert's next joint change.
  - 20 demonstrations train it and 5 others test it: R² 0.56, error 0.0059 rad against 0.0104 rad for no movement.
  - Manifests name their weights and training split.
- **A real canary.**
  - Before: two untrained networks were compared.
  - Now the candidate gets a seeded share of held-out requests, and the baseline answers the same requests in shadow.
  - The rollback checks errors, p95 latency, error against the expert's actions, and divergence.
  - Two candidates are committed: 1.1.0 (wider head, passes) and 1.2.0 (no camera; 5 times faster, rolled back for worse actions).
- **Docker.**
  - Before: Python 3.9 (end of life) with CUDA PyTorch.
  - Now: Python 3.12 slim, CPU-only PyTorch, ResNet-18 weights baked in, non-root user, and data and weights mounted read-only.
- Python 3.12+, with `pyproject.toml`, `uv.lock` and a pinned `requirements.txt` (CPU PyTorch on Linux).

### Added
- `rlbench_data.py`, `train.py`, `manifest_candidate.yaml`, `manifest_candidate_no_camera.yaml`, `.dockerignore`, smoke tests (`make smoke`), CI (Python 3.12 and 3.13, the printed commands, Docker), a Makefile.

### Removed (with the author's approval)
- `README_GITHUB.md` and `README_OLD.md` (older copies of the README).
- `SYSTEM_TEST_RESULTS.md` (results that couldn't be reproduced).
- `setup_github.sh` (notes from the first upload).
