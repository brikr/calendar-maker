# Architecture

calendar-maker is a staged pipeline. Each stage writes its results to a per-video
**work directory**. Re-running with different selection settings therefore doesn't
re-decode or re-score the movie, which is what makes tuning frame picking fast.

```
probe → sample → filter → score → select → export → (compose) → (pdf)
```

| Stage | Module | What it does | Main libraries |
|---|---|---|---|
| probe | `pipeline/probe.py` | Reads duration, fps, resolution and the HDR flag, and detects letterbox bars | ffprobe / PyAV |
| sample | `pipeline/sample.py` | Detects scene cuts and picks a few candidate timestamps per shot. Decodes them at reduced resolution | PySceneDetect, PyAV |
| filter | `pipeline/filter.py` | Cheaply rejects black, faded, blurry, credit and text-heavy frames, and crops letterbox bars | OpenCV, numpy |
| score | `pipeline/score.py` | Runs Scorers in GPU batches: CLIP embeddings, an aesthetic score (LAION aesthetic MLP on CLIP ViT-L/14), and cheap CV signals (sharpness, colorfulness, exposure). Faces and composition come later | torch (CUDA), open_clip |
| select | `pipeline/select.py` | Chooses the final frames (see below) | numpy |
| export | `pipeline/export.py` | Re-decodes the chosen timestamps at full resolution and writes image files | PyAV, Pillow |
| compose *(later)* | `render/` | Lays out each frame with a date, weekday and optional caption in a page template | Pillow |
| pdf *(later)* | `render/` | Bundles all pages into one printable PDF | Pillow / reportlab |

## Selection modes

Both modes share the same **diversity rules**:

- a cap on frames per scene
- a minimum time between picks
- de-duplication by CLIP embedding similarity (maximal marginal relevance)

The two modes:

- **Count mode** (`-n 365`) keeps the best N frames that satisfy the diversity rules. If
  the movie doesn't have N acceptable frames, it reports the shortfall instead of
  padding with weak ones.
- **Threshold mode** (`--all-good`, or `--min-score X`) keeps every frame above the
  quality threshold that also satisfies the diversity rules. The number of frames
  depends on the movie, so a long, visually rich film yields more.

## Key design points

- **Work dir cache** (`.calmaker/<video-hash>/`): candidates and scores live in a
  table, and CLIP embeddings in a `.npy` file. Each stage skips work whose inputs
  haven't changed.
- **Pluggable scorers**: each scorer implements the `Scorer` protocol in
  `scorers/base.py`. Selection combines scorer outputs with weights from config, so a
  new signal needs no pipeline changes.
- **Config**: `config.py` holds pydantic models with defaults. They are overridden
  by a TOML file and then by CLI flags.
- **Device handling**: `device.py` picks CUDA, then MPS, then CPU. Every model loads
  through it.
- **Debug report** (planned): an HTML contact sheet showing candidates with their
  per-scorer scores and why each was kept or rejected. This is the main tool for
  tuning.

## CLI

| Command | Purpose |
|---|---|
| `calendar-maker run VIDEO [-n N \| --all-good]` | Runs the full pipeline |
| `calendar-maker analyze VIDEO` | Runs probe, sample, filter and score, and caches the results |
| `calendar-maker select VIDEO` | Re-runs selection from the cached scores |
| `calendar-maker export VIDEO` | Writes the selected frames at full resolution |
| `calendar-maker doctor` | Checks ffmpeg and the GPU stack |

`calmaker` is a short alias for `calendar-maker`.
