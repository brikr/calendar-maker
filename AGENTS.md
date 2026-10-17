# AGENTS.md

## Project

calendar-maker is a local CLI that takes a movie file and picks frames suitable for a
2000s-style page-a-day calendar. The hard part, and the part that will see the most
iteration, is **choosing good frames**. Scoring uses ML models (CLIP-based) on the
local GPU.

The pipeline is probe → sample → filter → score → select → export, followed later by
compose and pdf. Each stage caches its results in a per-video work dir
(`.calmaker/<video-hash>/`). See `docs/architecture.md`.

## Commands

```bash
uv sync                    # install deps (torch comes from the PyTorch CUDA 12.8 index)
uv run calendar-maker doctor
uv run pytest
uv run ruff check --fix
uv run ruff format
```

## Conventions

- Use the src layout (`src/calendar_maker/`) with type hints everywhere. Run ruff
  check and ruff format before handing work back.
- Each pipeline stage lives in `pipeline/<stage>.py`. Stages communicate only through
  the work dir, never through in-memory handoffs, so they can be re-run independently.
- Add a new quality signal as a `Scorer` (`scorers/base.py`). Don't hard-code it into
  the pipeline.
- Load all torch models through `device.get_device()`.
- Import heavy modules (torch, open_clip, cv2) lazily inside functions so CLI startup
  and `--help` stay fast.
- Tunable numbers belong in `config.py`, not as magic constants inside stages.
- Never commit real movies, extracted frames, outputs or model weights. Small
  synthetic test videos in `tests/fixtures/` are the one exception (see Testing).

## Testing

- Test videos are tiny synthetic clips committed in `tests/fixtures/`, so tests don't
  have to regenerate them on every run. Make them with ffmpeg `lavfi` sources, for
  example `ffmpeg -f lavfi -i testsrc=duration=3:size=320x240:rate=24 out.mp4`, and
  concatenate different sources to fake scene cuts. Keep each file to a few hundred KB.
  Commit the script that generates them next to the fixtures so they can be rebuilt.
- Put real movies for manual testing in `samples/` (gitignored).
- Tests that need a GPU or downloaded model weights must skip cleanly when those are
  unavailable.

## Environment notes

- Python is pinned to 3.14 in `.python-version`. 3.15 is released, but as of
  2026-10 torch (2.11) publishes no cp315 wheels. Bump the pin once it does.
- Target consumer GPUs (around 8–12 GB of VRAM). Make GPU batch sizes configurable
  rather than hard-coding them.
