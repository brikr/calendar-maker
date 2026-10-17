# calendar-maker

calendar-maker generates a "page-a-day" style calendar from a movie. You give it
a video file, and it finds the frames worth keeping: sharp, well-composed, nicely
lit, and varied.

Everything runs locally. Frame scoring uses ML models (CLIP-based aesthetic scoring)
on your GPU.

> **Status:** early development. The CLI skeleton exists, but frame picking isn't
> implemented yet. See the [roadmap](#roadmap).

## Requirements

- [uv](https://docs.astral.sh/uv/)
- [ffmpeg](https://ffmpeg.org/) on your `PATH`
- An NVIDIA GPU with a recent driver is recommended. CPU works, but scoring is slow.

## Install

```bash
uv sync
uv run calendar-maker doctor
```

`doctor` checks that ffmpeg is installed and that torch can see your GPU.

## Usage (planned)

```bash
# Pick the best 365 frames
uv run calendar-maker run movie.mkv -n 365

# Keep every good, distinct frame. Longer movies yield more.
uv run calendar-maker run movie.mkv --all-good
```

To tune results, run the stages separately. Scores are cached, so re-selecting is
fast:

```bash
uv run calendar-maker analyze movie.mkv
uv run calendar-maker select movie.mkv
uv run calendar-maker export movie.mkv
```

## How it works

```
probe → sample → filter → score → select → export → (compose) → (pdf)
```

1. Split the movie into scenes and sample a few candidate frames from each.
2. Throw out the obvious junk: black frames, blur, credits.
3. Score what's left on the GPU with aesthetic and image-quality models.
4. Select frames that are good and also different from each other, either a fixed
   number or every frame above a quality bar.

See [docs/architecture.md](docs/architecture.md) for details.

## Roadmap

- [x] Project bootstrap
- [ ] Probe and sample (scene detection, candidate extraction)
- [ ] Filters and cheap scorers (blur, exposure, colorfulness, letterbox)
- [ ] CLIP aesthetic scorer
- [ ] Selection with diversity (count and all-good modes)
- [ ] Full-resolution export
- [ ] HTML debug report for tuning
- [ ] Composed calendar pages (date, weekday, caption)
- [ ] Printable PDF

## Development

```bash
uv run pytest
uv run ruff check --fix
uv run ruff format
```

Contributor and agent conventions are in [AGENTS.md](AGENTS.md).

## License

MIT. See [LICENSE](LICENSE).
