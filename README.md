# calendar-maker

calendar-maker generates a "page-a-day" style calendar from a movie. You give it
a video file, and it finds the frames worth keeping: sharp, well-composed, nicely
lit, and varied.

Everything runs locally. Frame scoring uses ML models (CLIP-based aesthetic scoring)
on your GPU.

> **Status:** early prototype. Frame picking works end to end and is ready for
> tuning. Calendars can be published as a static website; printable pages come
> next. See the [roadmap](#roadmap).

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

## Usage

```bash
# Pick the best 365 frames
uv run calendar-maker run movie.mkv -n 365

# Keep every good, distinct frame. Longer movies yield more.
uv run calendar-maker run movie.mkv --all-good
```

Frames are written to `output/<movie name>/`. The first run downloads the CLIP
ViT-L/14 weights (~900 MB) to the Hugging Face cache.

### Tuning

Decoding and scoring are cached in `.calmaker/`, so tuning selection is fast:

```bash
uv run calendar-maker analyze movie.mkv      # slow part, once per movie
uv run calendar-maker select movie.mkv -n 40 # seconds; writes the HTML report
uv run calendar-maker export movie.mkv       # full-resolution images of the picks
```

`select` prints the path of `report.html`, a contact sheet of every candidate with
its scores and why it was picked, rejected or skipped. Settings live in
`src/calendar_maker/config.py`. Override them in `./calmaker.toml` (or pass
`-c file.toml`):

```toml
[filter]
min_sharpness = 20

[select]
max_per_shot = 1
diversity = 0.4
weights = { aesthetic = 0.7, sharpness = 0.1, exposure = 0.1, colorfulness = 0.1 }
```

Each stage only re-runs when its own settings change. For example, editing
`[filter]` or `[select]` never re-decodes or re-scores.

To tune de-duplication, compare frames by the ids shown in the report:

```bash
uv run calendar-maker similarity movie.mkv 3231 3246   # every pair of these frames
uv run calendar-maker similarity movie.mkv 3298        # its most similar picks
```

This prints each pair's CLIP similarity, how far apart the frames are, and the
duplicate threshold at that distance under your current config. It also shows the
`nearby_similarity` value that would flip the verdict.

### Calendar website

A calendar can be built as a static website that shows one frame a day, for example
on a tablet in kiosk mode. It goes through every frame before repeating, so 100
frames last 100 days and 546 last 546 days.

1. In the report, select the frames you want with **☆ Select**, or click **Select
   picks**, then click **Copy YAML**. Do this for each movie.
2. Paste the entries under `sources:` in a calendar file. See
   [docs/calendar.example.yaml](docs/calendar.example.yaml) for every option,
   including the templates (`default` puts the date below the frame, `overlay` on
   top of it), rotation order, start date and overnight sleep.
3. Build it:

```bash
uv run calendar-maker site calendar.yaml
```

The output (by default `output/site/`) is plain files: open `index.html` directly,
or upload the folder to any static host, such as `vercel deploy output/site` or Netlify.
Add `?date=2027-03-14` to the URL to preview a day, or use the arrow keys (or swipe)
to step through days. Images aren't cropped; the template crops them with CSS to fit
the screen.

The site keeps search engines out, but anyone with the link can see it, so don't
share the URL if the frames come from movies you don't own the rights to.

## How it works

```
probe → sample → filter → score → select → export | site | (compose → pdf)
```

1. Split the movie into shots and sample a few candidate frames from each.
2. Throw out the obvious junk: black frames, blur, credits.
3. Score what's left on the GPU with aesthetic and image-quality models.
4. Select frames that are good and also different from each other, either a fixed
   number or every frame above a quality bar.

See [docs/architecture.md](docs/architecture.md) for details.

## Roadmap

- [x] Project bootstrap
- [x] Probe and sample (shot detection, candidate extraction, HDR tone mapping)
- [x] Filters and cheap scorers (blur, exposure, colorfulness, letterbox)
- [x] CLIP aesthetic scorer
- [x] Selection with diversity (count and all-good modes)
- [x] Full-resolution export
- [x] HTML debug report for tuning
- [ ] Tune heuristics on real movies
- [x] Static calendar website with templates, chosen in the report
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
