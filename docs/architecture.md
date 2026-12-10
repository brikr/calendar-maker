# Architecture

calendar-maker is a staged pipeline. Each stage writes its results to a per-video
**work directory**. Re-running with different selection settings therefore doesn't
re-decode or re-score the movie, which is what makes tuning frame picking fast.

```
probe → sample ─┬─ filter ─┬─ select ─┬─ export
                └─ score ──┘          ├─ site      (a calendar file picks the frames)
                                      └─ (compose → pdf)
```

Filter and score both read the sampled candidates and don't depend on each other.
Every candidate is scored, filtered or not, so filter thresholds can be tuned
without touching the GPU, and the report can show scores for rejected frames.

| Stage | Module | What it does | Main libraries |
|---|---|---|---|
| probe | `pipeline/probe.py` | Reads duration, fps, resolution, SAR and colour tags (HDR flag). Detects letterbox/pillarbox bars from ~24 frames spread over the movie | ffprobe, ffmpeg |
| sample | `pipeline/sample.py` | Decodes the movie once at `sample.fps` (default 2), already cropped, scaled to ~512 px wide and tone-mapped to SDR. Every sampled frame becomes a candidate JPEG with cheap metrics (brightness, contrast, sharpness, colourfulness). A colour-histogram jump between consecutive samples starts a new shot | ffmpeg, OpenCV, Pillow |
| filter | `pipeline/filter.py` | Rejects black, blown-out, flat (fades), blurry and text-on-black (credits) frames by thresholding the stored metrics. Instant | numpy |
| score | `pipeline/score.py` | Computes CLIP ViT-L/14 embeddings in GPU batches, then runs the Scorers: LAION aesthetic MLP on the embeddings, and sharpness, exposure and colourfulness from the metrics | torch (CUDA), open_clip |
| select | `pipeline/select.py` | Combines scorer outputs with config weights and chooses the final frames (see below) | numpy |
| export | `pipeline/export.py` | Re-decodes the chosen timestamps at full resolution (cropped, tone-mapped) and writes image files to `output/<video name>/` | ffmpeg, Pillow |
| report | `report.py` | Writes the HTML contact sheet to the work dir after every selection. Also where you choose a calendar's frames | — |
| site | `render/site.py` | Builds a static website from a calendar file: one frame a day, cycling through every frame. Grabs the chosen frames at full resolution itself | ffmpeg, Pillow, Jinja2 |
| compose *(later)* | `render/` | Lays out each frame with a date, weekday and optional caption in a page template | Pillow |
| pdf *(later)* | `render/` | Bundles all pages into one printable PDF | Pillow / reportlab |

### Why ffmpeg subprocesses for decoding

A 50 GB 4K HEVC remux is the target, so decoding is the expensive part. One ffmpeg
filter graph (`fps → crop → scale → tone map → rgb24`) piped into Python handles
dropping frames, letterbox crop, anamorphic pixels and HDR in a single pass. That's
why shot cuts are detected on the 2 fps samples rather than with a separate
full-rate PySceneDetect pass. Cuts land to the nearest sample (±0.5 s), which is
enough to cap picks per shot.

Measured on a synthetic 4K 10-bit HDR HEVC clip (many-core CPU, RTX 3080):
sampling runs at ~15× realtime in software (about 12 minutes for a 3-hour film), and
CLIP scoring at ~290 frames/s. `-hwaccel cuda` was ~3× *slower* for sampling,
because every decoded 4K frame is copied back to system memory, so
`sample.hwaccel` is off by default.

### HDR

When the transfer is PQ or HLG, frames are tone-mapped to BT.709 with
`zscale` + `tonemap` (Hable by default) before anything sees them. The source
colour tags are passed to zscale explicitly, since it can't infer them after other
filters run. Without this, CLIP and every metric see a washed-out image. Dolby
Vision profile 5 (no HDR10 base layer) is flagged as a warning, because its colours
will be wrong.

## Selection

Combined score = weighted mean of scorer outputs (`select.weights`). Selection is
greedy **maximal marginal relevance**: each step picks the eligible candidate with
the highest `(1 - diversity) × score − diversity × (max CLIP similarity to frames
already picked)`. It then blocks candidates that the new pick makes ineligible:

- too similar: CLIP cosine similarity above a threshold that depends on time
  distance. It is `nearby_similarity` (0.72) right next to the pick and relaxes
  exponentially (time constant `nearby_seconds`, 120 s) towards `max_similarity`
  (0.92). One beat of a scene, such as a run of close-ups of the same character in a
  dialogue, then yields one frame, while that character can still be picked again
  later in the film. A single fixed threshold can't do both: in practice
  shot/reverse-shot close-ups sit around 0.8–0.9, and random frame pairs from the
  same film around 0.7
- closer in time than `min_spacing_seconds`
- in a shot that has reached `max_per_shot`. Shots are the cut detector's unit
  (median ~2 s); a scene usually spans many of them

The reason each candidate was blocked is stored and shown in the report.

The two modes:

- **Count mode** (`-n 365`) keeps the best N frames that satisfy the diversity rules. If
  the movie doesn't have N acceptable frames, it reports the shortfall instead of
  padding with weak ones.
- **Threshold mode** (`--all-good`, or `--min-score X`) keeps every frame above the
  quality threshold that also satisfies the diversity rules. The number of frames
  depends on the movie, so a long, visually rich film yields more.

Picks are stored and exported in movie order.

## Key design points

- **Work dir cache** (`.calmaker/<video-hash>/`): the video hash covers the size plus
  1 MiB from the start, middle and end, so 50 GB files aren't read in full. Each
  stage writes `<stage>.json` holding a cache key and its result. The key hashes the
  stage version, its config section and its upstream keys, so editing `[filter]`
  re-runs only filter and select. Candidate JPEGs are in `frames/` and CLIP
  embeddings in `embeddings.npy`. Each scorer has its own key, so changing one
  scorer's settings or adding a scorer re-runs only that scorer.
- **Stages only talk through the work dir**: each stage's `run()` loads its inputs
  with `WorkDir.require()`.
- **Pluggable scorers**: each scorer implements the `Scorer` protocol in
  `scorers/base.py` and is listed in `scorers.build_scorers()`. A scorer receives a
  `FrameBatch` with the pixels, the shared CLIP embeddings and the frame metrics.
  Selection combines scorer outputs with weights from config, so a new signal needs
  no pipeline changes.
- **Config**: `config.py` holds pydantic models with defaults, one section per stage.
  They are overridden by a TOML file (`-c`, or `./calmaker.toml`) and then by CLI
  flags.
- **Device handling**: `device.py` picks CUDA, then MPS, then CPU. Every model loads
  through it.
- **Debug report**: `<work dir>/report.html` shows every candidate with its
  per-scorer scores and why it was picked, rejected or blocked. It has tabs for
  picks, rejected and blocked frames, sorted by score or time. This is the main tool
  for tuning.

## Calendar files and the site

A **calendar file** (YAML, see [`calendar.example.yaml`](calendar.example.yaml)) describes
one finished calendar: its sources (movies, each with a list of frame times or
`picks` for the movie's last selection), the template and its options, the rotation
order and start date, and the output directory. It is loaded by
`config.load_calendar()` into `CalendarConfig`. Pipeline tuning stays in
`calmaker.toml`, because it applies per movie, while a calendar can combine
several movies.

Frames are referred to by **time** (`"1:26:48.5"`) rather than candidate id, so a
calendar file survives re-sampling with different settings. The report's selection
tools write these times.

### Choosing frames in the report

Each card in `report.html` has a Select toggle, and any candidate can be selected,
including rejected and blocked ones. The Selected tab lists the selection. Copy YAML
produces a `sources` entry for the calendar file, and Load YAML restores a selection
from one by matching times. The selection lives in the browser's localStorage, keyed
by video path.

### The site

`calendar-maker site CALENDAR.yaml` writes plain static files:

| File | Contents |
|---|---|
| `index.html` | The template page, rendered with Jinja2, with the calendar data inlined so it works from `file://` and offline |
| `calendar.js` | Shared runtime: picks today's frame and fills the template |
| `manifest.json` | The same data. The page re-fetches it each new day, so a redeploy shows up without a reload |
| `img/` | Each frame at every configured width (`srcset`), capped at the source width |
| `robots.txt` | Disallows crawlers. Templates also set `noindex` |

Images are **not cropped** beyond the letterbox: templates crop with CSS
(`object-fit`), and the optional per-frame `focus` sets `object-position`. That way one
set of images suits any screen shape. Images are reused between builds while their
settings (quality, decode filters) are unchanged, and ones no longer used are
deleted.

**Rotation:** `frames` in the manifest are in rotation order (shuffled with `seed`, or
in movie order). The frame for a day is `frames[(day - start) mod N]`, computed in the
browser from the device's local date, so every frame shows once before the cycle
repeats, over N days. Day arithmetic uses UTC midnights, so DST never skips or
repeats a frame. When `start` isn't set, the existing site's start is kept, so
rebuilding doesn't restart the rotation.

The runtime checks the date every 20 s and when the page becomes visible. On a new
day it fetches `manifest.json`, falling back to the data it has when offline, and
re-renders. It preloads tomorrow's image. Arrow keys and horizontal swipes browse
other days and return to today after a minute. `?date=YYYY-MM-DD` previews a day.
The optional `sleep` window sets `data-asleep` on `<html>`, which templates use to
blank the screen.

### Templates

A template is a directory with an `index.html` (a Jinja2 template) and any assets
(CSS, fonts, images), which are copied next to it. The page gets `title`, `lang`,
`options` (from the calendar file) and `calendar`, which must be output once near the
end of `<body>` (it inlines the data and loads `calendar.js`). The runtime fills
elements by attribute:

- `<img data-cal="image">`: the frame (`src`, `srcset`, `alt`, `object-position`)
- `data-cal="day|weekday|weekday-short|month|month-short|month-number|year|date|title|caption|source"`:
  text. Empty values get `hidden`

`<html>` gets `data-weekday` (0 is Sunday), `data-weekend`, `data-browsing` and
`data-asleep` for styling, and a `calendar:render` event fires after each render.
Built-ins are in `render/templates/` (`default`, `overlay`).

## CLI

| Command | Purpose |
|---|---|
| `calendar-maker run VIDEO [-n N \| --all-good \| --min-score X]` | Runs the full pipeline |
| `calendar-maker analyze VIDEO` | Runs probe, sample and score, and caches the results |
| `calendar-maker select VIDEO [-n N \| --all-good \| --min-score X]` | Filters and selects from the cached analysis, and writes the report. Re-runs analysis stages only if their settings changed |
| `calendar-maker export VIDEO` | Writes the last selection at full resolution |
| `calendar-maker site CALENDAR.yaml [-o DIR]` | Builds the static calendar website described by a calendar file |
| `calendar-maker similarity VIDEO ID [ID...]` | Compares frames (report ids) the way the duplicate rules do, under the current config. One id compares against its most similar picks |
| `calendar-maker doctor` | Checks ffmpeg (including HDR filters) and the GPU stack |

`analyze`, `run`, `export` and `site` take `--force` to ignore the cache. Every command except
`doctor` takes `-c/--config`.

`calmaker` is a short alias for `calendar-maker`.
