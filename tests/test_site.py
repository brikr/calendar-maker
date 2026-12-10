from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from calendar_maker.config import (
    CalendarFrame,
    Config,
    format_time,
    load_calendar,
    parse_time,
)
from calendar_maker.pipeline import filter, probe, sample, score, select
from calendar_maker.render import site
from calendar_maker.workdir import WorkDir
from conftest import SCENES


def test_time_formats() -> None:
    assert parse_time("1:26:48.5") == 5208.5
    assert parse_time("14:18") == 858.0
    assert parse_time("68.5") == 68.5
    assert parse_time(12) == 12.0
    with pytest.raises(ValueError):
        parse_time("1:2:3:4")
    with pytest.raises(ValueError):
        parse_time("soon")
    for t in (0.0, 68.5, 5208.5, 3600.25, 7.125):
        assert parse_time(format_time(t)) == t
    assert format_time(5208.5) == "1:26:48.5"
    assert format_time(59.9996) == "0:01:00"


def test_calendar_frame_forms() -> None:
    assert CalendarFrame.model_validate("0:01:08.5").t == 68.5
    assert CalendarFrame.model_validate(30).t == 30.0
    f = CalendarFrame.model_validate({"t": "1:00", "focus": [0.25, 0.5], "caption": "hi"})
    assert (f.t, f.focus, f.caption) == (60.0, (0.25, 0.5), "hi")
    with pytest.raises(ValueError):
        CalendarFrame.model_validate({"t": 1, "focus": [1.5, 0.5]})


def test_load_calendar_resolves_paths(tmp_path: Path) -> None:
    (tmp_path / "tpl").mkdir()
    (tmp_path / "cal.yaml").write_text(
        "title: Test\n"
        "template: tpl\n"
        "output: out/site\n"
        'sleep: ["23:00", "07:00"]\n'
        "sources:\n"
        "  - video: movies/a.mkv\n"
        "    frames:\n"
        '      - "0:00:01"\n'
        '      - {t: "0:00:02.5", caption: Hello}\n'
    )
    cal = load_calendar(tmp_path / "cal.yaml")
    assert cal.sources[0].video == tmp_path / "movies" / "a.mkv"
    assert cal.output == tmp_path / "out" / "site"
    assert cal.template == str(tmp_path / "tpl")
    frames = cal.sources[0].frames
    assert isinstance(frames, list) and [f.t for f in frames] == [1.0, 2.5]
    assert cal.sources[0].display_label == "a"


def test_load_calendar_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("sources: [\n")
    with pytest.raises(ValueError, match="bad.yaml"):
        load_calendar(bad)
    bad.write_text('sleep: ["25:00", "07:00"]\nsources: [{video: a.mkv}]\n')
    with pytest.raises(ValueError, match="HH:MM"):
        load_calendar(bad)
    bad.write_text("sources: []\n")
    with pytest.raises(ValueError):
        load_calendar(bad)


def test_display_label_strips_year() -> None:
    from calendar_maker.config import CalendarSource

    src = CalendarSource(video=Path("The Lord of the Rings (2001) Extended.mkv"))
    assert src.display_label == "The Lord of the Rings"
    assert CalendarSource(video=Path("x.mkv"), label="Custom").display_label == "Custom"


def _analysed(cfg: Config) -> WorkDir:
    cfg.select.count = 3
    wd = WorkDir(cfg.work_dir, SCENES)
    probe.run(SCENES, wd, cfg)
    sample.run(SCENES, wd, cfg)
    score.run(wd, cfg)
    filter.run(wd, cfg)
    select.run(wd, cfg)
    return wd


def _write_calendar(path: Path, body: str) -> Path:
    path.write_text(f"title: Test </script> calendar\nstart: 2027-01-01\noutput: site\n{body}")
    return path


def test_site_build(no_models: Config, tmp_path: Path) -> None:
    cfg = no_models
    wd = _analysed(cfg)
    picks = wd.load("select", select.SelectResult).picks  # type: ignore[union-attr]
    cal_file = _write_calendar(
        tmp_path / "cal.yaml",
        f"images: {{widths: [320, 1280]}}\n"
        f"sources:\n"
        f"  - video: {SCENES}\n"
        f"    frames: picks\n"
        f"  - video: {SCENES}\n"
        f"    label: Bars\n"
        f"    frames:\n"
        f'      - {{t: "0:00:06", focus: [0.25, 0.75], caption: "Colour bars"}}\n',
    )
    result = site.build(load_calendar(cal_file), cfg)
    out = tmp_path / "site"
    assert result.frames == len(picks) + 1
    assert result.images_written == len(picks) + 1

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["start"] == "2027-01-01"
    frames = manifest["frames"]
    assert len(frames) == len(picks) + 1
    bars = next(f for f in frames if f["source"] == "Bars")
    assert bars["caption"] == "Colour bars"
    assert bars["focus"] == "25% 75%"
    # 1280 is capped at the 640 px source width; images keep the uncropped picture.
    assert bars["srcset"].endswith(" 640w") and " 320w" in bars["srcset"]
    crop_h = wd.load("probe", probe.ProbeResult).crop.h  # type: ignore[union-attr]
    with Image.open(out / bars["src"]) as img:
        assert img.size == (640, crop_h)
    for f in frames:
        for entry in f["srcset"].split(", "):
            assert (out / entry.split(" ")[0]).is_file()

    for name in ("index.html", "calendar.js", "style.css", "robots.txt"):
        assert (out / name).is_file()
    page = (out / "index.html").read_text()
    assert 'id="calendar-data"' in page
    assert "<title>Test &lt;/script&gt; calendar</title>" in page
    # The inlined data can't close its own script tag.
    data_block = page.split('id="calendar-data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(data_block)["title"] == "Test </script> calendar"

    # Nothing changed: every image is reused.
    assert site.build(load_calendar(cal_file), cfg).images_written == 0

    # A shorter list removes the images it no longer uses.
    _write_calendar(cal_file, f"sources:\n  - video: {SCENES}\n    frames: [6]\n")
    again = site.build(load_calendar(cal_file), cfg)
    assert again.frames == 1 and again.images_written == 0
    # Default widths are capped at the source's 640, so only that size is left.
    assert [p.name for p in (out / "img").iterdir()] == [Path(bars["src"]).name]


def test_site_start_is_kept_across_builds(no_models: Config, tmp_path: Path) -> None:
    cfg = no_models
    _analysed(cfg)
    cal_file = tmp_path / "cal.yaml"
    cal_file.write_text(f"output: site\nsources: [{{video: {SCENES}, frames: [1]}}]\n")
    first = site.build(load_calendar(cal_file), cfg)
    manifest = tmp_path / "site" / "manifest.json"
    data = json.loads(manifest.read_text())
    data["start"] = "2020-02-02"
    manifest.write_text(json.dumps(data))
    assert site.build(load_calendar(cal_file), cfg).start.isoformat() == "2020-02-02"
    assert first.start.isoformat() != "2020-02-02"


def test_site_order(no_models: Config, tmp_path: Path) -> None:
    cfg = no_models
    _analysed(cfg)
    times = [0.5, 1, 2.5, 3, 5.5, 6, 6.5, 8.5, 9, 10]

    def order(extra: str) -> list[float]:
        cal_file = tmp_path / "cal.yaml"
        cal_file.write_text(
            f"output: site\n{extra}\nsources: [{{video: {SCENES}, frames: {times[::-1]}}}]\n"
        )
        site.build(load_calendar(cal_file), cfg)
        frames = json.loads((tmp_path / "site" / "manifest.json").read_text())["frames"]
        return [f["t"] for f in frames]

    assert order("order: movie") == times
    shuffled = order("seed: 1")
    assert shuffled == order("seed: 1") and sorted(shuffled) == times
    assert order("seed: 2") != shuffled


def test_site_templates(no_models: Config, tmp_path: Path) -> None:
    cfg = no_models
    _analysed(cfg)
    custom = tmp_path / "mine"
    (custom / "fonts").mkdir(parents=True)
    (custom / "index.html").write_text(
        "<html><body>{{ options.greeting }}<img data-cal='image'>{{ calendar }}</body></html>"
    )
    (custom / "fonts" / "a.woff2").write_bytes(b"font")
    cal_file = tmp_path / "cal.yaml"
    sources = f"sources: [{{video: {SCENES}, frames: [1]}}]\n"

    cal_file.write_text(f"output: site\ntemplate: overlay\n{sources}")
    site.build(load_calendar(cal_file), cfg)
    assert (tmp_path / "site" / "style.css").is_file()

    cal_file.write_text(f"output: site\ntemplate: mine\noptions: {{greeting: Hi}}\n{sources}")
    site.build(load_calendar(cal_file), cfg)
    out = tmp_path / "site"
    assert (out / "fonts" / "a.woff2").is_file()
    assert not (out / "style.css").exists()  # the previous template's asset is gone
    assert "<body>Hi<img" in (out / "index.html").read_text()

    cal_file.write_text(f"output: site\ntemplate: nope\n{sources}")
    with pytest.raises(ValueError, match="unknown template 'nope'"):
        site.build(load_calendar(cal_file), cfg)


def test_site_errors(no_models: Config, tmp_path: Path) -> None:
    cfg = no_models
    cal_file = tmp_path / "cal.yaml"

    cal_file.write_text(f"output: site\nsources: [{{video: {SCENES}}}]\n")
    with pytest.raises(ValueError, match="no selection yet"):
        site.build(load_calendar(cal_file), cfg)

    cal_file.write_text(f"output: site\nsources: [{{video: {SCENES}, frames: ['0:05:00']}}]\n")
    with pytest.raises(ValueError, match="outside the movie"):
        site.build(load_calendar(cal_file), cfg)

    cal_file.write_text("output: site\nsources: [{video: missing.mkv}]\n")
    with pytest.raises(ValueError, match="video not found"):
        site.build(load_calendar(cal_file), cfg)


def test_builtin_templates_are_complete() -> None:
    assert {"default", "overlay"} <= set(site.builtin_templates())
    for name in site.builtin_templates():
        page = (site.TEMPLATES_DIR / name / "index.html").read_text()
        assert "{{ calendar }}" in page and 'data-cal="image"' in page
