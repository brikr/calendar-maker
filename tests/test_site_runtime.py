"""Runs the site's calendar.js in Node against a stub DOM to check day rotation."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from calendar_maker.render.site import RUNTIME_FILE, TEMPLATES_DIR

NODE = shutil.which("node")

# Loads calendar.js with a minimal fake document and the calendar data from stdin,
# renders the day given by ?date=, and prints what it filled in.
_HARNESS = r"""
const fs = require("fs");
const [runtime, date] = process.argv.slice(1);
const dataJson = fs.readFileSync(0, "utf8");
const make = (cal) => ({ dataset: { cal }, textContent: "", hidden: false, style: {},
  classList: { add() {}, remove() {} }, attrs: {},
  getAttribute(k) { return this.attrs[k] ?? null; }, setAttribute(k, v) { this.attrs[k] = v; },
  set src(v) { this.attrs.src = v; }, get src() { return this.attrs.src; } });
const els = ["image", "day", "weekday", "month", "year", "caption", "source"].map(make);
const root = { dataset: {} };
globalThis.document = {
  documentElement: root,
  hidden: false,
  getElementById: () => ({ textContent: dataJson }),
  querySelectorAll: () => els,
  querySelector: () => els[0],
  addEventListener() {},
  dispatchEvent() {},
};
globalThis.location = { search: `?date=${date}`, protocol: "file:" };
globalThis.CustomEvent = class { constructor(type, init) { this.detail = init.detail; } };
globalThis.Image = class {};
globalThis.setInterval = () => 0;
eval(fs.readFileSync(runtime, "utf8"));
const out = Object.fromEntries(els.map((e) => [e.dataset.cal, e.dataset.cal === "image"
  ? e.attrs.src : (e.hidden ? null : e.textContent)]));
out.weekend = "weekend" in root.dataset;
console.log(JSON.stringify(out));
"""


def _render(date: str, frames: int = 3, start: str = "2027-01-01") -> dict[str, object]:
    data = {
        "title": "T",
        "start": start,
        "locale": "en-US",
        "sleep": None,
        "frames": [
            {
                "src": f"img/{i}.jpg",
                "srcset": f"img/{i}.jpg 100w",
                "width": 100,
                "height": 50,
                "focus": "50% 50%",
                "caption": "Cap" if i == 0 else None,
                "source": "Movie",
                "t": float(i),
            }
            for i in range(frames)
        ],
    }
    assert NODE is not None
    result = subprocess.run(
        [NODE, "-e", _HARNESS, "--", str(TEMPLATES_DIR / RUNTIME_FILE), date],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_runtime_rotates_one_frame_per_day() -> None:
    days = ["2027-01-01", "2027-01-02", "2027-01-03", "2027-01-04"]
    assert [_render(d)["image"] for d in days] == [
        "img/0.jpg",
        "img/1.jpg",
        "img/2.jpg",
        "img/0.jpg",  # every frame shown once, then the rotation repeats
    ]
    # Before the start date the rotation runs backwards rather than breaking.
    assert _render("2026-12-31")["image"] == "img/2.jpg"
    # Across a DST change (US: 2027-03-14) days still advance by exactly one.
    assert _render("2027-03-14", frames=1000)["image"] == "img/72.jpg"
    assert _render("2027-03-15", frames=1000)["image"] == "img/73.jpg"


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_runtime_fills_date_fields() -> None:
    sat = _render("2027-01-02")
    assert sat["day"] == "2" and sat["weekday"] == "Saturday" and sat["weekend"] is True
    assert sat["month"] == "January" and sat["year"] == "2027"
    assert sat["caption"] is None  # frame 1 has no caption, so it's hidden
    fri = _render("2027-01-01")
    assert fri["weekend"] is False and fri["caption"] == "Cap" and fri["source"] == "Movie"
