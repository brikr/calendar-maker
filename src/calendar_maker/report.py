"""HTML contact sheet for tuning: every candidate with its scores and fate.

Written to `<work dir>/report.html` next to the candidate JPEGs it references, so it
opens straight from disk with no server.

It doubles as the place to choose a calendar's frames: star candidates (any of them,
not only picks) and copy the selection as a YAML `sources` entry for a calendar file.
The selection is kept in the browser's localStorage, per video.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from calendar_maker.config import Config
from calendar_maker.pipeline import filter as filter_stage
from calendar_maker.pipeline import probe as probe_stage
from calendar_maker.pipeline import sample as sample_stage
from calendar_maker.pipeline import score as score_stage
from calendar_maker.pipeline import select as select_stage
from calendar_maker.pipeline.filter import FilterResult
from calendar_maker.pipeline.probe import ProbeResult
from calendar_maker.pipeline.sample import SampleResult
from calendar_maker.pipeline.score import ScoreResult
from calendar_maker.pipeline.select import SelectResult
from calendar_maker.workdir import WorkDir

REPORT_FILE = "report.html"


def write_report(wd: WorkDir, cfg: Config) -> Path:
    probe, _ = wd.require(probe_stage.STAGE, ProbeResult)
    sample, _ = wd.require(sample_stage.STAGE, SampleResult)
    filt, _ = wd.require(filter_stage.STAGE, FilterResult)
    scores, _ = wd.require(score_stage.STAGE, ScoreResult)
    selection, _ = wd.require(select_stage.STAGE, SelectResult)
    scorer_names = list(scores.scorers)
    rows = []
    for c in sample.candidates:
        status, reason = selection.status(c.id, filt)
        rows.append(
            {
                "id": c.id,
                "t": c.t,
                "shot": c.shot,
                "file": c.file,
                "score": selection.combined[c.id],
                "scores": [round(scores.scorers[n].values[c.id], 3) for n in scorer_names],
                "metrics": c.metrics.model_dump(),
                "status": status,
                "reason": reason,
            }
        )

    reject_counts = Counter(filt.rejected.values())
    summary = {
        "video": wd.video.name,
        "video_path": str(wd.video),
        "duration": probe.duration,
        "source": f"{probe.width}x{probe.height} {probe.codec} {probe.pix_fmt}"
        + (" HDR" if probe.hdr else ""),
        "crop": probe.crop.model_dump(),
        "candidates": len(sample.candidates),
        "shots": sample.shots,
        "rejected": dict(reject_counts.most_common()),
        "picks": len(selection.picks),
        "mode": selection.mode,
        "requested": selection.requested,
        "shortfall": selection.shortfall,
        "select": cfg.select.model_dump(),
        "warnings": probe.warnings,
    }
    data = {"summary": summary, "scorers": scorer_names, "rows": rows}
    # Keep `</script>` inside strings from closing the data block.
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    target = wd.path(REPORT_FILE)
    target.write_text(_TEMPLATE.replace("/*DATA*/null", blob))
    return target


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Frame Picks</title>
<style>
:root {
  --bg: #f4f4f2; --panel: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #deded9;
  --pick: #1f8a4c; --rejected: #b5402f; --blocked: #a86b00; --unused: #8a8a84;
  --bar: #3d6fb6; --bar-bg: #e6e9ef; --chosen: #e8b500;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #121212; --panel: #1c1c1c; --text: #e8e8e4; --muted: #9a9a94; --line: #2e2e2c;
    --pick: #4cc27e; --rejected: #e0705e; --blocked: #e0a63c; --unused: #7a7a74;
    --bar: #6f9be0; --bar-bg: #2a2d33; --chosen: #f2c230;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { padding: 20px 16px 8px; max-width: 1600px; margin: 0 auto; }
h1 { font-size: 20px; margin: 0 0 4px; }
.meta { color: var(--muted); }
.stats { display: flex; flex-wrap: wrap; gap: 8px 20px; margin: 12px 0; }
.stats b { font-variant-numeric: tabular-nums; }
.warn { color: var(--rejected); }
.controls { position: sticky; top: 0; z-index: 2; background: var(--bg);
  border-bottom: 1px solid var(--line); }
.controls-inner { max-width: 1600px; margin: 0 auto; padding: 8px 16px;
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
button, select { font: inherit; color: var(--text); background: var(--panel);
  border: 1px solid var(--line); border-radius: 6px; padding: 4px 10px; cursor: pointer; }
button[aria-pressed="true"] { border-color: var(--text); font-weight: 600; }
.count { color: var(--muted); margin-left: auto; }
main { max-width: 1600px; margin: 0 auto; padding: 12px 16px 40px; }
.grid { display: grid; gap: 12px; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px;
  overflow: hidden; border-top: 3px solid var(--unused); }
.card.pick { border-top-color: var(--pick); }
.card.rejected { border-top-color: var(--rejected); }
.card.blocked { border-top-color: var(--blocked); }
.card { position: relative; }
.card img { display: block; width: 100%; height: auto; background: #000; }
.card.chosen { outline: 3px solid var(--chosen); outline-offset: -1px; }
.use { position: absolute; top: 8px; right: 8px; padding: 2px 8px; font-size: 13px;
  background: rgb(0 0 0 / 0.55); color: #fff; border-color: transparent; }
.use:hover { background: rgb(0 0 0 / 0.75); }
.chosen .use { background: var(--chosen); color: #1d1d1b; font-weight: 600; }
.sel { display: flex; gap: 6px; align-items: center; padding-left: 8px;
  border-left: 1px solid var(--line); }
dialog { max-width: min(760px, calc(100vw - 32px)); width: 100%; background: var(--panel);
  color: var(--text); border: 1px solid var(--line); border-radius: 8px; }
dialog::backdrop { background: rgb(0 0 0 / 0.4); }
dialog p { margin: 0 0 8px; color: var(--muted); }
dialog textarea { width: 100%; height: 50vh;
  font: 12px/1.4 ui-monospace, Menlo, Consolas, monospace; background: var(--bg);
  color: var(--text); border: 1px solid var(--line); border-radius: 6px; }
.dialog-buttons { display: flex; gap: 8px; justify-content: flex-end; margin-top: 8px; }
.card .body { padding: 8px 10px 10px; }
.row { display: flex; justify-content: space-between; gap: 8px; }
.score { font-weight: 600; font-variant-numeric: tabular-nums; }
.reason { font-size: 12px; margin: 2px 0 6px; }
.pick .reason { color: var(--pick); } .rejected .reason { color: var(--rejected); }
.blocked .reason { color: var(--blocked); } .unused .reason { color: var(--unused); }
.bars { display: grid; grid-template-columns: auto 1fr 3em; gap: 2px 6px;
  font-size: 11px; color: var(--muted); align-items: center; }
.bar { height: 6px; background: var(--bar-bg); border-radius: 3px; overflow: hidden; }
.bar span { display: block; height: 100%; background: var(--bar); }
.num { text-align: right; font-variant-numeric: tabular-nums; }
details { font-size: 11px; color: var(--muted); margin-top: 6px; }
.more { display: block; margin: 20px auto 0; }
@media (max-width: 600px) {
  .grid { grid-template-columns: 1fr 1fr; }
  .bars, details { display: none; }
}
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <div class="meta" id="meta"></div>
  <div class="stats" id="stats"></div>
</header>
<div class="controls"><div class="controls-inner">
  <span id="tabs"></span>
  <label>Sort <select id="sort">
    <option value="score">score</option>
    <option value="t">time</option>
  </select></label>
  <span class="sel">
    <button id="sel-picks" title="Add every pick to the selection">Select picks</button>
    <button id="sel-clear">Clear</button>
    <button id="sel-copy" title="Copy the selection for a calendar file">Copy YAML</button>
    <button id="sel-load" title="Restore a selection from calendar YAML">Load YAML</button>
  </span>
  <span class="count" id="count"></span>
</div></div>
<dialog id="yaml-dialog">
  <p id="yaml-help"></p>
  <textarea id="yaml-text" spellcheck="false"></textarea>
  <div class="dialog-buttons">
    <button id="yaml-action"></button>
    <button id="yaml-close">Close</button>
  </div>
</dialog>
<main>
  <div class="grid" id="grid"></div>
  <button class="more" id="more">Show more</button>
</main>
<script>
const DATA = /*DATA*/null;
const PAGE = 200;
const S = DATA.summary;
const fmtT = (t) => {
  const s = Math.floor(t), h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60;
  return `${h}:${String(m).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
};
const el = (tag, attrs = {}, text) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

document.getElementById("title").textContent = S.video;
document.getElementById("meta").textContent =
  `${S.source} · ${fmtT(S.duration)} · crop ${S.crop.w}x${S.crop.h}+${S.crop.x}+${S.crop.y} · ` +
  `${S.mode === "count" ? `best ${S.requested}` : `all above ${S.select.min_score}`}`;
const stats = document.getElementById("stats");
const stat = (label, value, cls) => {
  const d = el("span", cls ? { class: cls } : {});
  d.append(el("b", {}, String(value)), ` ${label}`);
  stats.append(d);
};
stat("candidates", S.candidates);
stat("shots", S.shots);
stat("picked", S.picks);
if (S.shortfall) stat("short of the requested count", S.shortfall, "warn");
for (const [reason, n] of Object.entries(S.rejected)) stat(`rejected: ${reason}`, n);
for (const w of S.warnings) stat("", w, "warn");

// --- Selection: the frames chosen for a calendar, kept per video in localStorage.
const STORE_KEY = `calmaker-selection:${S.video_path}`;
const chosen = new Set((() => {
  try { return JSON.parse(localStorage.getItem(STORE_KEY)) || []; } catch { return []; }
})());
const saveChosen = () => {
  try { localStorage.setItem(STORE_KEY, JSON.stringify([...chosen])); } catch {}
  updateTabCounts();
};
// Same format as calendar_maker.config.format_time, e.g. 5208.5 -> "1:26:48.5".
const yamlTime = (t) => {
  t = Math.round(t * 1000) / 1000;
  const whole = Math.floor(t);
  const frac = (t - whole).toFixed(3).replace(/0+$/, "").replace(/\.$/, "").replace(/^0/, "");
  return fmtT(whole) + frac;
};

const TABS = [
  ["pick", "Picks"], ["chosen", "Selected"], ["all", "All"], ["rejected", "Rejected"],
  ["blocked", "Blocked"],
];
const inTab = (r, key) =>
  key === "all" || (key === "chosen" ? chosen.has(r.id) : r.status === key);
let tab = "pick", shown = PAGE, list = [];
const tabsEl = document.getElementById("tabs");
const tabButtons = {};
function updateTabCounts() {
  for (const [key, label] of TABS) {
    tabButtons[key].textContent = `${label} (${DATA.rows.filter((r) => inTab(r, key)).length})`;
  }
}
for (const [key] of TABS) {
  const b = el("button", { "aria-pressed": String(key === tab) });
  tabButtons[key] = b;
  b.onclick = () => {
    tab = key;
    for (const x of tabsEl.children) x.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-pressed", "true");
    render(true);
  };
  tabsEl.append(b);
}
updateTabCounts();
document.getElementById("sort").onchange = () => render(true);
document.getElementById("more").onclick = () => { shown += PAGE; render(false); };

function card(r) {
  const c = el("div", { class: `card ${r.status}` });
  const use = el("button", { class: "use" });
  const showChosen = () => {
    const on = chosen.has(r.id);
    c.classList.toggle("chosen", on);
    use.textContent = on ? "★ Selected" : "☆ Select";
    use.setAttribute("aria-pressed", String(on));
  };
  use.onclick = () => {
    if (chosen.has(r.id)) chosen.delete(r.id); else chosen.add(r.id);
    showChosen();
    saveChosen();
  };
  showChosen();
  const a = el("a", { href: r.file, target: "_blank" });
  a.append(el("img", { src: r.file, loading: "lazy", alt: `frame at ${fmtT(r.t)}` }));
  const body = el("div", { class: "body" });
  const head = el("div", { class: "row" });
  head.append(el("span", {}, `${fmtT(r.t)} · shot ${r.shot} · #${r.id}`),
              el("span", { class: "score" }, r.score.toFixed(3)));
  body.append(head, el("div", { class: "reason" }, r.reason));
  const bars = el("div", { class: "bars" });
  DATA.scorers.forEach((name, i) => {
    const v = r.scores[i];
    const bar = el("div", { class: "bar" });
    const fill = el("span");
    fill.style.width = `${Math.max(0, Math.min(1, v)) * 100}%`;
    bar.append(fill);
    bars.append(el("span", {}, name), bar, el("span", { class: "num" }, v.toFixed(2)));
  });
  body.append(bars);
  const det = el("details");
  det.append(el("summary", {}, "metrics"));
  det.append(el("div", {}, Object.entries(r.metrics)
    .map(([k, v]) => `${k} ${Number(v).toFixed(k.endsWith("fraction") ? 3 : 1)}`).join(" · ")));
  body.append(det);
  c.append(a, use, body);
  return c;
}

function render(reset) {
  if (reset) {
    shown = PAGE;
    const sort = document.getElementById("sort").value;
    list = DATA.rows.filter((r) => inTab(r, tab));
    list.sort(sort === "t" ? (a, b) => a.t - b.t : (a, b) => b.score - a.score);
  }
  const grid = document.getElementById("grid");
  if (reset) grid.replaceChildren();
  for (const r of list.slice(grid.children.length, shown)) grid.append(card(r));
  document.getElementById("count").textContent =
    `showing ${Math.min(shown, list.length)} of ${list.length}`;
  document.getElementById("more").hidden = shown >= list.length;
}
document.getElementById("sel-picks").onclick = () => {
  for (const r of DATA.rows) if (r.status === "pick") chosen.add(r.id);
  saveChosen();
  render(true);
};
document.getElementById("sel-clear").onclick = () => {
  if (chosen.size && !confirm(`Clear all ${chosen.size} selected frames?`)) return;
  chosen.clear();
  saveChosen();
  render(true);
};

const dialog = document.getElementById("yaml-dialog");
const yamlText = document.getElementById("yaml-text");
const yamlAction = document.getElementById("yaml-action");
document.getElementById("yaml-close").onclick = () => dialog.close();

function selectionYaml() {
  const rows = DATA.rows.filter((r) => chosen.has(r.id)).sort((a, b) => a.t - b.t);
  const lines = [
    `  # ${rows.length} frames from ${S.video}`,
    `  - video: ${JSON.stringify(S.video_path)}`,
    rows.length ? "    frames:" : "    frames: []",
  ];
  for (const r of rows) {
    lines.push(`      - "${yamlTime(r.t)}"  # #${r.id}, score ${r.score.toFixed(3)}`);
  }
  return lines.join("\n") + "\n";
}

document.getElementById("sel-copy").onclick = () => {
  document.getElementById("yaml-help").textContent =
    "Paste this under `sources:` in your calendar file. To set a focus point or caption, " +
    'use the long form for that frame: - {t: "1:26:48.5", focus: [0.3, 0.5], caption: "..."}';
  yamlText.readOnly = true;
  yamlText.value = selectionYaml();
  yamlAction.textContent = "Copy";
  yamlAction.onclick = async () => {
    try {
      await navigator.clipboard.writeText(yamlText.value);
    } catch {
      yamlText.select();
      document.execCommand("copy");
    }
    yamlAction.textContent = "Copied";
  };
  dialog.showModal();
  yamlText.select();
};

document.getElementById("sel-load").onclick = () => {
  document.getElementById("yaml-help").textContent =
    "Paste a calendar file or a frames list. Every h:mm:ss time in it that matches a " +
    "frame of this video is added to the selection.";
  yamlText.readOnly = false;
  yamlText.value = "";
  yamlAction.textContent = "Add to selection";
  yamlAction.onclick = () => {
    const byTime = new Map(DATA.rows.map((r) => [Math.round(r.t * 1000), r.id]));
    let found = 0;
    for (const m of yamlText.value.matchAll(/(\d+):(\d{1,2}):(\d{1,2}(?:\.\d+)?)/g)) {
      const t = (+m[1]) * 3600 + (+m[2]) * 60 + parseFloat(m[3]);
      const id = byTime.get(Math.round(t * 1000));
      if (id !== undefined) { chosen.add(id); found++; }
    }
    saveChosen();
    render(true);
    yamlAction.textContent = `Added ${found}`;
  };
  dialog.showModal();
  yamlText.focus();
};

render(true);
</script>
</body>
</html>
"""
