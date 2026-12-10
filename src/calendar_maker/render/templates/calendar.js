// calendar-maker site runtime. Shared by every template; written as calendar.js.
//
// Picks today's frame from the calendar data and fills the template:
//
//   <img data-cal="image">           the frame (src, srcset, alt, object-position)
//   <span data-cal="FIELD"></span>   text: day, weekday, weekday-short, month,
//                                    month-short, month-number, year, date, title,
//                                    caption, source
//
// Text elements whose value is empty (e.g. no caption) get the `hidden` attribute.
// <html> gets data-weekday (0 = Sunday ... 6), data-weekend, data-asleep, and
// data-browsing while someone is looking at another day. After each render it
// fires a "calendar:render" event with { date, frame, index } in event.detail.
//
// Frame for a day = frames[(days since start) mod frames.length], so every frame
// shows once before the rotation repeats. The day comes from the device's clock.
//
// Preview helpers: ?date=2027-03-14 shows that day. Arrow keys or a horizontal swipe
// step through days; the page returns to today after a minute without input.
(() => {
  "use strict";
  const DAY_MS = 86400000;
  const BROWSE_TIMEOUT_MS = 60000;
  const TICK_MS = 20000;

  let data = JSON.parse(document.getElementById("calendar-data").textContent);
  const params = new URLSearchParams(location.search);
  const root = document.documentElement;
  let offset = 0;
  let browseTimer = null;
  let shownKey = null;

  // Dates are handled as UTC midnights so day arithmetic ignores DST and time zones.
  const parseDay = (s) => {
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s || "");
    return m ? Date.UTC(+m[1], +m[2] - 1, +m[3]) : null;
  };
  const today = () => {
    const fixed = parseDay(params.get("date"));
    if (fixed !== null) return fixed;
    const now = new Date();
    return Date.UTC(now.getFullYear(), now.getMonth(), now.getDate());
  };
  const shownDay = () => today() + offset * DAY_MS;

  const frameIndex = (day) => {
    const n = data.frames.length;
    const i = Math.round((day - parseDay(data.start)) / DAY_MS);
    return ((i % n) + n) % n;
  };

  const fmt = (options) =>
    new Intl.DateTimeFormat(data.locale || undefined, { timeZone: "UTC", ...options });

  function fields(day, frame) {
    const d = new Date(day);
    return {
      day: String(d.getUTCDate()),
      weekday: fmt({ weekday: "long" }).format(d),
      "weekday-short": fmt({ weekday: "short" }).format(d),
      month: fmt({ month: "long" }).format(d),
      "month-short": fmt({ month: "short" }).format(d),
      "month-number": String(d.getUTCMonth() + 1),
      year: String(d.getUTCFullYear()),
      date: fmt({ dateStyle: "full" }).format(d),
      title: data.title || "",
      caption: frame.caption || "",
      source: frame.source || "",
    };
  }

  function setImage(img, frame, values) {
    if (img.getAttribute("src") === frame.src) return;
    img.classList.add("cal-loading");
    img.onload = () => {
      img.classList.remove("cal-loading");
      preloadNext();
    };
    if (!img.getAttribute("sizes")) img.setAttribute("sizes", "100vw");
    img.srcset = frame.srcset;
    img.src = frame.src;
    img.width = frame.width;
    img.height = frame.height;
    img.alt = [frame.caption, `${frame.source}, ${values.date}`].filter(Boolean).join(". ");
    img.style.objectPosition = frame.focus;
  }

  // Warm the cache with tomorrow's image so the change at midnight works offline.
  function preloadNext() {
    if (offset !== 0 || !data.frames.length) return;
    const next = data.frames[frameIndex(today() + DAY_MS)];
    const img = document.querySelector('img[data-cal="image"]');
    const p = new Image();
    p.sizes = img ? img.sizes : "100vw";
    p.srcset = next.srcset;
    p.src = next.src;
  }

  function render() {
    if (!data.frames.length) return;
    const day = shownDay();
    const index = frameIndex(day);
    const frame = data.frames[index];
    const values = fields(day, frame);
    for (const el of document.querySelectorAll("[data-cal]")) {
      const name = el.dataset.cal;
      if (name === "image") {
        setImage(el, frame, values);
      } else if (name in values) {
        el.textContent = values[name];
        el.hidden = values[name] === "";
      }
    }
    const weekday = new Date(day).getUTCDay();
    root.dataset.weekday = String(weekday);
    toggleData("weekend", weekday === 0 || weekday === 6);
    toggleData("browsing", offset !== 0);
    shownKey = day;
    document.dispatchEvent(
      new CustomEvent("calendar:render", { detail: { date: new Date(day), frame, index } }),
    );
  }

  function toggleData(name, on) {
    if (on) root.dataset[name] = "";
    else delete root.dataset[name];
  }

  const minutes = (hhmm) => {
    const [h, m] = hhmm.split(":").map(Number);
    return h * 60 + m;
  };
  function updateSleep() {
    if (!data.sleep || params.has("date")) return toggleData("asleep", false);
    const now = new Date();
    const t = now.getHours() * 60 + now.getMinutes();
    const [from, to] = data.sleep.map(minutes);
    // The window may wrap past midnight, e.g. 23:00-07:00.
    const asleep = from <= to ? t >= from && t < to : t >= from || t < to;
    toggleData("asleep", asleep && offset === 0);
  }

  // A new day: pick up a redeployed site if the network allows, then re-render.
  async function refresh() {
    if (location.protocol !== "file:") {
      try {
        const res = await fetch("manifest.json", { cache: "no-store" });
        if (res.ok) {
          const fresh = await res.json();
          if (Array.isArray(fresh.frames) && fresh.frames.length) data = fresh;
        }
      } catch {
        // Offline: keep showing frames from the data we already have.
      }
    }
    render();
  }

  function browse(step) {
    offset += step;
    clearTimeout(browseTimer);
    if (offset !== 0) {
      browseTimer = setTimeout(() => {
        offset = 0;
        render();
        updateSleep();
      }, BROWSE_TIMEOUT_MS);
    }
    render();
    updateSleep();
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") browse(1);
    else if (e.key === "ArrowLeft") browse(-1);
    else if (e.key === "Escape" || e.key === "Home") browse(-offset);
  });
  let touchX = null;
  document.addEventListener("touchstart", (e) => (touchX = e.touches[0].clientX), {
    passive: true,
  });
  document.addEventListener("touchend", (e) => {
    if (touchX === null) return;
    const dx = e.changedTouches[0].clientX - touchX;
    touchX = null;
    if (Math.abs(dx) > 60) browse(dx < 0 ? 1 : -1);
  });

  setInterval(() => {
    updateSleep();
    if (shownDay() !== shownKey) refresh();
  }, TICK_MS);
  // Timers are throttled while hidden; check as soon as the page is visible again.
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && shownDay() !== shownKey) refresh();
  });

  render();
  updateSleep();
})();
