// In-page overlay: alert badge, per-second timeline, suspicious ranges, face outlines.
// Holds scores in memory only; cleared on close. "Export report" is opt-in and saves numbers only.
//
// Accessibility: the panel is a named region; alert changes are announced through live regions
// (assertive for "Likely fake"); every colour-coded view (badge, timeline, heatmap, face boxes)
// has a text equivalent; buttons are native, labelled and keyboard-operable (Esc closes).
(() => {
  if (window.__synthidOverlay) return;
  window.__synthidOverlay = true;

  const LABEL = { idle: "Not checked yet", green: "Likely real", amber: "Suspicious", red: "Likely fake" };
  const ICON = { idle: "…", green: "✓", amber: "!", red: "✕" }; // shape cue, not just colour
  const SHOW_SECONDS = 120;
  let timeline = [];
  let segments = [];
  let lastEvent = null;
  let lastLevel = null;

  const el = (tag, cls, text, attrs) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
    return n;
  };

  const fmt = (t) => {
    const s = Math.max(0, Math.floor(t));
    return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  };
  const spoken = (t) => {
    const s = Math.max(0, Math.floor(t));
    const m = Math.floor(s / 60);
    return m ? `${m} min ${s % 60} s` : `${s} s`;
  };
  const pct = (p) => (p == null ? "not available" : `${Math.round(p * 100)}%`);

  // --- panel -------------------------------------------------------------
  const panel = el("section", "sid-panel", null, {
    role: "region", "aria-label": "Synth-ID live deepfake check", lang: "en",
  });
  const head = el("div", "sid-head");
  const badge = el("div", "sid-badge sid-idle");
  const badgeIcon = el("span", "sid-badge-icon", ICON.idle, { "aria-hidden": "true" });
  const badgeText = el("span", null, "Starting…");
  badge.append(badgeIcon, badgeText);
  const close = el("button", "sid-close", "×", {
    type: "button", "aria-label": "Close the Synth-ID panel and clear its results", title: "Close and clear",
  });
  head.append(badge, close);

  // Live regions: polite for routine changes, assertive only for a "likely fake" alert.
  const politeLive = el("div", "sid-sr", "", { role: "status", "aria-live": "polite", "aria-atomic": "true" });
  const alertLive = el("div", "sid-sr", "", { role: "alert", "aria-live": "assertive", "aria-atomic": "true" });

  const scores = el("p", "sid-scores", "Voice: –   Face: –");
  const barsLabel = el("div", "sid-label", "Risk over the last 2 minutes", { id: "sid-bars-label" });
  const bars = el("canvas", "sid-bars", null, {
    role: "img", "aria-labelledby": "sid-bars-label sid-bars-desc",
  });
  bars.width = 240;
  bars.height = 36;
  const barsDesc = el("p", "sid-sr", "No data yet.", { id: "sid-bars-desc" });
  const segList = el("div", "sid-segs");
  const facesText = el("ul", "sid-faces-text", null, { "aria-label": "Faces in view" });
  const heat = el("div", "sid-heat");
  const foot = el("div", "sid-foot");
  const exportBtn = el("button", "sid-export", "Export report", {
    type: "button", "aria-label": "Export report: scores and times only, no audio or video",
  });
  const note = el("span", "sid-note", "Analysed locally · nothing recorded");
  foot.append(note, exportBtn);
  panel.append(head, politeLive, alertLive, scores, barsLabel, bars, barsDesc, segList, facesText, heat, foot);

  // Face outlines sit over the video: purely visual, the same facts are in the panel text.
  const faceLayer = el("div", "sid-faces", null, { "aria-hidden": "true" });
  document.documentElement.append(faceLayer, panel);

  function announce(text, urgent = false) {
    const region = urgent ? alertLive : politeLive;
    region.textContent = "";
    // a fresh text node after clearing makes screen readers re-announce repeated messages
    setTimeout(() => { region.textContent = text; }, 50);
  }

  function setBadge(level, text) {
    badge.className = `sid-badge sid-${level}`;
    badgeIcon.textContent = ICON[level] || ICON.idle;
    badgeText.textContent = text;
  }

  function drawBars() {
    const g = bars.getContext("2d");
    g.clearRect(0, 0, bars.width, bars.height);
    const pts = timeline.slice(-SHOW_SECONDS);
    const w = bars.width / SHOW_SECONDS;
    const color = { green: "#16a34a", amber: "#d97706", red: "#dc2626" };
    // dashed line at the "likely fake" threshold so height, not only colour, carries the meaning
    g.strokeStyle = "rgba(255,255,255,.35)";
    g.setLineDash([3, 3]);
    g.beginPath();
    g.moveTo(0, bars.height * 0.3);
    g.lineTo(bars.width, bars.height * 0.3);
    g.stroke();
    g.setLineDash([]);
    pts.forEach((p, i) => {
      const v = p.fused ?? 0;
      const h = Math.max(2, v * bars.height);
      g.fillStyle = color[p.level] || "#9ca3af";
      g.fillRect(i * w, bars.height - h, Math.max(1, w - 0.5), h);
    });
    const fake = pts.filter((p) => p.level === "red").length;
    const susp = pts.filter((p) => p.level === "amber").length;
    barsDesc.textContent = pts.length
      ? `${pts.length} seconds checked: ${fake} likely fake, ${susp} suspicious, ` +
        `${pts.length - fake - susp} likely real.`
      : "No data yet.";
  }

  function drawSegments() {
    segList.textContent = "";
    if (!segments.length) return;
    const title = el("div", "sid-label", "Suspicious moments", { id: "sid-segs-title" });
    const list = el("ul", "sid-seg-list", null, { "aria-labelledby": "sid-segs-title" });
    segments.slice(-4).forEach((s) => {
      const li = el("li", `sid-seg sid-${s.level}`);
      li.append(
        el("span", null, `${ICON[s.level]} `, { "aria-hidden": "true" }),
        el("span", null, `${LABEL[s.level]}: ${fmt(s.start)} to ${fmt(s.end)}`),
      );
      list.append(li);
    });
    segList.append(title, list);
  }

  const levelOf = (p) => (p >= 0.7 ? "red" : p >= 0.5 ? "amber" : "green");

  function region(heatGrid) {
    // name the strongest cells of the occlusion grid in words
    const n = heatGrid.length;
    const rows = n === 1 ? ["centre"] : ["upper", ...(n > 2 ? ["middle"] : []), "lower"];
    const cols = n === 1 ? ["centre"] : ["left", ...(n > 2 ? ["centre"] : []), "right"];
    const pick = (i, names) => names[Math.min(names.length - 1, Math.floor((i * names.length) / n))];
    const cells = [];
    heatGrid.forEach((row, i) => row.forEach((v, j) => cells.push({ v, i, j })));
    cells.sort((a, b) => b.v - a.v);
    const top = cells.filter((c) => c.v >= 0.5).slice(0, 2);
    const names = [...new Set(top.map((c) => {
      const r = pick(c.i, rows), cl = pick(c.j, cols);
      return r === "middle" && cl === "centre" ? "centre" : `${r} ${cl}`;
    }))];
    return names.length ? names.join(" and ") : "no single region stands out";
  }

  // Outlines are drawn just outside the analysed crop so they never feed back into the model.
  function drawFaces(faces) {
    faceLayer.textContent = "";
    heat.textContent = "";
    facesText.textContent = "";
    const W = window.innerWidth, H = window.innerHeight;
    (faces || []).forEach((f) => {
      const lvl = levelOf(f.p);
      const [x, y, w, h] = f.box;
      const box = el("div", `sid-face sid-${lvl}`);
      Object.assign(box.style, {
        left: `${x * W - 4}px`, top: `${y * H - 4}px`, width: `${w * W + 8}px`, height: `${h * H + 8}px`,
      });
      box.append(el("span", "sid-face-tag", `${ICON[lvl]} Face ${f.id}: ${LABEL[lvl]} (${pct(f.p)})`));
      faceLayer.append(box);

      const where = f.heat ? `; most suspicious area: ${region(f.heat)}` : "";
      facesText.append(el("li", null, `Face ${f.id}: ${LABEL[lvl]}, ${pct(f.p)} fake score${where}`));

      if (f.heat) {
        const wrap = el("div", "sid-heat-item");
        const label = `Face ${f.id} heatmap. Most suspicious area: ${region(f.heat)}.`;
        const grid = el("div", "sid-grid", null, { role: "img", "aria-label": label });
        grid.style.gridTemplateColumns = `repeat(${f.heat.length}, 1fr)`;
        f.heat.flat().forEach((v) => {
          const c = el("div", "sid-cell", null, { "aria-hidden": "true" });
          c.style.background = `rgba(220,38,38,${0.08 + 0.85 * v})`;
          grid.append(c);
        });
        wrap.append(el("div", "sid-label", `Face ${f.id}: where it looks altered`, { "aria-hidden": "true" }), grid);
        heat.append(wrap);
      }
    });
  }

  function onEvent(e) {
    lastEvent = e;
    timeline.push({ t: e.t, audio_p: e.audio_p, video_p: e.video_p, fused: e.fused, level: e.level });
    if (timeline.length > 7200) timeline.shift();
    segments = e.segments || [];
    setBadge(e.level, `${LABEL[e.level]}${e.fused != null ? ` · ${pct(e.fused)}` : ""}`);
    const missing = [];
    if (e.models && !e.models.audio) missing.push("voice model missing");
    if (e.models && !e.models.video) missing.push("face model missing");
    scores.textContent = `Voice: ${pct(e.audio_p)}   Face: ${pct(e.video_p)}   Time: ${fmt(e.t)}` +
      (missing.length ? `   (${missing.join(", ")})` : "");
    drawBars();
    drawSegments();
    drawFaces(e.faces);

    // Announce only when the verdict changes, so screen readers aren't flooded every second.
    if (e.level !== lastLevel) {
      const detail = `Voice ${pct(e.audio_p)}, face ${pct(e.video_p)}.`;
      if (e.level === "red") announce(`Warning: likely deepfake at ${spoken(e.t)}. ${detail}`, true);
      else if (e.level === "amber") announce(`Suspicious activity at ${spoken(e.t)}. ${detail}`);
      else if (lastLevel) announce("Back to likely real.");
      lastLevel = e.level;
    }
  }

  function onStatus(s) {
    if (s === "connected") {
      setBadge("idle", "Listening…");
      announce("Synth-ID is now checking this call.");
    } else if (s === "error") {
      setBadge("amber", "Detector not running");
      scores.textContent = "Start it with: python -m detect";
      announce("Synth-ID detector is not running. Start it with python -m detect.", true);
    } else if (s === "closed" || s === "stopped") {
      setBadge(lastEvent ? lastEvent.level : "idle",
        `Stopped${lastEvent ? ` · last result: ${LABEL[lastEvent.level]}` : ""}`);
      faceLayer.textContent = "";
      announce("Synth-ID check stopped.");
    }
  }

  function clearAll() {
    timeline = [];
    segments = [];
    lastEvent = null;
    faceLayer.remove();
    panel.remove();
    window.__synthidOverlay = false;
    chrome.runtime.onMessage.removeListener(listener);
  }

  exportBtn.onclick = () => {
    const report = {
      tool: "Synth-ID Live Shield",
      generated: new Date().toISOString(),
      page: location.hostname,
      note: "Scores only. No audio, video or images are included or were recorded.",
      segments,
      timeline,
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
    const a = el("a");
    a.href = url;
    a.download = `synthid-report-${Date.now()}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    announce("Report downloaded: scores and times only.");
  };
  close.onclick = clearAll;
  panel.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") clearAll();
  });

  const listener = (msg) => {
    if (msg.type === "synthid-event") onEvent(msg.data);
    else if (msg.type === "synthid-status") onStatus(msg.status);
    else if (msg.type === "synthid-stop") onStatus("stopped");
    else if (msg.type === "synthid-start") setBadge("idle", "Connecting…");
  };
  chrome.runtime.onMessage.addListener(listener);
})();
