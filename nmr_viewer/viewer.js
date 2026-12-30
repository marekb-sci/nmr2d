"use strict";
const runs = JSON.parse(document.getElementById("data").textContent);
const el = (id) => document.getElementById(id);
const put = (id, t) => {
  el(id).textContent = t;
};
const fmt = (x, n = 3) => (x == null ? "—" : x.toFixed(n));
const pct = (x) => (x == null ? "—" : fmt(100 * x, 1) + "%");
const clamp = (v, a, b) => Math.max(a, Math.min(v, b));
const cold = "#007873",
  hot = "#c65427",
  ink = "#142f40",
  gold = "#d39712",
  grey = "#506979";
let run,
  meta,
  pixels,
  tracks,
  selected,
  frame = 0,
  clicks = [],
  last = 0;
function title(r) {
  const m = r.meta;
  const profile = m.control ? "stable control" : m.profile;
  return [m.experiment, m.mode, profile, m.pairs + " pairs"].join(" · ");
}
function showExport() {
  el("pairNote").hidden = !meta.lists;
  put("named", "Confidence > " + meta.confidence);
  put("testLabel", meta.lists ? "Matched starting peaks" : "Measured increments");
  put("hits", meta.lists ? meta.named + " / " + meta.listed : run.measured.filter(Boolean).length + " / " + meta.pairs);
  put("testNote", meta.lists ? "In-window starting list" : "Quadrature · " + meta.mode);
  el("files").hidden = false;
  el("guide").href = meta.html_guide ? "README.html" : meta.guide;
  el("comparison").hidden = !meta.comparison_page;
  if (meta.comparison_page) el("comparison").href = "comparison.pdf#page=" + meta.comparison_page;
  el("peakMap").href = filePath("keypoints.png");
  el("ranked").hidden = el("assignments").hidden = !meta.lists;
  if (meta.lists) {
    el("ranked").href = filePath("shifts.csv");
    el("assignments").href = filePath("assignments.csv");
  }
  el("scatter").hidden = el("references").hidden = !meta.has_target;
  if (meta.has_target) {
    el("scatter").href = filePath("shifts.png");
    el("references").href = filePath("references.csv");
  }
  el("curveTable").href = filePath("trajectories.csv");
  el("reconstruction").hidden = el("reconstructionNote").hidden = !meta.snapshots;
  if (meta.snapshots) {
    el("fitPlane").href = filePath("reconstructed.ft2");
    el("framesTable").href = filePath("frames.csv");
    const jump = el("jump");
    jump.replaceChildren();
    jump.add(new Option("Go to snapshot…", ""));
    for (const j of meta.snapshots)
      jump.add(new Option("Snapshot " + j + (j === meta.hot_increment ? (meta.control ? " · end" : " · hot") : ""), j));
    el("frame").value = meta.snapshots[0];
  }
}
function showSavedScan() {
  el("files").hidden = el("pairNote").hidden = true;
  el("savedNote").hidden = !meta.lists;
  el("magnitudeNote").hidden = !run.pixels;
  put("magnitudeLabel", run.pixels ? "Measured magnitude and fitted path" : "Fitted path");
  put("named", meta.confidence == null ? "Analytical detection" : "Confidence > " + meta.confidence);
  const source = meta.stage === "paired" ? "Frozen start assignments"
    : "Display labels from increment " + meta.anchor;
  const paired = meta.stage === "paired";
  put("testLabel", paired ? "Matched starting peaks" : meta.lists ? "Named tracks" : "Measured increments");
  put("hits", meta.lists ? meta.named + " / " + (paired ? meta.listed : meta.tracks)
    : run.measured.filter(Boolean).length + " / " + meta.pairs);
  put("testNote", meta.lists ? source : "Quadrature · " + meta.mode);
  const points = meta.position_points ? " · " + meta.position_points + " control points per axis" : "";
  put("source", el("source").textContent + " · " + meta.trajectory + " paths" + points +
    " · " + meta.amplitude + " height");
  const note = meta.stage === "paired"
    ? "Assignments are frozen at the start. Later positions are linked by the original label."
    : "Names are for display only. They were matched at increment " + meta.anchor +
      " using the earliest supplied list. Saved predictions are unchanged.";
  put("savedNote", note + " Gold diamonds show the selected track’s annotations. " +
    "Choose a list to see all its in-window peaks, including unmatched labels.");
  const menu = el("peakLists");
  menu.hidden = !meta.lists;
  menu.replaceChildren();
  menu.add(new Option("Selected label only", ""));
  run.overlays.forEach((list, i) => {
    menu.add(new Option("List at " + list.increment + " · " + list.points.length + " peaks", i));
  });
}
function filePath(filename) {
  return meta.directory ? meta.directory.split("/").map(encodeURIComponent).join("/") + "/" + filename : filename;
}
function frameFiles() {
  const saved = meta.snapshots.includes(frame);
  const stem = filePath("keypoints/t" + String(frame).padStart(3, "0"));
  el("jump").value = saved ? String(frame) : "";
  el("framePlane").hidden = !saved;
  el("framePlane").href = saved ? stem + ".ft2" : "";
  el("peakList").href = stem + ".list";
  put("peakList", "Sparky list · " + frame);
}
function changeRun() {
  const previous = selected?.assignment;
  const protein = meta?.protein;
  run = runs[+el("run").value];
  meta = run.meta;
  pixels = atob(run.pixels);
  last = run.g.length - 1;
  el("frame").max = last;
  el("frame").value = Math.round(last * 0.16);
  el("filter").value = meta.named && meta.stage !== "raw" ? "named" : "all";
  el("zoom").selectedIndex = 0;
  put("total", meta.tracks);
  const method = {
    physics: "Analytical peak search",
    neural: "CNN positions",
    neural_fixed: "CNN with fixed-candidate optimization",
    neural_refined: "CNN with signal refinement",
    neural_flexible: "CNN with fitted trajectories",
    temporal: "Temporal CNN trajectories",
    temporal_fixed: "Temporal CNN with fixed-candidate optimization",
    temporal_refined: "Temporal CNN with signal refinement",
    physics_flexible: "Fitted trajectories",
  };
  const end = meta.control ? "End" : "Hot";
  el("listKey").hidden = !meta.lists;
  put("endLabel", end);
  put("hotTitle", end);
  el("endpointNote").hidden = meta.flexible;
  el("curveNote").hidden = !meta.flexible;
  el("chordControl").hidden = el("chordNote").hidden = !meta.flexible || !meta.stage;
  el("showChord").checked = false;
  put("heightLaw", meta.amplitude === "constant"
    ? "This fit holds each peak’s height constant." : "It may rise or fall.");
  put("method", "Variable temperature · 2D HSQC" + (method[meta.method] ? " · " + method[meta.method] : ""));
  put("stationary", "RMS distance to best line");
  const supplied = meta.profile === "provided";
  const progress = supplied ? "Supplied temperature" : meta.control ? "Acquisition progress" : "Common motion";
  put("tempLabel", progress);
  put("thermalTitle", progress + (supplied ? " · °C" : " · %"));
  put("law", meta.control ? "Stable control" : meta.profile);
  put("profileNote", supplied
    ? "The thermal trace shows the supplied temperature readings."
    : meta.control ? "The percentage for a stable control describes progress through the acquisition."
    : "The common motion profile needs independent calibration to give absolute temperatures.");
  put("source", title(run) + (meta.control ? " · last increment " : " · end of heating at increment ") + meta.hot_increment +
    (meta.carriers ? " · carrier labels " + meta.carriers.join(" / ") + " ppm" : " · FT1 carrier labels") +
    (meta.min_bend ? " · bend ≥ " + meta.min_bend + " Hz" : "") +
    (meta.snapshots ? " · " + pct(meta.fitted_energy) + " of measured signal energy explained in this fit" +
      " · FT2 Pearson r " + fmt(meta.ft2_r, 4) : ""));
  selected = protein === meta.protein && previous ? run.tracks.find((t) => t.assignment === previous) : null;
  if (meta.stage) showSavedScan();
  else showExport();
  filter();
}
function shiftHz(t) {
  return Math.hypot(t.delta_h * meta.h_mhz, t.delta_n * meta.n_mhz);
}
function filter() {
  const mode = el("filter").value;
  tracks = run.tracks.filter((t) => {
    if (mode === "named") return !!t.assignment;
    if (mode === "unnamed") return !t.assignment;
    if (mode === "review") return !!t.flags;
    return true;
  });
  if (mode === "bend") {
    tracks.sort((a, b) => b.bend_rms_hz - a.bend_rms_hz);
    selected = tracks[0];
  }
  if (mode === "named") {
    tracks.sort((a, b) => shiftHz(b) - shiftHz(a) || a.assignment.localeCompare(b.assignment));
    if (!tracks.includes(selected)) selected = tracks[0];
  }
  const choice = el("choose");
  choice.replaceChildren();
  for (const t of tracks) {
    const shift = mode === "named" ? "  ·  " + fmt(shiftHz(t), 1) + " Hz" : "";
    choice.add(new Option((t.assignment || "Unnamed") + "  ·  #" + t.track + shift, t.track));
  }
  selected =
    tracks.find((t) => t === selected) || tracks.find((t) => t.assignment && !t.flags) || tracks[0];
  if (selected) choice.value = selected.track;
  redraw();
}
function setTrack(t) {
  if (t) {
    selected = t;
    el("choose").value = t.track;
    redraw();
  }
}
function stepTrack(k) {
  if (tracks.length) setTrack(tracks[(tracks.indexOf(selected) + k + tracks.length) % tracks.length]);
}
function context(id) {
  const c = el(id),
    w = c.clientWidth,
    h = c.clientHeight,
    d = window.devicePixelRatio || 1;
  c.width = Math.round(w * d);
  c.height = Math.round(h * d);
  const ctx = c.getContext("2d");
  ctx.scale(d, d);
  ctx.font = "12px 'DejaVu Sans', system-ui, sans-serif";
  ctx.textBaseline = "middle";
  return [ctx, w, h];
}
function line(ctx, x1, y1, x2, y2, color, width = 1) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}
function dot(ctx, x, y, r, color, outline = "white") {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = outline;
  ctx.lineWidth = 1.3;
  ctx.stroke();
}
function diamond(ctx, x, y) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(Math.PI / 4);
  ctx.fillStyle = gold;
  ctx.fillRect(-3.5, -3.5, 7, 7);
  ctx.strokeStyle = "white";
  ctx.lineWidth = 1;
  ctx.strokeRect(-3.5, -3.5, 7, 7);
  ctx.restore();
}
function text(ctx, s, x, y, align = "left", color = grey) {
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(s, x, y);
}
function range(values, padding) {
  let a = Infinity, b = -Infinity;
  for (const v of values) {
    a = Math.min(a, v);
    b = Math.max(b, v);
  }
  if (a === b && !padding) padding = 0.5;
  return [a - padding, b + padding];
}
function tickStep(target) {
  const base = 10 ** Math.floor(Math.log10(target));
  return base * [1, 2, 5, 10].find((v) => v * base >= target);
}
function map() {
  const [ctx, w, h] = context("plane"),
    left = 46,
    right = w - 16,
    top = 22,
    bottom = h - 43;
  const detail = el("zoom").value === "peak" && !!selected;
  const zoom = +el("zoom").value || 1;
  const all = detail ? [selected] : run.tracks;
  clicks = [];
  const list = el("peakLists").value;
  const overlayPoints = list === "" ? [] : run.overlays?.[+list]?.points || [];
  if (!all.length && !overlayPoints.length) {
    text(ctx, "No tracks detected", w / 2, h / 2, "center");
    return;
  }
  const [loH, hiH] = range(
    all.flatMap((t) => [...t.h, ...t.refs.map((r) => r[1])])
      .concat(detail ? [] : overlayPoints.map((r) => r[1])),
    detail ? 0.005 : 0.2,
  );
  const [loN, hiN] = range(
    all.flatMap((t) => [...t.n, ...t.refs.map((r) => r[2])])
      .concat(detail ? [] : overlayPoints.map((r) => r[2])),
    detail ? 0.025 : 1.2,
  );
  const midH = selected && zoom > 1 ? (selected.h_start + selected.h_hot) / 2 : (loH + hiH) / 2;
  const midN = selected && zoom > 1 ? (selected.n_start + selected.n_hot) / 2 : (loN + hiN) / 2;
  const spanH = (hiH - loH) / zoom,
    spanN = (hiN - loN) / zoom;
  const X = (v) => left + ((midH - v) / spanH + 0.5) * (right - left);
  const Y = (v) => top + ((v - midN) / spanN + 0.5) * (bottom - top);
  const ax = tickStep(spanH / Math.max(2, (right - left) / 58));
  const ay = tickStep(spanN / Math.max(2, (bottom - top) / 48));
  const precision = (step) => Math.max(0, -Math.floor(Math.log10(step)));
  for (let a = Math.ceil((midH - spanH / 2) / ax) * ax; a <= midH + spanH / 2; a += ax) {
    line(ctx, X(a), top, X(a), bottom, "#e1e9eb");
    text(ctx, fmt(a, precision(ax)), X(a), bottom + 14, "center");
  }
  for (let a = Math.ceil((midN - spanN / 2) / ay) * ay; a <= midN + spanN / 2; a += ay) {
    line(ctx, left, Y(a), right, Y(a), "#e1e9eb");
    text(ctx, fmt(a, precision(ay)), left - 7, Y(a), "right");
  }
  text(ctx, "¹⁵N  ppm", 3, 7);
  text(ctx, "¹H  ppm", (left + right) / 2, h - 7, "center");
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.clip();
  for (const [, h, n] of overlayPoints) diamond(ctx, X(h), Y(n));
  const others = detail ? [] : tracks.filter((t) => t !== selected);
  for (const t of [...others, ...(selected ? [selected] : [])]) {
    const on = t === selected,
      x = X(t.h_start),
      y = Y(t.n_start),
      u = X(t.h_hot),
      v = Y(t.n_hot);
    const a = X(t.h[frame]), b = Y(t.n[frame]);
    ctx.globalAlpha = on ? 1 : t.assignment ? 0.83 : 0.5;
    if (on && el("showChord").checked) {
      ctx.save();
      ctx.setLineDash([2, 4]);
      line(ctx, x, y, u, v, "#506979", 1.5);
      ctx.restore();
    }
    ctx.beginPath();
    ctx.moveTo(x, y);
    let previousX = x, previousY = y;
    for (let j = 1; j <= last; j++) {
      const nextX = X(t.h[j]), nextY = Y(t.n[j]);
      ctx.lineTo(nextX, nextY);
      clicks.push({t, x: previousX, y: previousY, u: nextX, v: nextY});
      previousX = nextX;
      previousY = nextY;
    }
    ctx.strokeStyle = on ? ink : "#7d959e";
    ctx.lineWidth = on ? 2.5 : 1.3;
    ctx.lineJoin = "round";
    ctx.stroke();
    dot(ctx, x, y, on ? 5 : 2.6, "white", cold);
    dot(ctx, u, v, on ? 5 : 3.3, hot);
    dot(ctx, a, b, on ? 5 : 2.4, ink);
    if (on) {
      for (const ref of t.refs) diamond(ctx, X(ref[1]), Y(ref[2]));
      const label = t.assignment || "#" + t.track;
      const tw = ctx.measureText(label).width + 14;
      const heights = [y, v, ...t.n.map(Y), ...t.refs.map((r) => Y(r[2]))];
      const above = Math.min(...heights) - 33;
      const l = clamp(a - tw / 2, left, right - tw),
        k = clamp(above >= top ? above : Math.max(...heights) + 10, top, bottom - 22);
      ctx.fillStyle = ink;
      ctx.fillRect(l, k, tw, 22);
      text(ctx, label, l + 7, k + 11, "left", "white");
    }
  }
  ctx.restore();
  if (!tracks.length && !overlayPoints.length) text(ctx, "No tracks match the filter", w / 2, h / 2, "center");
}
function trace(id, values, refs, pad, decimals, chord = []) {
  const [ctx, w, h] = context(id),
    left = 60,
    right = w - 12,
    top = 10,
    bottom = h - 23;
  const heat = id === "hpath" && !!pixels,
    temp = id === "thermal";
  let [lo, hi] = range([...values, ...chord, ...refs.map((r) => r[1])], pad);
  if (id === "height") lo = 0;
  const X = (j) => left + (j / last) * (right - left);
  const Y = (q) => top + ((hi - q) / (hi - lo)) * (bottom - top);
  if (heat) {
    const first = (run.left - hi) / run.step,
      end = (run.left - lo) / run.step;
    const image = document.createElement("canvas");
    image.width = last + 1;
    image.height = Math.ceil(bottom - top);
    const c = image.getContext("2d"),
      im = c.createImageData(image.width, image.height);
    for (let i = 0; i < image.height; i++) {
      const column = first + ((end - first) * (i + 0.5)) / image.height;
      const k = Math.round(column);
      for (let j = 0; j <= last; j++) {
        const a = k < 0 || k >= run.width ? 0 : pixels.charCodeAt(j * run.width + k) / 255;
        const pos = (i * image.width + j) * 4;
        im.data[pos] = 9 + 125 * a ** 3;
        im.data[pos + 1] = 35 + 189 * a;
        im.data[pos + 2] = 56 + 141 * a;
        im.data[pos + 3] = 255;
      }
    }
    c.putImageData(im, 0, 0);
    ctx.drawImage(image, left, top, right - left, bottom - top);
  }
  if (run.measured) {
    ctx.fillStyle = heat ? "#d9e3ed75" : "#6f87952e";
    const width = (right - left) / last;
    run.measured.forEach((value, j) => {
      if (!value) ctx.fillRect(X(j) - width / 2, top, width, bottom - top);
    });
  }
  for (const v of [hi, (hi + lo) / 2, lo]) {
    if (!heat) line(ctx, left, Y(v), right, Y(v), "#e1e9eb");
    text(ctx, fmt(v, decimals), left - 6, Y(v), "right");
  }
  for (const j of [0, Math.round(last / 2), last]) text(ctx, j, X(j), bottom + 13, "center");
  for (let j = 1; j <= last; j++)
    line(ctx, X(j - 1), Y(values[j - 1]), X(j), Y(values[j]), heat ? "white" : temp ? hot : cold, 2.1);
  if (chord.length) {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(X(0), Y(chord[0]));
    for (let j = 1; j <= last; j++) ctx.lineTo(X(j), Y(chord[j]));
    ctx.setLineDash([2, 4]);
    ctx.strokeStyle = heat ? "#ffd473" : "#c65427";
    ctx.lineWidth = 1.7;
    ctx.stroke();
    ctx.restore();
  }
  for (const [j, v] of refs) diamond(ctx, X(j), Y(v));
  line(ctx, X(frame), top, X(frame), bottom, heat ? "#ffffffe0" : "#748c98", 1);
  dot(ctx, X(frame), Y(values[frame]), 4.5, heat ? hot : ink);
}
function redraw() {
  frame = +el("frame").value;
  if (meta.snapshots) frameFiles();
  const supplied = meta.profile === "provided";
  const temps = run.g.map((g) => supplied ? meta.start_c + g * (meta.hot_c - meta.start_c) : 100 * g);
  put("degrees", supplied ? fmt(temps[frame], 2) + " °C" : fmt(temps[frame], 1) + "%");
  put("delay", "t₁ = " + fmt(run.t1[frame]) + " ms");
  const gap = run.measured?.[frame] === false;
  put("counter", "Increment " + frame + " / " + last + (gap ? " · missing" : ""));
  map();
  trace("thermal", temps, [], supplied ? 0.1 : 0, 1);
  el("detail").hidden = !selected;
  const named = el("filter").value === "named";
  put("scoreLabel", named ? "Selected peak shift" : "Selected peak bend");
  put("stationary", named ? (meta.control ? "Start to end" : "Start to hot point") : "RMS distance to best line");
  put("moving", selected ? fmt(named ? shiftHz(selected) : selected.bend_rms_hz, 3) + " Hz" : "—");
  put("trackTitle", selected ? selected.assignment || "Track " + selected.track : "No selection");
  if (!selected) return;
  const t = selected;
  const chord = el("showChord").checked;
  const grid = el("shifts");
  grid.replaceChildren();
  for (const [label, start, end, delta, value] of [
    ["¹H", t.h_start, t.h_hot, t.delta_h, t.h[frame]],
    ["¹⁵N", t.n_start, t.n_hot, t.delta_n, t.n[frame]],
  ]) {
    const row = grid.insertRow();
    for (const s of [label, fmt(start), fmt(end), (delta > 0 ? "+" : "") + fmt(delta, 4), fmt(value, 4)])
      row.insertCell().textContent = s;
  }
  trace("hpath", t.h, t.refs.map(([j, h]) => [j, h]), 0.055, 3,
    chord ? run.g.map((g) => t.h_start + t.delta_h * g) : []);
  trace("npath", t.n, t.refs.map(([j, , n]) => [j, n]), 0.045, 2,
    chord ? run.g.map((g) => t.n_start + t.delta_n * g) : []);
  const max = Math.max(...t.height);
  trace("height", t.height, [], Math.max(0.1, 0.08 * max), max < 20 ? 1 : 0);
  const direct = meta.method === "temporal" || meta.method === "neural";
  const status = gap ? "predicted in gap" : direct ? "network" : "fitted";
  put("heightValue", fmt(t.height[frame], 2) + " · " + status);
  put("quality", "Track " + t.track + (t.neural_score == null ? "" : " · CNN score " + fmt(t.neural_score, 4)));
  put("flags", t.flags ? "Review " + t.flags.replaceAll("_", " ").replaceAll("|", ", ") : "");
  const refs = t.refs.map(([j, h, n]) =>
    "Increment " + j + " list · ¹H " + fmt(h) + " ppm · ¹⁵N " + fmt(n) + " ppm");
  put("reference", refs.join("    /    ") || (meta.lists ? "No matched label." : ""));
}
function trackCSV() {
  const t = selected;
  const fields = ["track", "assignment", "neural_score", "bend_rms_hz",
                  "increment", "measured", "t1_s", "fraction", "h_ppm", "n_ppm", "height_noise_units"];
  const quote = (v) => typeof v === "string" ? '"' + v.replaceAll('"', '""') + '"' : v;
  const rows = run.g.map((g, j) => [
    t.track, t.assignment, t.neural_score, t.bend_rms_hz, j, run.measured[j],
    run.t1[j] / 1000, g, t.h[j], t.n[j], t.height[j],
  ]);
  return [fields, ...rows].map((r) => r.map(quote).join(",")).join("\r\n") + "\r\n";
}
el("download").onclick = () => {
  const blob = new Blob([trackCSV()], {type: "text/csv;charset=utf-8"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  const name = meta.experiment + "-" + (selected.assignment || selected.track);
  link.download = name.replace(/[^\w.-]/g, "_") + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
el("plane").addEventListener("click", (ev) => {
  let best = 16,
    track;
  for (const { t, x, y, u, v } of clicks) {
    const dx = u - x,
      dy = v - y,
      a = ev.offsetX - x,
      b = ev.offsetY - y;
    const scale = clamp((a * dx + b * dy) / Math.max(1e-6, dx * dx + dy * dy), 0, 1);
    const d = Math.hypot(a - scale * dx, b - scale * dy);
    if (d < best) {
      best = d;
      track = t;
    }
  }
  setTrack(track);
});
for (const chart of ["thermal", "npath", "hpath", "height"])
  el(chart).onclick = (e) => {
    el("frame").value = Math.round(last * clamp((e.offsetX - 60) / (e.target.clientWidth - 72), 0, 1));
    redraw();
  };
runs.forEach((r, i) => el("run").add(new Option(title(r), i)));
el("run").selectedIndex = 0;
el("run").onchange = changeRun;
el("jump").onchange = () => {
  if (el("jump").value !== "") el("frame").value = el("jump").value;
  redraw();
};
el("showChord").onchange = redraw;
el("filter").onchange = filter;
el("zoom").onchange = redraw;
el("peakLists").onchange = () => {
  const value = el("peakLists").value;
  if (value !== "") el("frame").value = run.overlays[+value].increment;
  redraw();
};
el("choose").onchange = () => setTrack(tracks[el("choose").selectedIndex]);
el("prevTrack").onclick = () => stepTrack(-1);
el("nextTrack").onclick = () => stepTrack(1);
el("back").onclick = () => {
  el("frame").stepDown();
  redraw();
};
el("next").onclick = () => {
  el("frame").stepUp();
  redraw();
};
el("frame").oninput = redraw;
window.addEventListener("resize", redraw);
changeRun();
