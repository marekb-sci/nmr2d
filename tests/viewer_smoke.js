// Execute the exported offline page in Node with a minimal canvas and DOM.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const canvas = new Proxy({
  createImageData: (w, h) => ({data: new Uint8ClampedArray(w * h * 4)}),
  measureText: (s) => ({width: s.length * 7}),
}, {
  get(target, key) {
    if (key in target) return target[key];
    return (...args) => {
      for (const arg of args)
        if (typeof arg === "number") assert(Number.isFinite(arg), "Invalid coordinate in " + key);
    };
  },
});

class Option {
  constructor(text, value) {
    this.text = text;
    this.value = String(value);
  }
}

class Element {
  selectedIndex = 0;
  options = [];
  clientWidth = 550;
  clientHeight = 195;
  getContext() { return canvas; }
  addEventListener(event, handler) { this["on" + event] = handler; }
  insertRow() { return {insertCell: () => ({})}; }
  add(item) { this.options.push(item); }
  replaceChildren() { this.options = []; this.selectedIndex = 0; }
  get value() { return this.options[this.selectedIndex]?.value ?? this.current ?? ""; }
  set value(value) {
    this.current = String(value);
    if (this.options.length) this.selectedIndex = this.options.findIndex(o => o.value === this.current);
  }
}

// This function runs in the same JavaScript context as the viewer.
function exercise() {
  assert(runs.length);
  for (const [k, item] of runs.entries()) {
    el("run").selectedIndex = k;
    el("run").onchange();
    assert.equal(run, item);
    if (meta.named && meta.stage !== "raw") {
      assert.equal(tracks.length, meta.named);
      assert.equal(el("filter").value, "named");
      assert(tracks.every(t => t.assignment));
      assert(tracks.every((t, i) => !i || shiftHz(t) <= shiftHz(tracks[i-1])));
      assert.equal(el("scoreLabel").textContent, "Selected peak shift");
    }
    if (!meta.stage) {
      assert.equal(el("scatter").hidden, !meta.has_target);
      assert.equal(el("ranked").hidden, !meta.lists);
      assert.equal(el("assignments").hidden, !meta.lists);
    }
    el("filter").value = "all";
    el("filter").onchange();
    assert.equal(tracks.length, meta.tracks);
    if (meta.position_points) {
      assert(el("source").textContent.includes(meta.position_points + " control points per axis"));
    }
    assert.equal(el("detail").hidden, !tracks.length);
    assert.equal(el("degrees").textContent.endsWith("°C"), meta.profile === "provided");
    for (const j of [0, Math.floor(last / 2), last]) {
      el("frame").value = j;
      el("frame").oninput();
      assert.equal(frame, j);
      assert.equal(el("counter").textContent.includes("missing"), !run.measured[j]);
    }
    if (selected) {
      assert.equal(trackCSV().trimEnd().split("\r\n").length, meta.pairs + 1);
      const first = selected;
      el("nextTrack").onclick();
      el("prevTrack").onclick();
      assert.equal(selected, first);
      el("zoom").value = "peak";
      el("zoom").onchange();
      el("showChord").checked = !el("chordControl").hidden;
      el("showChord").onchange();
    }
    for (const [i, overlay] of (run.overlays || []).entries()) {
      el("peakLists").value = i;
      el("peakLists").onchange();
      assert.equal(frame, overlay.increment);
    }
    for (const mode of ["named", "unnamed", "review", "bend"]) {
      el("filter").value = mode;
      el("filter").onchange();
      assert.equal(el("detail").hidden, !tracks.length);
      if (mode === "named") assert(tracks.every(t => t.assignment));
      if (mode === "unnamed") assert(tracks.every(t => !t.assignment));
      if (mode === "review") assert(tracks.every(t => t.flags));
      if (mode === "bend" && tracks.length)
        assert.equal(selected.bend_rms_hz, Math.max(...run.tracks.map(t => t.bend_rms_hz)));
    }
  }
  return runs.length;
}

for (const filename of process.argv.slice(2)) {
  const html = fs.readFileSync(filename, "utf8");
  const elements = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(m => [m[1], new Element()]));
  const document = {
    createElement: () => new Element(),
    getElementById(id) {
      assert(elements.has(id), "Missing element " + id);
      return elements.get(id);
    },
  };
  for (const [, id, body] of html.matchAll(/<select id="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g))
    for (const [, value] of body.matchAll(/<option value="([^"]*)"/g))
      elements.get(id).add(new Option("", value));
  elements.get("data").textContent = html.split('type="application/json">')[1].split("</script>")[0];
  const script = html.split("<script>")[1].split("</script>")[0];
  const count = vm.runInNewContext(script + "\n(" + exercise.toString() + ")()", {
    assert, atob, document, Option, window: new Element(),
  }, {filename});
  console.log(filename, count, "scans");
}
