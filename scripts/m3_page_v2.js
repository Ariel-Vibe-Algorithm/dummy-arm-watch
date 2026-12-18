/* The M3 page: what moves (scripts/m3_page_v2.py puts this inside docs/index.html).
   Every number it starts from is in the page's JSON (#page-data), written by the generator. Two files are loaded
   only when needed: rows.bin (every row of the test) and model.bin (the chosen model's trees). */

// The model and the planned move, without the page: tests/test_m3_page_v2.py runs this part in node.
function m3Core(L) {
  "use strict";
  function parseModel(buf) {
    const dv = new DataView(buf);
    if (new TextDecoder().decode(new Uint8Array(buf, 0, 4)) !== "HGB1") throw new Error("model.bin: not a model file");
    const trees = dv.getUint32(4, true), nf = dv.getUint32(8, true), start = dv.getFloat64(12, true);
    const mean = new Float64Array(nf), scale = new Float64Array(nf);
    for (let j = 0; j < nf; j++) { mean[j] = dv.getFloat64(20 + 8 * j, true); scale[j] = dv.getFloat64(20 + 8 * (nf + j), true); }
    let at = 20 + 16 * nf, total = 0;
    const counts = [];
    for (let k = 0, p = at; k < trees; k++) { const c = dv.getUint32(p, true); counts.push(c); total += c; p += 4 + 14 * c; }
    const feat = new Int8Array(total), left = new Uint32Array(total), right = new Uint32Array(total), value = new Float64Array(total);
    const base = new Uint32Array(trees);
    let node = 0;
    for (let k = 0; k < trees; k++) {
      at += 4;
      base[k] = node;
      for (let j = 0; j < counts[k]; j++, node++, at += 14) {
        feat[node] = dv.getInt8(at);
        left[node] = base[k] + dv.getUint16(at + 2, true);
        right[node] = base[k] + dv.getUint16(at + 4, true);
        value[node] = dv.getFloat64(at + 6, true);
      }
    }
    if (at !== buf.byteLength || nf !== L.features.length) throw new Error("model.bin: wrong size");
    return { trees, nf, start, mean, scale, feat, left, right, value, base, nodes: total, bytes: buf.byteLength };
  }
  // The prediction, as scikit-learn makes it: scale the inputs, walk every tree (left when the input is <= the
  // threshold), add the leaves in order to the start value; a lag is never below 0.
  function predict(M, row, leaves = null) {
    const x = new Float64Array(M.nf);
    for (let j = 0; j < M.nf; j++) x[j] = (row[j] - M.mean[j]) / M.scale[j];
    let sum = M.start;
    for (let k = 0; k < M.trees; k++) {
      let node = M.base[k];
      while (M.feat[node] >= 0) node = x[M.feat[node]] <= M.value[node] ? M.left[node] : M.right[node];
      sum += M.value[node];
      if (leaves) leaves.push(M.value[node]);
    }
    return Math.max(0, sum);
  }
  // features.plan_move + from_commands + add_features, as the app does them (Python's round: halves to even).
  const pyRound = x => { const f = Math.floor(x), d = x - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };
  function planInputs(start, end, speed) {
    const C = L.cycle, steps = Math.max(1, pyRound(Math.abs(end - start) / speed / C)), still = pyRound(1.0 / C);
    const line = [];
    for (let i = 0; i < still; i++) line.push(start);
    const step = (end - start) / steps;
    for (let i = 0; i <= steps; i++) line.push(i === steps ? end : i * step + start);
    for (let i = 0; i < still; i++) line.push(end);
    const width = pyRound(0.2 / C), n = line.length, left = width >> 1;
    // np.convolve(np.pad(line, width, "edge"), ones(width) / width, "same")[width:-width]: the mean of the 6 commands
    // around each cycle (3 before it, 2 after), each times 1/6, added in order from 0, as numpy's small_correlate
    // does. This is the web version of the app (numpy in WebAssembly, and a Linux server). numpy on a Mac fuses the
    // multiply with the add, which can move the last digit: rarely, that sends a cycle down another branch of a tree.
    const smooth = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < width; j++) s += line[Math.min(n - 1, Math.max(0, i - left + j))] * (1 / width);
      smooth[i] = s;
    }
    const J = L.joints.length, sh = L.shoulder, rows = [];
    for (let i = 0; i < n; i++) {
      const cmd = L.rest.slice();
      cmd[sh] = smooth[i];
      const dt = i * C - (i - 1) * C;
      const speeds = Array.from({ length: J }, (_, j) => (i === 0 || j !== sh ? 0 : (smooth[i] - smooth[i - 1]) / dt));
      const moves = L.moves.map(m => smooth[i] - smooth[Math.max(0, i - m)]);
      rows.push([...cmd, ...speeds, ...moves, Math.abs(speeds[sh]), ...moves.map(Math.abs)]);
    }
    return rows;
  }
  // features.predict_band: the range around a prediction, from the model's own errors on runs it never saw.
  function band(lag) {
    let g = 0;
    while (g < L.band.edges.length && L.band.edges[g] <= lag) g++;
    return [Math.max(0, lag + L.band.below[g]), lag + L.band.above[g]];
  }
  // app.familiarity: outside what the model saw, rare (past the 0.5th or 99.5th percentile), or familiar.
  function familiarity(rows) {
    const outside = [], rare = [];
    L.features.forEach((f, j) => {
      const [lo, rLo, rHi, hi] = L.ranges[f];
      if (rows.some(r => r[j] < lo || r[j] > hi)) outside.push(f);
      else if (rows.some(r => r[j] < rLo || r[j] > rHi)) rare.push(f);
    });
    return outside.length ? ["outside", outside] : rare.length ? ["rare", rare] : ["familiar", []];
  }
  return { parseModel, predict, planInputs, band, familiarity };
}
if (typeof module !== "undefined") module.exports = { m3Core };

if (typeof document !== "undefined") (() => {
  "use strict";
  const D = JSON.parse(document.getElementById("page-data").textContent);
  const CORE = m3Core(D.live);
  const { predict, planInputs, band, familiarity } = CORE;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const LRI = "⁦", PDI = "⁩";
  const TINY = Object.fromEntries(D.models.map(m => [m.key, m.tiny]));

  // ------------------------------------------------------------------------------------------ formatting
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fix = (x, p) => x.toFixed(p).replace("-", "−");
  // a number with its degree sign is one piece in a Hebrew line (after a Latin word a bare number would be read before the word)
  const deg = (x, p = 3) => `\u2066${fix(x, p)}°\u2069`;
  const signed = (x, p = 3) => `<bdi dir="ltr">${x >= 0 ? "+" : ""}${fix(x, p)}°</bdi>`;
  const pct = (x, p = 1) => `${(100 * x).toFixed(p)}%`;
  const plain = (x, p = 2) => `${LRI}${fix(x, p)}°${PDI}`; // for text that is not HTML (the tooltip)
  const twoSig = x => String(Number(x.toPrecision(2)));
  const ratioWords = r => (Math.abs(r - 1) < 1e-9 ? "שתי הטעויות באותו מחיר"
    : r > 1 ? `הערכת חסר יקרה פי ${twoSig(r)}` : `הערכת יתר יקרה פי ${twoSig(1 / r)}`);
  const count = x => x.toLocaleString("en-US");
  // a count before a noun, in Hebrew: one is singular and comes after the noun ("הערכת יתר אחת"), any other count first
  const howMany = (k, one, many) => (k === 1 ? one : `${k} ${many}`);
  const and_ = s => (/^\d/.test(s) ? "ו-" : "ו") + s; // "והערכת יתר אחת", "ו-2 הערכות יתר"

  // ------------------------------------------------------------------------------------------ theme
  const root = document.documentElement;
  $("#theme").addEventListener("click", () => {
    const dark = getComputedStyle(root).getPropertyValue("--is-dark").trim() === "1";
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("m3-theme", root.dataset.theme); } catch (e) { /* private mode */ }
  });

  // ------------------------------------------------------------------------------------------ the tooltip
  const tip = $("#tip");
  let tipFor = null;
  function place(x, y) {
    const r = tip.getBoundingClientRect();
    let left = x + 14, top = y + 16;
    if (left + r.width > innerWidth - 8) left = x - r.width - 14;
    if (top + r.height > innerHeight - 8) top = y - r.height - 12;
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${Math.max(8, top)}px`;
  }
  function showTip(text, x, y, owner = null) {
    tip.textContent = text;
    tip.hidden = false;
    tipFor = owner;
    place(x, y);
  }
  function hideTip() { tip.hidden = true; tipFor = null; }
  const tipOf = e => (e.target && e.target.closest ? e.target.closest("[data-tip]") : null);
  document.addEventListener("pointerover", e => { const el = tipOf(e); if (el) showTip(el.dataset.tip, e.clientX, e.clientY, el); });
  document.addEventListener("pointermove", e => { if (tipFor && !tip.hidden && tipOf(e) === tipFor) place(e.clientX, e.clientY); });
  document.addEventListener("pointerout", e => {
    const el = tipOf(e);
    if (el && el === tipFor && !(e.relatedTarget && el.contains(e.relatedTarget))) hideTip();
  });
  document.addEventListener("focusin", e => {
    const el = tipOf(e);
    if (el) { const r = el.getBoundingClientRect(); showTip(el.dataset.tip, r.left + r.width / 2, r.top + r.height / 2, el); }
  });
  document.addEventListener("focusout", e => { if (tipFor && e.target === tipFor) hideTip(); });
  document.addEventListener("keydown", e => { if (e.key === "Escape") hideTip(); });
  addEventListener("scroll", () => { if (tipFor) hideTip(); }, { passive: true });

  // ------------------------------------------------------------------------------------------ where am I
  const navLinks = $$("nav.sticky a"), navBox = $(".nav-in");
  const inView = new Set(); // the chapters that cross the reading line now (none above the first one, or between two)
  const spy = new IntersectionObserver(entries => {
    for (const en of entries) { if (en.isIntersecting) inView.add(en.target.id); else inView.delete(en.target.id); }
    let current = null;
    navLinks.forEach(a => {
      if (!current && inView.has(a.getAttribute("href").slice(1))) { current = a; a.setAttribute("aria-current", "true"); }
      else a.removeAttribute("aria-current");
    });
    if (!current) return;
    // on a narrow screen the bar scrolls sideways: bring the current chapter into view (only the bar moves)
    const r = current.getBoundingClientRect(), b = navBox.getBoundingClientRect();
    if (r.left < b.left || r.right > b.right) navBox.scrollBy({ left: r.left - b.left - (b.width - r.width) / 2 });
  }, { rootMargin: "-35% 0px -60% 0px" });
  navLinks.forEach(a => { const s = document.getElementById(a.getAttribute("href").slice(1)); if (s) spy.observe(s); });
  const progressBar = $(".progress");
  let progressQueued = false;
  function showProgress() {
    progressQueued = false;
    const max = root.scrollHeight - innerHeight;
    progressBar.style.setProperty("--p", max > 0 ? Math.min(1, Math.max(0, scrollY / max)).toFixed(4) : "0");
  }
  addEventListener("scroll", () => { if (!progressQueued) { progressQueued = true; requestAnimationFrame(showProgress); } }, { passive: true });
  showProgress();

  // ------------------------------------------------------------------------------------------ 1. the table
  const state = { scope: "all", line: String(D.wrongBy) };
  function renderTable() {
    const scope = state.scope, lk = state.line;
    const algs = D.models.filter(m => m.kind !== "baseline");
    const best = f => algs.reduce((a, b) => (f(b[scope]) < f(a[scope]) ? b : a)).key;
    const bestOf = { mae: best(m => m.mae), rmse: best(m => m.rmse), under: best(m => m.under[lk]), over: best(m => m.over[lk]) };
    const rows = D.models.map(e => {
      const m = e[scope];
      const cls = e.chosen ? ' class="chosen"' : e.kind === "baseline" ? ' class="base"' : "";
      const cell = (name, text, extra = "") => {
        const strong = bestOf[name] === e.key && e.kind !== "baseline";
        return `<td class="num">${strong ? "<strong>" : ""}${text}${strong ? "</strong>" : ""}${extra}</td>`;
      };
      const star = e.chosen ? '<span class="star">נבחר</span> ' : "";
      const setting = e.setting ? `<span class="setting"><bdi dir="ltr">${esc(e.setting)}</bdi></span>` : "";
      const vs = e.chosen ? "—" : `${signed(m.diff)}<span class="ci">${signed(m.diff_low)} עד ${signed(m.diff_high)}</span>`;
      const wins = e.chosen ? "—" : `${e.wins} מתוך 45`;
      return `<tr${cls} data-key="${e.key}"><th scope="row">${star}${esc(e.name)}${setting}</th>`
        + cell("mae", deg(m.mae), `<span class="ci"><bdi dir="ltr">${m.low.toFixed(3)}–${m.high.toFixed(3)}</bdi></span>`)
        + cell("rmse", deg(m.rmse)) + cell("under", pct(m.under[lk])) + cell("over", pct(m.over[lk]))
        + `<td class="num full">${deg(m.med)}</td><td class="num full">${deg(m.p90)}</td><td class="num full">${deg(m.p99)}</td>`
        + `<td class="num full">${deg(m.max, 2)}</td><td class="num full">${signed(m.bias)}</td><td class="num full">${fix(m.r2, 3)}</td>`
        + `<td class="num full">${vs}</td><td class="num full">${wins}</td></tr>`;
    });
    $("#compare tbody").innerHTML = rows.join("");
    $$("[data-line-label]").forEach(s => { s.textContent = `מעל ${lk}°`; });
    $$(".swap").forEach(s => { s.hidden = s.dataset.scopeShow !== scope; });
    $("#table-note").textContent = (scope === "all" ? `על כל ${count(D.n)} השורות. ` : `רק ${count(D.nMoving)} השורות שבהן הכתף זזה. `)
      + "מודגש: הטוב ביותר מבין חמשת המודלים בכל עמודה. שתי הטעויות הן באחוזים מהשורות.";
  }
  $$(".seg[data-control]").forEach(seg => seg.addEventListener("click", e => {
    const b = e.target.closest("button");
    if (!b) return;
    seg.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    state[seg.dataset.control] = b.dataset.value;
    renderTable();
  }));
  $("#full-metrics").addEventListener("change", e => { $("#table").classList.toggle("show-full", e.target.checked); });

  // ------------------------------------------------------------------------------------------ 2. which error is costlier
  const ratioEl = $("#cost-ratio");
  function renderCost() {
    const i = +ratioEl.value, r = D.ratios[i];
    const keys = D.keys.filter(k => k !== "mean");
    const order = keys.slice().sort((a, b) => D.cost[a][i] - D.cost[b][i]);
    $("#cost-readout").textContent = `${ratioWords(r)}: ${TINY[order[0]]} ראשון (${D.cost[order[0]][i].toFixed(3)}°).`;
    $("#cost-rank").innerHTML = order.map(k => `<li${k === D.chosen ? ' class="chosen"' : ""}>${esc(TINY[k])} <span class="num">${D.cost[k][i].toFixed(3)}°</span></li>`).join("");
    const x = (D.costChart.left + D.costChart.plot * i / (D.ratios.length - 1)).toFixed(1);
    const line = $("#cost-marker line");
    line.setAttribute("x1", x);
    line.setAttribute("x2", x);
    ratioEl.setAttribute("aria-valuetext", ratioWords(r));
  }
  ratioEl.addEventListener("input", renderCost);
  renderCost();

  // ------------------------------------------------------------------------------------------ the data files
  let rowsPromise = null, modelPromise = null;
  function loadRows() {
    if (!rowsPromise) {
      rowsPromise = fetch("rows.bin").then(r => {
        if (!r.ok) throw new Error(`rows.bin: ${r.status}`);
        return r.arrayBuffer();
      }).then(buf => {
        if (new TextDecoder().decode(new Uint8Array(buf, 0, 4)) !== "ROW1") throw new Error("rows.bin: not a rows file");
        const dv = new DataView(buf);
        const n = dv.getUint32(4, true);
        const out = { n, bytes: buf.byteLength };
        let at = 8;
        for (const [name, kind, scale] of D.rowColumns) {
          const col = new Float64Array(n);
          for (let i = 0; i < n; i++) col[i] = (kind === "i2" ? dv.getInt16(at + 2 * i, true) : dv.getUint16(at + 2 * i, true)) / scale;
          out[name] = col;
          at += 2 * n;
        }
        out.moving = new Uint8Array(buf, at, n);
        if (at + n !== buf.byteLength) throw new Error("rows.bin: wrong size");
        return out;
      });
      rowsPromise.catch(() => { rowsPromise = null; });
    }
    return rowsPromise;
  }
  function loadModel() {
    if (!modelPromise) {
      modelPromise = fetch("model.bin").then(r => {
        if (!r.ok) throw new Error(`model.bin: ${r.status}`);
        return r.arrayBuffer();
      }).then(buf => CORE.parseModel(buf));
      modelPromise.catch(() => { modelPromise = null; });
    }
    return modelPromise;
  }
  const runStarts = D.runs.map(r => r.start);
  function runOf(i) { // the run a row of the test belongs to (the runs are in the order of the rows)
    let lo = 0, hi = runStarts.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (runStarts[mid] <= i) lo = mid; else hi = mid - 1; }
    return lo;
  }
  const loadError = err => `לא הצלחתי לטעון את הקובץ (${err.message}). אם העמוד נפתח כקובץ מהמחשב, צריך לפתוח אותו דרך שרת, למשל ב-GitHub Pages.`;

  // ------------------------------------------------------------------------------------------ 3. draw 30 rows
  const rowsTable = $("#rows-table");
  $("#show-extra").addEventListener("change", e => rowsTable.classList.toggle("show-extra", e.target.checked));
  const official = {
    body: $("#rows-body").innerHTML, foot: $("#rows-foot").innerHTML, top: $("#mini-top").textContent,
    status: $("#draw-status").textContent, summary: $("#rows-summary").textContent,
  };
  const drawn = [];
  function visual(lag, said, top) {
    const w = 120, xa = 6 + (w - 12) * Math.min(lag, top) / top, xb = 6 + (w - 12) * Math.min(said, top) / top;
    return `<svg class="mini" viewBox="0 0 ${w} 16" aria-hidden="true"><line class="mini-axis" x1="6" x2="${w - 6}" y1="8" y2="8"/>`
      + `<line class="mini-gap" x1="${Math.min(xa, xb).toFixed(1)}" x2="${Math.max(xa, xb).toFixed(1)}" y1="8" y2="8"/>`
      + `<circle class="mini-was" cx="${xa.toFixed(1)}" cy="8" r="4"/><circle class="mini-said" cx="${xb.toFixed(1)}" cy="8" r="3"/></svg>`;
  }
  function rowHtml(k, R, i, top) {
    const run = D.runs[runOf(i)];
    const lag = R.lag[i], said = R.model[i], diff = said - lag, moving = R.moving[i] === 1, speed = R.speed[i];
    const way = diff > 0.005 ? "אמר יותר" : diff < -0.005 ? "אמר פחות" : "בדיוק";
    const big = Math.abs(diff) > D.wrongBy;
    const tag = big ? ` <span class="tag">${diff > 0 ? "הערכת יתר" : "הערכת חסר"}</span>` : "";
    const shoulder = moving ? `זזה ${speed > 0 ? "↑" : "↓"} <bdi dir="ltr">${Math.abs(speed).toFixed(0)}°/s</bdi>` : "עומדת";
    const cls = big ? ' class="big"' : moving ? ' class="moving"' : "";
    return `<tr${cls}><td class="num">${k}</td><td><bdi dir="ltr">${esc(run.label)}</bdi></td><td class="num">${R.t[i].toFixed(1)}</td><td>${shoulder}</td>`
      + `<td class="num">${deg(lag, 2)}</td><td class="num">${deg(said, 2)}</td>`
      + `<td class="num">${deg(Math.abs(diff), 2)} <span class="way">${way}</span>${tag}</td>`
      + `<td>${big ? '<span class="status" data-state="bad">לא</span>' : '<span class="status" data-state="good">כן</span>'}</td>`
      + `<td class="vis">${visual(lag, said, top)}</td>`
      + `<td class="num extra">${deg(run.mean_pred, 2)}</td><td class="num extra">${deg(R.line[i], 2)}</td></tr>`;
  }
  function drawLiveTicks() {
    const g = $("#hist-live");
    const left = +g.dataset.left, width = +g.dataset.width, topX = +g.dataset.topX, y = +g.dataset.y;
    g.innerHTML = drawn.map((m, j) => {
      const x = (left + width * Math.min(m, topX) / topX).toFixed(1);
      return `<line class="live-tick${j === drawn.length - 1 ? " last" : ""}" x1="${x}" x2="${x}" y1="${y - 7}" y2="${y + 7}"/>`;
    }).join("");
  }
  $("#draw-30").addEventListener("click", async () => {
    const btn = $("#draw-30"), status = $("#draw-status");
    btn.disabled = true;
    status.textContent = "טוען את כל שורות ה-test…";
    try {
      const R = await loadRows();
      const picked = new Set();
      while (picked.size < D.rows) picked.add(Math.floor(Math.random() * R.n));
      const pick = Array.from(picked).sort((a, b) => a - b);
      let top = 0, sumLag = 0, sumSaid = 0, eModel = 0, eBase = 0, eRule = 0, moving = 0, under = 0, over = 0;
      for (const i of pick) {
        const run = D.runs[runOf(i)];
        top = Math.max(top, R.lag[i], R.model[i]);
        sumLag += R.lag[i]; sumSaid += R.model[i];
        eModel += Math.abs(R.model[i] - R.lag[i]); eBase += Math.abs(run.mean_pred - R.lag[i]); eRule += Math.abs(R.line[i] - R.lag[i]);
        moving += R.moving[i];
        under += R.model[i] - R.lag[i] < -D.wrongBy; over += R.model[i] - R.lag[i] > D.wrongBy;
      }
      top = Math.max(0.5, Math.ceil(top * 2) / 2);
      const n = D.rows, mae = eModel / n, right = n - under - over;
      $("#rows-body").innerHTML = pick.map((i, j) => rowHtml(j + 1, R, i, top)).join("");
      $("#rows-foot").innerHTML = `<tr><th scope="row" colspan="4">הממוצע של 30 השורות</th><td class="num">${deg(sumLag / n)}</td>`
        + `<td class="num">${deg(sumSaid / n)}</td><td class="num"><strong>${deg(mae)}</strong> <span class="way">MAE</span></td>`
        + `<td class="num"><strong>${right}</strong> <span class="way">מתוך ${n}</span></td><td class="vis"></td>`
        + `<td class="num extra">${deg(eBase / n)} <span class="way">MAE</span></td><td class="num extra">${deg(eRule / n)} <span class="way">MAE</span></td></tr>`;
      $("#mini-top").textContent = String(top);
      drawn.push(mae);
      drawLiveTicks();
      const lo = Math.min(...drawn), hi = Math.max(...drawn);
      status.textContent = `ההגרלה ה-${drawn.length} שלכם: הטעות הממוצעת של המודל על 30 השורות האלה ${plain(mae, 3)}, ועל כל ה-test ${plain(D.testMae, 3)}.`
        + (drawn.length > 1 ? ` ב-${drawn.length} ההגרלות שלכם עד עכשיו: בין ${lo.toFixed(3)}° ל-${hi.toFixed(3)}° (הקווים הקטנים מתחת לגרף בפרק 4).` : " היא מסומנת בקו קטן מתחת לגרף בפרק 4.");
      $("#rows-summary").textContent = `ב-30 השורות האלה: המודל צדק ב-${right} מתוך ${n}, ${howMany(moving, "שורה אחת של תנועה", "שורות של תנועה")}, `
        + `${howMany(under, "הערכת חסר אחת", "הערכות חסר")} ${and_(howMany(over, "הערכת יתר אחת", "הערכות יתר"))} של יותר מ-${D.wrongBy}°. (בקובץ השורות כל מספר מעוגל לאלפית המעלה.)`;
      $("#back-30").hidden = false;
    } catch (err) {
      status.textContent = loadError(err);
    } finally {
      btn.disabled = false;
    }
  });
  $("#back-30").addEventListener("click", () => {
    $("#rows-body").innerHTML = official.body;
    $("#rows-foot").innerHTML = official.foot;
    $("#mini-top").textContent = official.top;
    $("#draw-status").textContent = official.status;
    $("#rows-summary").textContent = official.summary;
    $("#back-30").hidden = true;
  });

  // ------------------------------------------------------------------------------------------ line charts
  function niceStep(span, n) {
    const raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    for (const m of [1, 2, 2.5, 5, 10]) if (span / (m * mag) <= n) return m * mag;
    return 10 * mag;
  }
  const places = step => (step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3);
  // A chart drawn here is as wide as its place on the page (720 at most), so on a phone it fits without scrolling.
  const plotWidth = svg => Math.max(320, Math.min(720, Math.round(svg.parentElement.clientWidth) || 720));
  // spec: {svg, w, h, l, r, t, b (the y of the x axis), x0, x1, y0, y1, yUnit, xTitle, yCount, series: [{cls, xs, ys,
  // i0, i1, area}], refs: [{y, label}], marks: [{x, label}]}. Returns the spec with its scales, for the crosshair.
  function drawChart(s) {
    const px = s.w - s.l - s.r, py = s.b - s.t;
    const ys = niceStep(Math.max(s.y1 - s.y0, 1e-9), s.yCount || 4);
    const y0 = Math.floor(s.y0 / ys + 1e-9) * ys, y1 = Math.max(Math.ceil(s.y1 / ys - 1e-9) * ys, y0 + ys);
    const X = v => s.l + px * (v - s.x0) / ((s.x1 - s.x0) || 1), Y = v => s.b - py * (v - y0) / (y1 - y0);
    let h = "";
    for (let k = 0, v = y0; v <= y1 + ys * 1e-6; k++, v = y0 + k * ys) {
      h += `<line class="grid" x1="${s.l}" x2="${s.w - s.r}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}"/>`;
      h += `<text class="tick" x="${s.l - 8}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${fix(v, places(ys))}${s.yUnit}</text>`;
    }
    const xs = niceStep(Math.max(s.x1 - s.x0, 1e-9), s.xCount || 6);
    for (let k = Math.ceil(s.x0 / xs - 1e-9), v = k * xs; v <= s.x1 + xs * 1e-6; k++, v = k * xs) {
      h += `<text class="tick" x="${X(v).toFixed(1)}" y="${s.b + 18}" text-anchor="middle">${fix(v, places(xs))}</text>`;
    }
    h += `<line class="axis" x1="${s.l}" x2="${s.w - s.r}" y1="${s.b}" y2="${s.b}"/>`;
    if (s.xTitle) h += `<text class="title" x="${s.l + px / 2}" y="${s.h - 4}" text-anchor="middle" direction="rtl">${esc(s.xTitle)}</text>`;
    for (const ser of s.series) {
      if (!ser.area) continue;
      let up = "", down = "";
      for (let i = ser.i0; i < ser.i1; i++) up += `${i === ser.i0 ? "M" : "L"}${X(ser.xs[i]).toFixed(1)},${Y(ser.area.hi[i]).toFixed(1)} `;
      for (let i = ser.i1 - 1; i >= ser.i0; i--) down += `L${X(ser.xs[i]).toFixed(1)},${Y(ser.area.lo[i]).toFixed(1)} `;
      h += `<path class="area ${ser.cls}" d="${up}${down}Z"/>`;
    }
    for (const ser of s.series) h += `<path class="series ${ser.cls}" d="${linePath(ser, X, Y, px)}"/>`;
    for (const ref of s.refs || []) {
      h += `<line class="ref" x1="${s.l}" x2="${s.w - s.r}" y1="${Y(ref.y).toFixed(1)}" y2="${Y(ref.y).toFixed(1)}"/>`;
      h += `<text class="ref-label" x="${s.w - s.r}" y="${(Y(ref.y) - 6).toFixed(1)}" text-anchor="start" direction="rtl">${esc(ref.label)}</text>`;
    }
    for (const m of s.marks || []) { // a moment to look at: a dashed line across the chart, its label on the roomier side
      if (m.x < s.x0 || m.x > s.x1) continue;
      const x = X(m.x), right = x > s.l + px / 2;
      h += `<line class="ref" x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${s.t}" y2="${s.b}"/>`;
      if (m.label) h += `<text class="ref-label" x="${(right ? x - 6 : x + 6).toFixed(1)}" y="${s.t + 12}" text-anchor="${right ? "start" : "end"}" direction="rtl">${esc(m.label)}</text>`;
    }
    h += `<g class="cross-layer"></g><rect class="overlay" x="${s.l}" y="${s.t}" width="${px}" height="${py}"/>`;
    s.svg.setAttribute("viewBox", `0 0 ${s.w} ${s.h}`);
    s.svg.innerHTML = h;
    return Object.assign(s, { X, Y, px, py });
  }
  function linePath(ser, X, Y, px) { // at most two points a pixel column: the lowest and the highest, in their order
    let d = "";
    if (ser.i1 - ser.i0 <= 2 * px) {
      for (let i = ser.i0; i < ser.i1; i++) d += `${i === ser.i0 ? "M" : "L"}${X(ser.xs[i]).toFixed(1)},${Y(ser.ys[i]).toFixed(1)}`;
      return d;
    }
    let col = null, lo = 0, hi = 0, iLo = 0, iHi = 0;
    const flush = () => {
      const pts = iLo <= iHi ? [[iLo, lo], [iHi, hi]] : [[iHi, hi], [iLo, lo]];
      for (const [i, v] of pts) d += `${d ? "L" : "M"}${X(ser.xs[i]).toFixed(1)},${Y(v).toFixed(1)}`;
    };
    for (let i = ser.i0; i < ser.i1; i++) {
      const c = Math.floor(X(ser.xs[i])), v = ser.ys[i];
      if (c !== col) { if (col !== null) flush(); col = c; lo = hi = v; iLo = iHi = i; }
      else { if (v < lo) { lo = v; iLo = i; } if (v > hi) { hi = v; iHi = i; } }
    }
    if (col !== null) flush();
    return d;
  }
  function nearest(xs, i0, i1, x) {
    let lo = i0, hi = i1 - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (xs[mid] < x) lo = mid + 1; else hi = mid; }
    if (lo > i0 && Math.abs(xs[lo - 1] - x) <= Math.abs(xs[lo] - x)) lo -= 1;
    return lo;
  }
  // A crosshair shared by charts that have the same x: moving on one shows the moment on all, with a tooltip.
  function crosshair(charts, xs, i0, i1, text) {
    const clear = () => { charts.forEach(c => { $(".cross-layer", c.svg).innerHTML = ""; }); hideTip(); };
    const at = (c, e) => {
      const pt = c.svg.createSVGPoint();
      pt.x = e.clientX; pt.y = e.clientY;
      const p = pt.matrixTransform(c.svg.getScreenCTM().inverse());
      const i = nearest(xs, i0, i1, c.x0 + (p.x - c.l) / c.px * (c.x1 - c.x0));
      for (const d of charts) {
        const x = d.X(xs[i]).toFixed(1);
        let h = `<line class="cross" x1="${x}" x2="${x}" y1="${d.t}" y2="${d.b}"/>`;
        for (const ser of d.series) h += `<circle class="cross-dot dot ${ser.cls}" cx="${x}" cy="${d.Y(ser.ys[i]).toFixed(1)}" r="4.5"/>`;
        $(".cross-layer", d.svg).innerHTML = h;
      }
      showTip(text(i), e.clientX, e.clientY);
    };
    for (const c of charts) {
      const ov = $(".overlay", c.svg);
      ov.addEventListener("pointermove", e => at(c, e));
      ov.addEventListener("pointerdown", e => at(c, e));
      ov.addEventListener("pointerleave", clear);
    }
  }

  // ------------------------------------------------------------------------------------------ ב. one run, moment by moment
  const runSel = $("#run-select"), runWin = $("#run-window"), runStart = $("#run-start"), runRule = $("#run-rule");
  let runReady = false, runFocus = null; // runFocus: the moment a link in section 4 points to, {run, t}
  async function renderRun(focusT = null) {
    const stats = $("#run-stats");
    let R;
    try { R = await loadRows(); } catch (err) { stats.textContent = loadError(err); return; }
    runReady = true;
    const run = D.runs[+runSel.value];
    const a = run.start, b = run.start + run.rows;
    const tMin = R.t[a], tMax = R.t[b - 1], win = +runWin.value;
    const windowed = win > 0 && win < tMax - tMin;
    $("#run-start-wrap").hidden = !windowed;
    let t0 = tMin, t1 = tMax;
    if (windowed) {
      if (focusT !== null) runStart.value = String(Math.round(100 * Math.min(1, Math.max(0, (focusT - win / 2 - tMin) / (tMax - tMin - win)))));
      t0 = tMin + (tMax - tMin - win) * (+runStart.value) / 100;
      t1 = t0 + win;
    }
    const i0 = nearest(R.t, a, b, t0), i1 = Math.min(b, nearest(R.t, a, b, t1) + 1);
    let top = 0.5, cLo = Infinity, cHi = -Infinity, eModel = 0, eRule = 0;
    for (let i = i0; i < i1; i++) {
      top = Math.max(top, R.lag[i], R.model[i], runRule.checked ? R.line[i] : 0);
      cLo = Math.min(cLo, R.command[i]); cHi = Math.max(cHi, R.command[i]);
      eModel += Math.abs(R.model[i] - R.lag[i]); eRule += Math.abs(R.line[i] - R.lag[i]);
    }
    // the model's line is wide and under, the measured one fine and over it: where the two agree, both are still seen
    const series = [{ cls: "s-model", xs: R.t, ys: R.model, i0, i1 }];
    if (runRule.checked) series.push({ cls: "s-rule", xs: R.t, ys: R.line, i0, i1 });
    series.push({ cls: "s-measured", xs: R.t, ys: R.lag, i0, i1 });
    $("#fig-run .key.s-rule").parentElement.hidden = !runRule.checked; // the legend names only the lines that are drawn
    const x0 = R.t[i0], x1 = R.t[i1 - 1];
    const focus = runFocus && runFocus.run === +runSel.value ? runFocus.t : null;
    const w = plotWidth($("#run-chart")), xCount = w < 520 ? 4 : 6;
    const lagChart = drawChart({ svg: $("#run-chart"), w, h: 250, l: 56, r: 16, t: 14, b: 222, x0, x1, y0: 0, y1: top, yUnit: "°", yCount: 4, xCount, series,
      marks: focus === null ? [] : [{ x: focus, label: runFocus.label }] });
    const pad = Math.max(2, (cHi - cLo) * 0.08);
    const cmdChart = drawChart({ svg: $("#run-command"), w, h: 156, l: 56, r: 16, t: 10, b: 114, x0, x1, y0: cLo - pad, y1: cHi + pad,
      yUnit: "°", xTitle: "שניות בהרצה", yCount: 3, xCount, series: [{ cls: "s-command", xs: R.t, ys: R.command, i0, i1 }],
      marks: focus === null ? [] : [{ x: focus }] });
    crosshair([lagChart, cmdChart], R.t, i0, i1, i => [
      `שנייה ${R.t[i].toFixed(2)}${R.moving[i] ? `, הכתף זזה ${LRI}${Math.abs(R.speed[i]).toFixed(0)}°/s${PDI}` : ", הכתף עומדת"}`,
      `מה שנמדד: ${plain(R.lag[i])}`, `מה שהמודל אמר: ${plain(R.model[i])}`,
      runRule.checked ? `הכלל הפשוט: ${plain(R.line[i])}` : null, `הפקודה של הכתף: ${plain(R.command[i], 1)}`,
    ].filter(Boolean).join("\n"));
    const n = i1 - i0;
    stats.innerHTML = `<bdi dir="ltr">${esc(run.label)}</bdi>: ${count(run.rows)} שורות, ${run.seconds.toFixed(0)} שניות, קבוצה ${run.fold} (המודל שחזה אותה לא ראה אותה). `
      + `הטעות הממוצעת בכל ההרצה: המודל ${deg(run.mae_model)}, הכלל ${deg(run.mae_line)}, ה-baseline ${deg(run.mae_mean)}.`
      + (n < run.rows ? ` בחלון שעל המסך: המודל ${deg(eModel / n)}, הכלל ${deg(eRule / n)}.` : "");
  }
  [runSel, runWin, runRule].forEach(el => el.addEventListener("change", () => renderRun()));
  runStart.addEventListener("input", () => renderRun());
  $$("a.jump").forEach(a => a.addEventListener("click", () => {
    runSel.value = a.dataset.run;
    runWin.value = "20";
    runFocus = { run: +a.dataset.run, t: +a.dataset.t, label: a.dataset.label || "השורה מפרק 4" };
    renderRun(+a.dataset.t);
  }));

  // ------------------------------------------------------------------------------------------ ג. the model, in the page
  const L = D.live;
  const peakOf = (M, rows) => rows.reduce((best, r) => Math.max(best, predict(M, r)), 0);
  let model = null;
  function renderLive() {
    if (!model) return;
    const start = +$("#p-start").value, end = +$("#p-end").value, speed = +$("#p-speed").value;
    $("#o-start").textContent = `${LRI}${fix(start, 0)}°${PDI}`;
    $("#o-end").textContent = `${LRI}${fix(end, 0)}°${PDI}`;
    $("#o-speed").textContent = `${LRI}${speed}°/s${PDI}`;
    const words = $("#live-words");
    if (start === end) {
      ["t-peak", "t-band", "t-back", "t-slow", "t-fast", "t-safe", "t-time"].forEach(id => { $(`#${id}`).textContent = "—"; });
      words.textContent = "זווית ההתחלה וזווית הסיום זהות, ולכן אין תנועה לחזות.";
      ["#live-chart", "#live-command", "#advisor-chart"].forEach(id => { $(id).innerHTML = ""; });
      $("#live-vector tbody").innerHTML = "";
      return;
    }
    const rows = planInputs(start, end, speed);
    const lag = rows.map(r => predict(model, r));
    const bands = lag.map(band);
    let peak = 0;
    lag.forEach((v, i) => { if (v > lag[peak]) peak = i; });
    const back = peakOf(model, planInputs(end, start, speed)), slower = peakOf(model, planInputs(start, end, speed / 2));
    $("#t-peak").textContent = `${lag[peak].toFixed(1)}°`;
    $("#t-band").textContent = `${LRI}${bands[peak][0].toFixed(1)}°–${bands[peak][1].toFixed(1)}°${PDI}`;
    $("#t-back").textContent = `${back.toFixed(1)}°`;
    $("#t-slow").textContent = `${slower.toFixed(1)}°`;
    const sh = L.shoulder, cmd = rows.map(r => r[sh]), spd = rows.map(r => r[L.joints.length + sh]);
    let lifts = 0, moves = 0;
    cmd.forEach((c, i) => { if (Math.abs(spd[i]) >= 1) { moves++; lifts += (c < L.upright && spd[i] > 0) || (c >= L.upright && spd[i] < 0); } });
    const [status, bad] = familiarity(rows);
    const uniq = [...new Set(bad.map(f => L.names[L.features.indexOf(f)]))]; // two names and a count, not a list of nine
    const names = uniq.length > 3 ? `${uniq.slice(0, 2).join(", ")} ועוד ${uniq.length - 2} קלטים`
      : uniq.length > 1 ? `${uniq.slice(0, -1).join(", ")} ו${uniq[uniq.length - 1]}` : uniq.join("");
    const seen = document.createElement("span"); // how well the model knows inputs like these: an icon and words
    seen.className = "status";
    seen.dataset.state = status === "familiar" ? "good" : status === "rare" ? "warn" : "bad";
    seen.textContent = status === "familiar" ? "כל הקלטים בטווח הרגיל של מה שהמודל ראה באימון."
      : status === "rare" ? `${names}: ערכים כאלה נדירים באימון (פחות ממחזור אחד מכל 200), והחיזוי פחות אמין.`
        : `${names}: מחוץ לכל מה שהמודל ראה באימון. כאן החיזוי הוא ניחוש, לא ידע.`;
    words.replaceChildren(`משך התנועה: ${(Math.abs(end - start) / speed + 0.2).toFixed(1)} שניות. `
      + (lifts / Math.max(moves, 1) > 0.5 ? "התנועה מרימה את הזרוע העליונה לכיוון זקוף, נגד הכובד, ולכן בכיוון ההפוך הפיגור הצפוי קטן יותר. "
        : "התנועה מורידה את הזרוע העליונה, עם הכובד, ולכן בכיוון ההפוך הפיגור הצפוי גדול יותר. "), seen,
      speed > L.fewAbove ? ` רק ${pct(L.few)} מהתנועות של הכתף בנתונים היו מהירות מ-${L.fewAbove}° בשנייה, ואף אחת לא מהירה מ-${L.topSpeed.toFixed(0)}°.` : "");
    const ts = rows.map((_, i) => i * L.cycle), n = rows.length;
    const lo = bands.map(b => b[0]), hi = bands.map(b => b[1]);
    const w = plotWidth($("#live-chart")), xCount = w < 520 ? 4 : 6;
    const lagChart = drawChart({ svg: $("#live-chart"), w, h: 240, l: 56, r: 16, t: 14, b: 214, x0: 0, x1: ts[n - 1],
      y0: 0, y1: Math.max(0.5, ...hi), yUnit: "°", yCount: 4, xCount, series: [{ cls: "s-model", xs: ts, ys: lag, i0: 0, i1: n, area: { lo, hi } }] });
    const cLo = Math.min(start, end), cHi = Math.max(start, end), pad = Math.max(2, (cHi - cLo) * 0.1);
    const cmdChart = drawChart({ svg: $("#live-command"), w, h: 138, l: 56, r: 16, t: 10, b: 96, x0: 0, x1: ts[n - 1],
      y0: cLo - pad, y1: cHi + pad, yUnit: "°", xTitle: "שניות (התנועה מתחילה אחרי שנייה אחת)", yCount: 3, xCount,
      series: [{ cls: "s-command", xs: ts, ys: cmd, i0: 0, i1: n }] });
    crosshair([lagChart, cmdChart], ts, 0, n, i => [`שנייה ${ts[i].toFixed(2)}`, `הפיגור הצפוי: ${plain(lag[i])}`,
      `הטווח: ${plain(lo[i])} עד ${plain(hi[i])}`, `הפקודה של הכתף: ${plain(cmd[i], 1)}`].join("\n"));
    const leaves = [];
    const out = predict(model, rows[peak], leaves);
    const leafSum = leaves.reduce((s, v) => s + v, 0);
    $("#live-vector tbody").innerHTML = L.features.map((f, j) => `<tr><td>${esc(L.names[j])}</td><td><code dir="ltr">${f}</code></td><td class="num">${fix(rows[peak][j], 3)}</td></tr>`).join("")
      + `<tr class="total"><th scope="row">המספר שיצא: הפיגור הצפוי</th><td><bdi dir="ltr">${model.start.toFixed(4)} + (${fix(leafSum, 4)})</bdi>: נקודת ההתחלה ועוד ${model.trees} העלים, אחד מכל עץ</td><td class="num"><strong>${fix(out, 4)}°</strong></td></tr>`;
    renderAdvisor(start, end);
  }
  let curve = null, curveKey = "";
  function renderAdvisor(start, end) {
    if (!model || start === end) return;
    const key = `${start},${end}`;
    if (key !== curveKey) {
      curve = [];
      for (let speed = 2; speed <= 60; speed += 2) {
        const lag = planInputs(start, end, speed).map(r => predict(model, r));
        curve.push({ speed, lag: Math.max(...lag), high: Math.max(...lag.map(v => band(v)[1])) });
      }
      curveKey = key;
    }
    const limit = +$("#p-limit").value;
    $("#o-limit").textContent = `${limit.toFixed(2)}°`;
    const under = k => { let last = null; for (const c of curve) { if (c[k] <= limit) last = c.speed; else break; } return last; };
    const fast = under("lag"), safe = under("high");
    $("#t-fast").textContent = fast === null ? "אין כזו" : `${LRI}${fast}°/s${PDI}`;
    $("#t-safe").textContent = safe === null ? "אין כזו" : `${LRI}${safe}°/s${PDI}`;
    $("#t-time").textContent = fast === null ? "—" : `${(Math.abs(end - start) / fast + 0.2).toFixed(1)} שניות`;
    const xs = curve.map(c => c.speed), n = curve.length;
    const w = plotWidth($("#advisor-chart"));
    const chart = drawChart({ svg: $("#advisor-chart"), w, h: 238, l: 56, r: 16, t: 14, b: 196, x0: 2, x1: 60,
      y0: 0, y1: Math.max(limit, ...curve.map(c => c.high)), yUnit: "°", xTitle: "מהירות הפקודה, מעלות בשנייה", yCount: 4, xCount: w < 520 ? 4 : 6,
      series: [{ cls: "s-base", xs, ys: curve.map(c => c.high), i0: 0, i1: n }, { cls: "s-model", xs, ys: curve.map(c => c.lag), i0: 0, i1: n }],
      refs: [{ y: limit, label: `הסף: ${limit.toFixed(2)}°` }] });
    crosshair([chart], xs, 0, n, i => `${LRI}${xs[i]}°/s${PDI}: הפיגור הגדול ביותר ${plain(curve[i].lag)}, הקצה העליון של הטווח ${plain(curve[i].high)}`);
  }
  const setState = (el, kind, text) => { el.dataset.state = kind; el.textContent = text; };
  async function initLive() {
    const line = $("#live-check");
    setState(line, "wait", "טוען את המודל…");
    try {
      const t0 = performance.now();
      model = await loadModel();
      const ms = performance.now() - t0;
      let same = 0, worst = 0;
      L.check.inputs.forEach((row, i) => {
        const p = predict(model, row);
        if (p === L.check.lag[i]) same++;
        worst = Math.max(worst, Math.abs(p - L.check.lag[i]));
      });
      const ok = same === L.check.inputs.length;
      setState(line, ok ? "good" : "warn", `המודל נטען (${Math.round(model.bytes / 1000)} KB, ${model.trees} עצים, ${count(model.nodes)} צמתים, ${ms.toFixed(0)} ms). `
        + `בדיקה עצמית: ${same} מתוך ${L.check.inputs.length} החיזויים זהים עד הספרה האחרונה לחיזויים ש-Python שמר כשאימן את המודל`
        + (ok ? "." : ` (ההפרש הגדול ביותר ${worst.toExponential(2)}°).`));
      renderLive();
    } catch (err) {
      setState(line, "warn", loadError(err));
    }
  }
  ["#p-start", "#p-end", "#p-speed"].forEach(id => $(id).addEventListener("input", renderLive));
  $("#p-limit").addEventListener("input", () => renderAdvisor(+$("#p-start").value, +$("#p-end").value));

  let widthNow = innerWidth, redraw = 0;
  addEventListener("resize", () => {
    if (innerWidth === widthNow) return; // a phone's address bar changes the height only
    widthNow = innerWidth;
    clearTimeout(redraw);
    redraw = setTimeout(() => { if (runReady) renderRun(); renderLive(); }, 150);
  });

  // ------------------------------------------------------------------------------------------ load when near
  const near = new IntersectionObserver(entries => {
    for (const en of entries) {
      if (!en.isIntersecting) continue;
      near.unobserve(en.target);
      if (en.target.id === "run" && !runReady) renderRun();
      if (en.target.id === "live" && !model) initLive();
    }
  }, { rootMargin: "400px 0px" });
  near.observe($("#run"));
  near.observe($("#live"));
})();
