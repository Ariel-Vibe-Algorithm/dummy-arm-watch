// A picture of the dashboard for the README: docs/m2/dashboard.png, with headless Chrome.
//
//   streamlit run app.py          (in another terminal: the dashboard must be running)
//   node scripts/dashboard_shot.mjs [url] [height] [tab] [out]
//
// url defaults to http://localhost:8501 (streamlit's own port); height is the picture's height in pixels (1500).
// tab: a word of the tab to open first, e.g. M3; out: where to save, from the repo root. The picture of M3:
//   node scripts/dashboard_shot.mjs http://localhost:8501 1900 M3 docs/m3/model_tab.png
// Needs Google Chrome in /Applications and Node 22 or newer (its built-in WebSocket). No libraries.
// The page is shown in the light theme, 1440 pixels wide, with the sidebar open, as on a laptop.
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const url = process.argv[2] || "http://localhost:8501";
const height = Number(process.argv[3] || 1500);
const tab = process.argv[4] || "";
const out = join(root, process.argv[5] || join("docs", "m2", "dashboard.png"));
// ready: the four metrics of the first row and at least two drawn charts
const ready = "document.querySelectorAll('[data-testid=\"stMetric\"]').length >= 7 && document.querySelectorAll('canvas, svg.marks').length >= 2";

const profile = mkdtempSync(join(tmpdir(), "dashboard-shot-"));
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run", `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`, `--window-size=1440,${height}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
try {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    await sleep(300);
    try { target = (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find((t) => t.type === "page"); } catch {}
  }
  if (!target) throw new Error("Chrome did not start");
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0;
  const waiting = new Map();
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && waiting.has(d.id)) { waiting.get(d.id)(d); waiting.delete(d.id); } };
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; waiting.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  await send("Page.enable");
  await send("Runtime.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1440, height, deviceScaleFactor: 1, mobile: false });
  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
  await send("Page.navigate", { url });
  let ok = false;
  for (let i = 0; i < 60 && !ok; i++) {
    await sleep(1000);
    const r = await send("Runtime.evaluate", { expression: `(() => { try { return !!(${ready}); } catch (e) { return false; } })()`, returnByValue: true });
    ok = r.result?.result?.value === true;
  }
  if (!ok) throw new Error(`the dashboard at ${url} did not show its numbers and charts in a minute: is it running?`);
  if (tab) {
    const click = `(() => { const t = [...document.querySelectorAll('[role="tab"]')].find((e) => e.innerText.includes(${JSON.stringify(tab)})); if (t) t.click(); return !!t; })()`;
    const r = await send("Runtime.evaluate", { expression: click, returnByValue: true });
    if (r.result?.result?.value !== true) throw new Error(`no tab with "${tab}" in its name`);
    await sleep(4000); // the tab draws its charts a moment after it opens
  }
  await sleep(2500); // the charts draw a moment after they appear
  const shot = await send("Page.captureScreenshot", { format: "png" });
  if (!shot.result?.data) throw new Error("Chrome did not return a picture");
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, Buffer.from(shot.result.data, "base64"));
  console.log("wrote", out);
  ws.close();
} finally {
  chrome.kill();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
}
