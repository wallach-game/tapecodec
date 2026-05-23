"""Web control UI — FastAPI app + single-page HTML frontend.

Run with:
    tapecodec web --port 8765

Then open http://localhost:8765 in a browser.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import asyncio

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from tapecodec import calibration, framing, io_wav, sync


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>tapecodec</title>
<style>
  body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
         max-width: 760px; margin: 2em auto; padding: 0 1em;
         background: #1a1a1a; color: #ddd; }
  h1 { color: #fff; border-bottom: 2px solid #555; padding-bottom: .3em; }
  h2 { color: #6cf; margin-top: 2em; }
  section { background: #222; border: 1px solid #444; padding: 1em; margin: 1em 0;
            border-radius: 6px; }
  label { display: block; margin: .5em 0 .2em; color: #aaa; font-size: 0.9em; }
  input, select, button { font: inherit; background: #2a2a2a; color: #ddd;
                          border: 1px solid #555; padding: .4em .6em; border-radius: 3px; }
  input[type=file] { width: 100%; }
  button { background: #355; color: #fff; cursor: pointer; font-weight: bold; }
  button:hover { background: #588; }
  button:disabled { background: #333; color: #666; cursor: not-allowed; }
  pre { background: #111; padding: .8em; border-radius: 4px; overflow-x: auto;
        font-size: 0.88em; color: #afa; white-space: pre-wrap; }
  .row { display: flex; gap: 1em; flex-wrap: wrap; align-items: end; }
  .row > * { flex: 1; min-width: 120px; }
  .ok { color: #6f6; }
  .err { color: #f66; }
  .muted { color: #888; font-size: 0.85em; }
  .meter-row { display: flex; align-items: center; gap: .5em; margin: .25em 0; }
  .meter-label { width: 1.2em; color: #aaa; font-weight: bold; }
  .meter { position: relative; flex: 1; height: 18px; background: #0a0a0a;
           border: 1px solid #444; border-radius: 2px; overflow: hidden; }
  .meter-fill { position: absolute; left: 0; top: 0; bottom: 0; width: 0%;
                background: linear-gradient(90deg, #2c6 0%, #2c6 60%, #cc6 75%, #c33 90%, #c33 100%);
                transition: width 30ms linear; }
  .meter-peak { position: absolute; top: 0; bottom: 0; width: 2px; background: #fff;
                left: 0%; transition: left 30ms linear; opacity: .8; }
  .meter-val { width: 5em; text-align: right; font-size: 0.85em; color: #aaa; }
  #wf-canvas { display: block; width: 100%; height: 140px;
               background: #0a0a0a; border: 1px solid #444; border-radius: 3px;
               cursor: crosshair; }
  .player-controls { display: flex; gap: .4em; flex-wrap: wrap; align-items: center;
                     margin-top: .5em; }
  .player-controls button { padding: .35em .7em; }
  .player-controls .time { color: #aaa; font-variant-numeric: tabular-nums;
                            margin-left: auto; }
  #wf-audio { width: 100%; margin-top: .5em; }
  .dropzone { border: 2px dashed #555; border-radius: 6px; padding: 1em;
              text-align: center; transition: background 0.15s, border-color 0.15s; }
  .dropzone.over { background: #2a3a3a; border-color: #6cf; }
  .estimate { padding: .5em .8em; background: #1a2222; border-left: 3px solid #6cf;
              border-radius: 3px; margin: .8em 0; }
  .estimate.warn { border-left-color: #fc6; color: #fc6; }
  .side-card { background: #1a1a1a; border: 1px solid #444; border-radius: 4px;
               padding: .6em; margin: .4em 0; display: flex; gap: .6em; align-items: center; }
  .side-card canvas { width: 200px; height: 36px; background: #000; border-radius: 2px; }
  .side-card .meta { flex: 1; font-size: 0.88em; }
  .side-card .actions button { padding: .3em .6em; margin-left: .3em; }
  .side-card .label { color: #6cf; font-weight: bold; }
  progress { width: 100%; height: 12px; }
</style>
</head>
<body>
<h1>tapecodec</h1>
<p class="muted">Encode/decode files to cassette-tape audio. All work happens server-side.</p>

<section>
  <h2>Interactive recorder</h2>
  <p class="muted">Capture from the soundcard (line-in from the tape deck). Live waveform grows as it records. Stop to download the WAV or load it straight into the player above.</p>
  <div class="row">
    <div>
      <label>Input device</label>
      <select id="rec-device"><option value="">default input</option></select>
    </div>
    <div>
      <label>Sample rate</label>
      <select id="rec-sr"><option>48000</option><option>96000</option><option>44100</option></select>
    </div>
    <div>
      <label>Channels</label>
      <select id="rec-ch"><option value="2">stereo</option><option value="1">mono</option></select>
    </div>
  </div>
  <canvas id="rec-canvas" width="1400" height="100" style="display:block;width:100%;height:100px;background:#0a0a0a;border:1px solid #444;border-radius:3px;margin-top:.5em;"></canvas>
  <div class="player-controls">
    <button id="rec-start">● record</button>
    <button id="rec-stop" disabled>■ stop</button>
    <button id="rec-load" disabled>↑ load into player</button>
    <button id="rec-save" disabled>💾 download</button>
    <span class="time" id="rec-time">0:00</span>
  </div>
  <pre id="rec-status" class="muted" style="margin-top:.5em;">idle</pre>
</section>

<section>
  <h2>WAV player — waveform, seek, skip</h2>
  <p class="muted">Load a captured/encoded WAV. Click the waveform to seek. Use skip buttons or jump between sync chirps (yellow ticks).</p>
  <input type="file" id="wf-file" accept="audio/wav,.wav">
  <canvas id="wf-canvas" width="1400" height="140"></canvas>
  <audio id="wf-audio" controls></audio>
  <div class="player-controls">
    <button id="wf-back-5">« 5 s</button>
    <button id="wf-back-frame">« frame (0.5 s)</button>
    <button id="wf-prev-chirp">« prev chirp</button>
    <button id="wf-next-chirp">next chirp »</button>
    <button id="wf-fwd-frame">frame (0.5 s) »</button>
    <button id="wf-fwd-5">5 s »</button>
    <span class="time" id="wf-time">0:00 / 0:00</span>
  </div>
  <pre id="wf-status" class="muted" style="margin-top:.5em;">no file loaded</pre>
</section>

<section>
  <h2>Soundcard input meters</h2>
  <p class="muted">Live peak + RMS from the default input. Use to set deck record/playback level. Connect to start, disconnect to stop.</p>
  <div class="row" style="align-items: stretch;">
    <div style="flex:0 0 auto;">
      <button id="vu-btn">Start meters</button>
      <select id="vu-device" style="margin-top:.4em;width:100%;"></select>
    </div>
    <div style="flex:1;">
      <div class="meter-row"><span class="meter-label">L</span><div class="meter"><div class="meter-fill" id="vu-l-fill"></div><div class="meter-peak" id="vu-l-peak"></div></div><span class="meter-val" id="vu-l-val">—</span></div>
      <div class="meter-row"><span class="meter-label">R</span><div class="meter"><div class="meter-fill" id="vu-r-fill"></div><div class="meter-peak" id="vu-r-peak"></div></div><span class="meter-val" id="vu-r-val">—</span></div>
      <div class="muted" style="margin-top:.3em;">
        target: peaks around <span style="color:#fc6;">−6 dBFS</span> for data mode, never red.
      </div>
    </div>
  </div>
  <pre id="vu-status" class="muted" style="margin-top:.5em;">not running</pre>
</section>

<section>
  <h2>Encode</h2>
  <div id="enc-drop" class="dropzone">
    <p style="margin:0;">Drop a file here, or:</p>
    <input type="file" id="enc-file">
    <div id="enc-fileinfo" class="muted" style="margin-top:.4em;">no file</div>
  </div>
  <div class="row">
    <div>
      <label>Mode</label>
      <select id="enc-mode">
        <option value="robust">QPSK (recommended for tape)</option>
        <option value="dense">16-QAM (denser; needs clean signal)</option>
      </select>
    </div>
    <div>
      <label>Minutes per tape side</label>
      <input type="number" id="enc-side-min" value="45" step="0.5" min="0.5">
    </div>
    <div>
      <label>Compression</label>
      <select id="enc-compress"><option value="yes">zstd</option><option value="no">none</option></select>
    </div>
  </div>
  <div id="enc-preview" class="estimate muted">choose a file to see capacity estimate</div>
  <p><button id="enc-go" disabled>Encode</button>
     <button id="enc-zip" disabled style="margin-left:.4em;">download all as .zip</button></p>
  <div id="enc-results"></div>
  <pre id="enc-out" class="muted">ready.</pre>
</section>

<section>
  <h2>Decode</h2>
  <form id="dec" enctype="multipart/form-data">
    <label>Tape-side WAV file(s) — select all sides at once</label>
    <input type="file" name="files" multiple accept="audio/wav,.wav" required>
    <p><button type="submit">Decode → download recovered file</button></p>
  </form>
  <pre id="dec-out" class="muted">ready.</pre>
</section>

<section>
  <h2>Inspect</h2>
  <form id="ins" enctype="multipart/form-data">
    <label>WAV file</label>
    <input type="file" name="file" accept="audio/wav,.wav" required>
    <p><button type="submit">Inspect</button></p>
  </form>
  <pre id="ins-out" class="muted">ready.</pre>
</section>

<section>
  <h2>Calibration tone</h2>
  <p class="muted">15 s @ 1 kHz -3 dBFS, then 15 s log sweep 100 Hz → 12 kHz.</p>
  <p><button id="cal-btn">Download calibration WAV</button></p>
</section>

<section>
  <h2>Loopback self-test</h2>
  <p class="muted">Server records its own line-in while playing line-out. Needs a cable between them. Requires the server to have audio devices (usually only works when running locally).</p>
  <div class="row">
    <div>
      <label>Test size (bytes)</label>
      <input type="number" id="lb-size" value="4096" min="256" max="65536">
    </div>
    <div>
      <label>Mode</label>
      <select id="lb-mode"><option value="robust">QPSK</option><option value="dense">16-QAM</option></select>
    </div>
  </div>
  <p><button id="lb-btn">Run loopback test</button></p>
  <pre id="lb-out" class="muted">ready.</pre>
</section>

<script>
const $ = id => document.getElementById(id);
async function post(url, formData, outEl) {
  outEl.textContent = "working...";
  outEl.className = "muted";
  try {
    const r = await fetch(url, { method: "POST", body: formData });
    if (!r.ok) {
      const t = await r.text();
      outEl.textContent = "ERROR " + r.status + ": " + t;
      outEl.className = "err";
      return null;
    }
    return r;
  } catch (e) {
    outEl.textContent = "ERROR: " + e.message;
    outEl.className = "err";
    return null;
  }
}
async function download(r, filename) {
  const blob = await r.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}
// --- Interactive encode ---
let encFile = null;
let encSession = null;   // server-issued id for fetching per-side WAVs

function fmtBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024*1024) return `${(n/1024).toFixed(1)} KB`;
  return `${(n/1024/1024).toFixed(2)} MB`;
}

function updateEncPreview() {
  if (!encFile) {
    $("enc-preview").textContent = "choose a file to see capacity estimate";
    $("enc-preview").className = "estimate muted";
    $("enc-go").disabled = true;
    return;
  }
  const mode = $("enc-mode").value;
  const sideMin = parseFloat($("enc-side-min").value) || 45;
  const compress = $("enc-compress").value === "yes";
  // Rough capacity: per channel-side. Numbers tuned to actual output (QPSK ≈ 2.1 KB/s, 16-QAM ≈ 4.2 KB/s payload).
  const bytesPerSecPerChannel = mode === "robust" ? 2100 : 4200;
  const overheadSec = 3.5;  // leader+chirp+header+trailer
  const bytesPerChannelSide = Math.max(0, Math.floor((sideMin * 60 - overheadSec) * bytesPerSecPerChannel));
  // Compression: rough 0.6× on average, 1.0× on already-compressed binaries
  const compRatio = compress ? 0.6 : 1.0;
  const effectiveBytes = encFile.size * compRatio;
  const channelSides = Math.max(1, Math.ceil(effectiveBytes / bytesPerChannelSide));
  const physicalSides = Math.ceil(channelSides / 2);
  const physicalTapes = Math.ceil(physicalSides / 2);  // C-90 has 2 physical sides
  $("enc-preview").innerHTML =
    `Input: <b>${fmtBytes(encFile.size)}</b>` +
    (compress ? ` (≈${fmtBytes(effectiveBytes)} after zstd)` : "") +
    `<br>Mode: <b>${mode === "robust" ? "QPSK" : "16-QAM"}</b>, ` +
    `${sideMin} min/side` +
    `<br>Needs <b>${channelSides}</b> channel-side(s) → ` +
    `<b>${physicalSides}</b> stereo WAV(s) → ` +
    `<b>${physicalTapes}</b> physical C-90 tape(s)`;
  $("enc-preview").className = "estimate" + (physicalTapes > 1 ? " warn" : "");
  $("enc-go").disabled = false;
}

function handleEncFile(file) {
  encFile = file;
  $("enc-fileinfo").innerHTML = `<b>${file.name}</b> — ${fmtBytes(file.size)}` +
                                 (file.type ? ` (${file.type})` : "");
  updateEncPreview();
}

$("enc-file").onchange = e => {
  if (e.target.files.length) handleEncFile(e.target.files[0]);
};
const dz = $("enc-drop");
["dragenter","dragover"].forEach(ev =>
  dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("over"); }));
["dragleave","drop"].forEach(ev =>
  dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("over"); }));
dz.addEventListener("drop", e => {
  if (e.dataTransfer.files.length) handleEncFile(e.dataTransfer.files[0]);
});
$("enc-mode").onchange = updateEncPreview;
$("enc-side-min").oninput = updateEncPreview;
$("enc-compress").onchange = updateEncPreview;

async function drawTinyWaveform(canvas, sampleUrl) {
  try {
    const r = await fetch(sampleUrl);
    const buf = await r.arrayBuffer();
    const ac = new (window.AudioContext || window.webkitAudioContext)();
    const audio = await ac.decodeAudioData(buf);
    const w = canvas.width = canvas.offsetWidth || 200;
    const h = canvas.height = canvas.offsetHeight || 36;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#000"; ctx.fillRect(0,0,w,h);
    const data = audio.getChannelData(0);
    const step = data.length / w;
    ctx.fillStyle = "#6cf";
    const mid = h / 2;
    for (let x = 0; x < w; x++) {
      let m = 0;
      const a = Math.floor(x*step), b = Math.floor((x+1)*step);
      for (let i = a; i < b; i++) if (Math.abs(data[i]) > m) m = Math.abs(data[i]);
      const v = m * mid;
      ctx.fillRect(x, mid - v, 1, v * 2);
    }
  } catch (e) { /* fail silently — preview is cosmetic */ }
}

$("enc-go").onclick = async () => {
  if (!encFile) return;
  $("enc-go").disabled = true;
  $("enc-out").textContent = "encoding…";
  $("enc-out").className = "muted";
  $("enc-results").innerHTML = "";
  $("enc-zip").disabled = true;
  encSession = null;

  const fd = new FormData();
  fd.append("file", encFile);
  fd.append("mode", $("enc-mode").value);
  fd.append("side_minutes", $("enc-side-min").value);
  fd.append("compress", $("enc-compress").value);
  let r;
  try {
    r = await fetch("/api/encode/start", { method: "POST", body: fd });
  } catch (e) {
    $("enc-out").textContent = "ERROR: " + e.message;
    $("enc-out").className = "err";
    $("enc-go").disabled = false;
    return;
  }
  if (!r.ok) {
    $("enc-out").textContent = "ERROR: " + (await r.text());
    $("enc-out").className = "err";
    $("enc-go").disabled = false;
    return;
  }
  const result = await r.json();
  encSession = result.session;
  $("enc-out").textContent =
    `encoded ${result.input_size.toLocaleString()} bytes (sha ${result.sha256.slice(0,12)}…) → ` +
    `${result.sides.length} WAV(s)`;
  $("enc-out").className = "ok";
  $("enc-zip").disabled = false;

  for (const side of result.sides) {
    const card = document.createElement("div");
    card.className = "side-card";
    const wavUrl = `/api/encode/wav/${encSession}/${side.index}`;
    card.innerHTML = `
      <canvas></canvas>
      <div class="meta">
        <div><span class="label">side ${side.index}/${result.sides.length}</span> · ${fmtTime(side.duration)} · ${fmtBytes(side.size_bytes)}</div>
        <div class="muted">channel-sides ${side.channel_sides.join(",")}</div>
      </div>
      <div class="actions">
        <button data-act="load">↑ player</button>
        <button data-act="download">💾 download</button>
      </div>`;
    $("enc-results").appendChild(card);
    drawTinyWaveform(card.querySelector("canvas"), wavUrl);
    card.querySelector('[data-act="download"]').onclick = async () => {
      const rr = await fetch(wavUrl);
      const blob = await rr.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = side.filename;
      a.click();
      URL.revokeObjectURL(a.href);
    };
    card.querySelector('[data-act="load"]').onclick = async (ev) => {
      const btn = ev.currentTarget;
      const origLabel = btn.textContent;
      btn.textContent = "loading…"; btn.disabled = true;
      try {
        const rr = await fetch(wavUrl);
        if (!rr.ok) throw new Error("fetch failed: " + rr.status);
        const blob = await rr.blob();
        const f = new File([blob], side.filename, { type: "audio/wav" });
        // Attach audio source and scroll IMMEDIATELY so playback can begin.
        attachAudio(f);
        $("wf-canvas").scrollIntoView({ behavior: "smooth", block: "center" });
        $("wf-status").textContent = `loaded ${side.filename} — ${fmtTime(side.duration)}`;
        $("wf-status").className = "ok";
        // Fire-and-forget play; don't await (the promise can hang waiting for buffer).
        wfAudio.play().catch(e => {
          $("wf-status").textContent = `loaded — press ▶ to play (autoplay: ${e.name})`;
        });
        // Decode waveform + look for chirps in the background (slower, doesn't block).
        loadWavFile(f).catch(e => console.error("loadWavFile:", e));
      } catch (e) {
        alert("load failed: " + e.message);
      } finally {
        btn.textContent = origLabel; btn.disabled = false;
      }
    };
  }
  $("enc-go").disabled = false;
};

$("enc-zip").onclick = async () => {
  if (!encSession) return;
  const r = await fetch(`/api/encode/zip/${encSession}`);
  const blob = await r.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "tapecodec_encoded.zip";
  a.click();
  URL.revokeObjectURL(a.href);
};
$("dec").onsubmit = async e => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const r = await post("/api/decode", fd, $("dec-out"));
  if (!r) return;
  const summary = r.headers.get("X-Tapecodec-Summary") || "";
  $("dec-out").textContent = summary;
  $("dec-out").className = "ok";
  const filename = r.headers.get("X-Tapecodec-Filename") || "recovered.bin";
  await download(r, filename);
};
$("ins").onsubmit = async e => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const r = await post("/api/inspect", fd, $("ins-out"));
  if (!r) return;
  $("ins-out").textContent = await r.text();
  $("ins-out").className = "ok";
};
$("cal-btn").onclick = async () => {
  const r = await fetch("/api/calibrate");
  await download(r, "tapecodec_calibration.wav");
};
// --- Interactive WAV player ---
const wfCanvas = $("wf-canvas");
const wfCtx = wfCanvas.getContext("2d");
const wfAudio = $("wf-audio");
let wfPeaks = null;       // Float32Array of length wfCanvas.width with max-abs per pixel
let wfDuration = 0;
let wfChirps = [];        // seconds
let wfCurrentBlob = null;

function fmtTime(s) {
  if (!isFinite(s)) return "—";
  const m = Math.floor(s / 60), ss = Math.floor(s % 60), cs = Math.floor((s*100) % 100);
  return `${m}:${String(ss).padStart(2,"0")}.${String(cs).padStart(2,"0")}`;
}
function drawWaveform() {
  const w = wfCanvas.width, h = wfCanvas.height;
  wfCtx.fillStyle = "#0a0a0a"; wfCtx.fillRect(0, 0, w, h);
  if (!wfPeaks) return;
  // Waveform
  wfCtx.fillStyle = "#388";
  const mid = h / 2;
  for (let x = 0; x < w; x++) {
    const v = wfPeaks[x] * (h * 0.45);
    wfCtx.fillRect(x, mid - v, 1, v * 2);
  }
  // Center line
  wfCtx.fillStyle = "#333"; wfCtx.fillRect(0, mid, w, 1);
  // Chirp markers
  if (wfDuration > 0) {
    wfCtx.fillStyle = "rgba(255, 220, 80, 0.6)";
    for (const t of wfChirps) {
      const x = Math.round(t / wfDuration * w);
      wfCtx.fillRect(x, 0, 1, h);
    }
  }
  // Playhead
  if (wfDuration > 0) {
    const x = Math.round(wfAudio.currentTime / wfDuration * w);
    wfCtx.fillStyle = "#fff"; wfCtx.fillRect(x, 0, 2, h);
  }
}
function attachAudio(file) {
  // Set the player's audio source immediately so playback can start before
  // we've done the slower waveform/chirp work.
  wfCurrentBlob = file;
  if (wfAudio.src && wfAudio.src.startsWith("blob:")) URL.revokeObjectURL(wfAudio.src);
  wfAudio.src = URL.createObjectURL(file);
}

async function loadWavFile(file) {
  // Quick sanity check before bothering the audio decoder.
  const looksAudio = /\.(wav|wave|aiff?|flac|mp3|m4a|ogg)$/i.test(file.name)
                     || (file.type && file.type.startsWith("audio/"));
  if (!looksAudio) {
    $("wf-status").innerHTML =
      `<span style="color:#f88">"${file.name}" is not an audio file.</span><br>` +
      `<span class="muted">The player is for WAVs you've already encoded or captured. ` +
      `If you want to put this file <em>onto</em> tape, use the <b>Encode</b> section below.</span>`;
    $("wf-status").className = "";
    return;
  }
  $("wf-status").textContent = "decoding...";
  $("wf-status").className = "muted";
  attachAudio(file);
  const arrayBuf = await file.arrayBuffer();
  const ac = new (window.AudioContext || window.webkitAudioContext)();
  let audioBuf;
  try {
    audioBuf = await ac.decodeAudioData(arrayBuf.slice(0));
  } catch (e) {
    $("wf-status").textContent =
      "ERROR: browser couldn't decode this audio (" + e.message + ") — needs a real WAV/FLAC/etc.";
    $("wf-status").className = "err";
    return;
  }
  wfDuration = audioBuf.duration;
  // Mix to mono for waveform
  const n = audioBuf.length;
  const ch0 = audioBuf.getChannelData(0);
  const ch1 = audioBuf.numberOfChannels > 1 ? audioBuf.getChannelData(1) : null;
  // Downsample to canvas width (max-abs per bucket)
  const w = wfCanvas.width;
  wfPeaks = new Float32Array(w);
  const samplesPerPixel = n / w;
  for (let x = 0; x < w; x++) {
    const start = Math.floor(x * samplesPerPixel);
    const end = Math.min(n, Math.floor((x + 1) * samplesPerPixel));
    let m = 0;
    for (let i = start; i < end; i++) {
      const v = ch1 ? Math.max(Math.abs(ch0[i]), Math.abs(ch1[i])) : Math.abs(ch0[i]);
      if (v > m) m = v;
    }
    wfPeaks[x] = m;
  }
  drawWaveform();
  $("wf-status").textContent = `${file.name}: ${fmtTime(wfDuration)}, ${audioBuf.numberOfChannels}ch, ${audioBuf.sampleRate} Hz`;
  $("wf-status").className = "ok";
  // Ask server for sync-chirp positions
  const fd = new FormData();
  fd.append("file", file);
  try {
    const r = await fetch("/api/chirps", { method: "POST", body: fd });
    if (r.ok) {
      const j = await r.json();
      wfChirps = j.chirps || [];
      $("wf-status").textContent += `, ${wfChirps.length} chirp(s) detected`;
      drawWaveform();
    }
  } catch (e) { /* non-fatal */ }
}
$("wf-file").onchange = e => {
  if (e.target.files.length) loadWavFile(e.target.files[0]);
};
wfCanvas.addEventListener("click", e => {
  if (!wfDuration) return;
  const rect = wfCanvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width;
  wfAudio.currentTime = x * wfDuration;
});
function seekBy(delta) {
  if (!wfDuration) return;
  wfAudio.currentTime = Math.max(0, Math.min(wfDuration, wfAudio.currentTime + delta));
}
function seekToChirp(direction) {
  if (!wfChirps.length) return;
  const t = wfAudio.currentTime;
  if (direction > 0) {
    const next = wfChirps.find(c => c > t + 0.05);
    if (next !== undefined) wfAudio.currentTime = next;
  } else {
    const prev = [...wfChirps].reverse().find(c => c < t - 0.05);
    if (prev !== undefined) wfAudio.currentTime = prev;
  }
}
$("wf-back-5").onclick = () => seekBy(-5);
$("wf-back-frame").onclick = () => seekBy(-0.5);
$("wf-fwd-frame").onclick = () => seekBy(0.5);
$("wf-fwd-5").onclick = () => seekBy(5);
$("wf-prev-chirp").onclick = () => seekToChirp(-1);
$("wf-next-chirp").onclick = () => seekToChirp(+1);
wfAudio.ontimeupdate = () => {
  drawWaveform();
  $("wf-time").textContent = `${fmtTime(wfAudio.currentTime)} / ${fmtTime(wfDuration)}`;
};
// Redraw on resize so playhead/markers stay aligned.
const wfResize = new ResizeObserver(() => {
  // Match canvas internal pixel grid to displayed size for crisp lines.
  const rect = wfCanvas.getBoundingClientRect();
  wfCanvas.width = Math.max(200, Math.floor(rect.width));
  // Re-bucket the peaks for new width (only if we have decoded audio)
  if (wfCurrentBlob) loadWavFile(wfCurrentBlob);
});
wfResize.observe(wfCanvas);
drawWaveform();

// --- Interactive recorder ---
const recCanvas = $("rec-canvas");
const recCtx = recCanvas.getContext("2d");
let recWS = null;
let recPeaks = [];        // one peak per ~50ms block
let recBlob = null;
function drawRecWave() {
  const w = recCanvas.width, h = recCanvas.height;
  recCtx.fillStyle = "#0a0a0a"; recCtx.fillRect(0, 0, w, h);
  if (!recPeaks.length) return;
  const mid = h / 2;
  // Scrolling display: keep only the latest `w` peaks.
  const peaks = recPeaks.slice(-w);
  recCtx.fillStyle = "#866";
  for (let i = 0; i < peaks.length; i++) {
    const x = w - peaks.length + i;
    const v = peaks[i] * (h * 0.45);
    recCtx.fillRect(x, mid - v, 1, v * 2);
  }
  recCtx.fillStyle = "#333"; recCtx.fillRect(0, mid, w, 1);
}
async function loadRecDevices() {
  const r = await fetch("/api/devices");
  const list = await r.json();
  const sel = $("rec-device");
  sel.innerHTML = '<option value="">default input</option>';
  for (const d of list) {
    if (d.max_input_channels > 0) {
      const opt = document.createElement("option");
      opt.value = d.index;
      opt.textContent = `[${d.index}] ${d.name} (${d.max_input_channels}ch)`;
      sel.appendChild(opt);
    }
  }
}
loadRecDevices();
$("rec-start").onclick = async () => {
  recPeaks = []; recBlob = null;
  drawRecWave();
  $("rec-load").disabled = true; $("rec-save").disabled = true;
  const fd = new FormData();
  fd.append("sample_rate", $("rec-sr").value);
  fd.append("channels", $("rec-ch").value);
  fd.append("device", $("rec-device").value);
  const r = await fetch("/api/rec/start", { method: "POST", body: fd });
  if (!r.ok) {
    $("rec-status").textContent = "ERROR: " + (await r.text());
    $("rec-status").className = "err";
    return;
  }
  const info = await r.json();
  $("rec-start").disabled = true;
  $("rec-stop").disabled = false;
  $("rec-status").textContent =
    `recording from ${info.device} @ ${info.sample_rate} Hz, ${info.channels}ch…`;
  $("rec-status").className = "ok";
  recWS = new WebSocket(`ws://${location.host}/ws/rec`);
  recWS.onmessage = e => {
    const m = JSON.parse(e.data);
    recPeaks.push(m.peak_block);
    if (recPeaks.length > recCanvas.width * 2) recPeaks = recPeaks.slice(-recCanvas.width);
    drawRecWave();
    $("rec-time").textContent = fmtTime(m.elapsed);
  };
};
$("rec-stop").onclick = async () => {
  $("rec-stop").disabled = true;
  $("rec-status").textContent = "stopping...";
  if (recWS) { recWS.close(); recWS = null; }
  const r = await fetch("/api/rec/stop", { method: "POST" });
  if (!r.ok) {
    $("rec-status").textContent = "ERROR: " + (await r.text());
    $("rec-status").className = "err";
    $("rec-start").disabled = false;
    return;
  }
  recBlob = await r.blob();
  $("rec-status").textContent = `captured ${(recBlob.size/1024).toFixed(1)} KB`;
  $("rec-status").className = "ok";
  $("rec-start").disabled = false;
  $("rec-load").disabled = false;
  $("rec-save").disabled = false;
};
$("rec-save").onclick = () => {
  if (!recBlob) return;
  const url = URL.createObjectURL(recBlob);
  const a = document.createElement("a");
  a.href = url; a.download = "tapecodec_recording.wav"; a.click();
  URL.revokeObjectURL(url);
};
$("rec-load").onclick = () => {
  if (!recBlob) return;
  const f = new File([recBlob], "recording.wav", { type: "audio/wav" });
  loadWavFile(f);
};

// --- VU meters ---
let vuWS = null;
const vuPeakHold = {l: -120, r: -120};
const vuPeakDecayMs = 1200;
const vuPeakDecayTs = {l: 0, r: 0};
function dbToPercent(db) {
  // Map -60..0 dBFS → 0..100%
  if (db < -60) return 0;
  if (db > 0) return 100;
  return (db + 60) / 60 * 100;
}
function updateMeter(side, peakDb, rmsDb) {
  $("vu-"+side+"-fill").style.width = dbToPercent(rmsDb) + "%";
  const now = performance.now();
  if (peakDb >= vuPeakHold[side] || now - vuPeakDecayTs[side] > vuPeakDecayMs) {
    vuPeakHold[side] = peakDb;
    vuPeakDecayTs[side] = now;
  }
  $("vu-"+side+"-peak").style.left = dbToPercent(vuPeakHold[side]) + "%";
  $("vu-"+side+"-val").textContent =
    `${peakDb.toFixed(1)} / ${rmsDb.toFixed(1)} dB`;
}
async function loadDevices() {
  const r = await fetch("/api/devices");
  const list = await r.json();
  const sel = $("vu-device");
  sel.innerHTML = '<option value="">default input</option>';
  for (const d of list) {
    if (d.max_input_channels > 0) {
      const opt = document.createElement("option");
      opt.value = d.index;
      opt.textContent = `[${d.index}] ${d.name} (${d.max_input_channels}ch)`;
      sel.appendChild(opt);
    }
  }
}
loadDevices();
$("vu-btn").onclick = () => {
  if (vuWS) {
    vuWS.close();
    vuWS = null;
    $("vu-btn").textContent = "Start meters";
    $("vu-status").textContent = "stopped";
    return;
  }
  const dev = $("vu-device").value;
  const url = `ws://${location.host}/ws/levels` + (dev ? `?device=${dev}` : "");
  vuWS = new WebSocket(url);
  vuWS.onopen = () => {
    $("vu-btn").textContent = "Stop meters";
    $("vu-status").textContent = "running";
    $("vu-status").className = "ok";
  };
  vuWS.onmessage = e => {
    const d = JSON.parse(e.data);
    if (d.error) {
      $("vu-status").textContent = "ERROR: " + d.error;
      $("vu-status").className = "err";
      return;
    }
    updateMeter("l", d.peak_db[0], d.rms_db[0]);
    if (d.peak_db.length > 1) updateMeter("r", d.peak_db[1], d.rms_db[1]);
    else { $("vu-r-fill").style.width = "0%"; $("vu-r-val").textContent = "—"; }
  };
  vuWS.onclose = () => {
    vuWS = null;
    $("vu-btn").textContent = "Start meters";
    $("vu-status").textContent = "stopped";
    $("vu-status").className = "muted";
  };
  vuWS.onerror = () => {
    $("vu-status").textContent = "connection error";
    $("vu-status").className = "err";
  };
};

$("lb-btn").onclick = async () => {
  const fd = new FormData();
  fd.append("size", $("lb-size").value);
  fd.append("mode", $("lb-mode").value);
  const r = await post("/api/loopback", fd, $("lb-out"));
  if (!r) return;
  $("lb-out").textContent = await r.text();
  $("lb-out").className = "ok";
};
</script>
</body>
</html>
"""


def _resolve_default_input(channels: int = 2):
    """Pick a working input device. PortAudio's nominal "default" and "pulse"
    sometimes route to an ALSA backend that can't handle the requested channel
    count on Linux/PipeWire. Prefer real hardware/PipeWire devices that report
    enough input channels for the request.
    """
    import sounddevice as sd
    try:
        devs = sd.query_devices()
    except Exception:
        return None
    # 1. Hardware inputs that exactly support the requested channel count.
    #    Skip HDMI (output-only anyway) and the misleading ALSA meta devices.
    bad_keywords = ("HDMI", "hdmi")
    for i, d in enumerate(devs):
        name = d["name"]
        if any(b in name for b in bad_keywords):
            continue
        if d["max_input_channels"] >= channels and d["name"] not in ("pulse", "default"):
            return i
    # 2. Last resort: the meta-devices (may or may not work).
    for name in ("pulse", "default"):
        for d in devs:
            if d["name"] == name and d["max_input_channels"] >= channels:
                return name
    # 3. Any input device at all, clamped channels.
    for i, d in enumerate(devs):
        if d["max_input_channels"] > 0:
            return i
    return None


class RecordingSession:
    """Server-side in-memory recording controlled from the browser.

    One global slot (single-user assumption — this is a local control UI, not a
    multi-tenant service). `frames` accumulates float32 blocks as they arrive
    from the sounddevice callback; latest peak/RMS goes into `levels` for any
    open WebSocket to broadcast.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.stream = None
        self.frames: list[np.ndarray] = []
        self.sample_rate = 48000
        self.channels = 2
        self.started_at = 0.0
        self.latest_levels = None      # (peak_db_list, rms_db_list)
        self.subscribers: set[asyncio.Queue] = set()
        self.loop: asyncio.AbstractEventLoop | None = None

    def is_active(self) -> bool:
        return self.stream is not None

    def start(self, sample_rate: int, channels: int, device, loop):
        import sounddevice as sd
        with self.lock:
            if self.stream is not None:
                raise RuntimeError("already recording")
            self.frames = []
            self.sample_rate = sample_rate
            self.channels = channels
            self.started_at = time.time()
            self.loop = loop

        if device is None or device == "":
            device = _resolve_default_input(channels)

        # Clamp requested channel count to what the device actually supports —
        # PortAudio errors out with a confusing ALSA message otherwise.
        try:
            info = sd.query_devices(device, "input")
            max_ch = int(info["max_input_channels"])
            if max_ch < channels and max_ch >= 1:
                channels = max_ch
                self.channels = channels
        except Exception:
            pass  # query failure is non-fatal; let the InputStream raise instead

        def cb(indata, _frames, _time, _status):
            block = indata.copy()
            with self.lock:
                self.frames.append(block)
            peak = np.max(np.abs(block), axis=0)
            rms = np.sqrt(np.mean(block ** 2, axis=0))
            peak_db = (20 * np.log10(np.maximum(peak, 1e-6))).tolist()
            rms_db = (20 * np.log10(np.maximum(rms, 1e-6))).tolist()
            total_samples = sum(len(f) for f in self.frames)
            msg = {
                "peak_db": peak_db, "rms_db": rms_db,
                "elapsed": total_samples / sample_rate,
                "peak_block": float(np.max(np.abs(block))),  # one number for the growing waveform
            }
            self.latest_levels = msg
            for q in list(self.subscribers):
                try:
                    loop.call_soon_threadsafe(q.put_nowait, msg)
                except Exception:
                    pass

        block_frames = int(sample_rate * 0.05)  # 50 ms = 20 Hz update
        try:
            self.stream = sd.InputStream(samplerate=sample_rate, blocksize=block_frames,
                                         channels=channels, device=device,
                                         dtype="float32", callback=cb)
            self.stream.start()
        except Exception as e:
            self.stream = None
            raise RuntimeError(f"opening device {device!r}: {e}") from e

    def stop(self) -> bytes:
        """Stop the stream and return the recorded audio as a WAV bytestring.

        Critical: must NOT hold self.lock while calling stream.stop(). The
        PortAudio callback also tries to acquire self.lock to append frames;
        if we held it during stop(), stop()'s "wait for callback to finish"
        would deadlock against the callback's "wait for lock".
        """
        with self.lock:
            if self.stream is None:
                raise RuntimeError("not recording")
            stream = self.stream
            self.stream = None  # subsequent calls to is_active() see "stopped"
        # Lock released — callback may fire once or twice more and append safely.
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass
        with self.lock:
            frames = self.frames
            self.frames = []
            sample_rate = self.sample_rate
        if not frames:
            return b""
        data = np.concatenate(frames, axis=0)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            io_wav.write_wav(tf.name, data, sample_rate)
            return Path(tf.name).read_bytes()


_recording_session = RecordingSession()


class EncodeSession:
    """Holds the per-side WAV bytes from one encode in memory so the UI can
    fetch them individually for previews/downloads. Single-slot, single-user."""

    def __init__(self):
        self.session_id: str | None = None
        self.input_filename = ""
        self.input_size = 0
        self.sha256 = ""
        self.sample_rate = 48000
        self.wavs: list[bytes] = []         # one entry per stereo physical side
        self.filenames: list[str] = []
        self.channel_sides: list[list[int]] = []  # which channel-sides each wav holds
        self.durations: list[float] = []


_encode_session = EncodeSession()


def create_app() -> FastAPI:
    app = FastAPI(title="tapecodec", docs_url="/api/docs")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _INDEX_HTML

    @app.post("/api/encode/start")
    async def api_encode_start(
        file: UploadFile = File(...),
        mode: str = Form("robust"),
        side_minutes: float = Form(45.0),
        compress: str = Form("yes"),
    ):
        """Encode the uploaded file. Returns JSON describing each generated WAV.
        Actual WAV bytes are fetched separately via /api/encode/wav/{session}/{i}
        so the frontend can preview, download, or load each side independently."""
        data = await file.read()
        constellation_bits = 2 if mode == "robust" else 4

        def _do_encode():
            return framing.encode_file(
                data,
                sample_rate=48000,
                constellation_bits=constellation_bits,
                rs_k=204,
                side_minutes=side_minutes,
                compress=(compress == "yes"),
            )

        try:
            signals, headers = await asyncio.to_thread(_do_encode)
        except Exception as e:
            raise HTTPException(400, f"encode failed: {e}")

        # Bundle channel-sides into stereo WAVs.
        wavs_bytes: list[bytes] = []
        filenames: list[str] = []
        channel_sides: list[list[int]] = []
        durations: list[float] = []
        stem = Path(file.filename or "encoded").stem or "encoded"
        for phys_idx, pair_start in enumerate(range(0, len(signals), 2), start=1):
            left = signals[pair_start]
            right = (signals[pair_start + 1] if pair_start + 1 < len(signals)
                     else np.zeros_like(left))
            stereo = io_wav.make_stereo(left, right)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                io_wav.write_wav(tf.name, stereo, 48000)
                wavs_bytes.append(Path(tf.name).read_bytes())
            filenames.append(f"{stem}_side{phys_idx:02d}.wav")
            sides_in_this = [pair_start + 1]
            if pair_start + 1 < len(signals):
                sides_in_this.append(pair_start + 2)
            channel_sides.append(sides_in_this)
            durations.append(len(stereo) / 48000)

        _encode_session.session_id = f"enc-{int(time.time()*1000)}"
        _encode_session.input_filename = file.filename or ""
        _encode_session.input_size = len(data)
        _encode_session.sha256 = headers[0].sha256_full.hex()
        _encode_session.sample_rate = 48000
        _encode_session.wavs = wavs_bytes
        _encode_session.filenames = filenames
        _encode_session.channel_sides = channel_sides
        _encode_session.durations = durations

        return {
            "session": _encode_session.session_id,
            "input_filename": file.filename,
            "input_size": len(data),
            "sha256": headers[0].sha256_full.hex(),
            "constellation_bits": constellation_bits,
            "compressed": (compress == "yes"),
            "sides": [
                {
                    "index": i + 1,
                    "filename": filenames[i],
                    "size_bytes": len(wavs_bytes[i]),
                    "duration": durations[i],
                    "channel_sides": channel_sides[i],
                }
                for i in range(len(wavs_bytes))
            ],
        }

    @app.get("/api/encode/wav/{session}/{index}")
    def api_encode_wav(session: str, index: int):
        if _encode_session.session_id != session:
            raise HTTPException(404, "session expired or unknown")
        i = index - 1
        if not (0 <= i < len(_encode_session.wavs)):
            raise HTTPException(404, "side out of range")
        return StreamingResponse(
            io.BytesIO(_encode_session.wavs[i]),
            media_type="audio/wav",
            headers={"Content-Disposition":
                     f'attachment; filename="{_encode_session.filenames[i]}"'},
        )

    @app.get("/api/encode/zip/{session}")
    def api_encode_zip(session: str):
        if _encode_session.session_id != session:
            raise HTTPException(404, "session expired or unknown")
        buf = io.BytesIO()
        manifest = {
            "input_file": _encode_session.input_filename,
            "input_size": _encode_session.input_size,
            "sha256": _encode_session.sha256,
            "wavs": _encode_session.filenames,
        }
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fn, wav in zip(_encode_session.filenames, _encode_session.wavs):
                zf.writestr(fn, wav)
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        buf.seek(0)
        return StreamingResponse(
            buf, media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="tapecodec_encoded.zip"'},
        )

    @app.post("/api/decode")
    async def api_decode(files: list[UploadFile] = File(...)):
        decoded_all = []
        summary_lines = []
        for f in files:
            data = await f.read()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tf.write(data)
                tf.flush()
                sig, sr = io_wav.read_wav(tf.name)
            summary_lines.append(f"{f.filename}: {len(sig)/sr:.1f}s @ {sr} Hz")
            channels = [sig] if sig.ndim == 1 else [sig[:, 0], sig[:, 1]]
            for i, ch in enumerate(channels):
                if np.max(np.abs(ch)) < 0.001:
                    continue
                try:
                    d = framing.decode_side(ch, sample_rate=sr)
                    summary_lines.append(
                        f"  channel {i}: side {d.header.side_index}/{d.header.total_sides} "
                        f"errors={d.bit_errors_corrected}"
                    )
                    decoded_all.append(d)
                except Exception as e:
                    summary_lines.append(f"  channel {i}: FAILED — {e}")

        if not decoded_all:
            raise HTTPException(400, "no sides decoded")
        try:
            recovered = framing.decode_sides(decoded_all)
        except ValueError as e:
            raise HTTPException(400, str(e))
        summary_lines.append(f"recovered {len(recovered):,} bytes")
        return StreamingResponse(
            io.BytesIO(recovered),
            media_type="application/octet-stream",
            headers={
                "X-Tapecodec-Summary": "\n".join(summary_lines),
                "X-Tapecodec-Filename": "recovered.bin",
                "Content-Disposition": "attachment; filename=recovered.bin",
            },
        )

    @app.post("/api/inspect")
    async def api_inspect(file: UploadFile = File(...)):
        data = await file.read()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(data)
            tf.flush()
            sig, sr = io_wav.read_wav(tf.name)
        lines = [
            f"file: {file.filename}",
            f"  duration: {len(sig)/sr:.2f}s @ {sr} Hz",
            f"  channels: {1 if sig.ndim==1 else sig.shape[1]}",
        ]
        channels = [sig] if sig.ndim == 1 else [sig[:, 0], sig[:, 1]]
        for i, ch in enumerate(channels):
            peak = float(np.max(np.abs(ch)))
            rms = float(np.sqrt(np.mean(ch.astype(np.float64) ** 2)))
            lines.append(f"  channel {i}: peak={20*np.log10(max(peak,1e-9)):.1f} dBFS, "
                         f"rms={20*np.log10(max(rms,1e-9)):.1f} dBFS")
            chirp_at = sync.find_chirp(ch, sr)
            if chirp_at < 0:
                lines.append("    sync chirp: NOT FOUND")
                continue
            lines.append(f"    sync chirp: data starts at sample {chirp_at} ({chirp_at/sr:.2f}s)")
            try:
                d = framing.decode_side(ch, sample_rate=sr)
                h = d.header
                lines.append(f"    header: side {h.side_index}/{h.total_sides}  "
                             f"constellation={h.payload_constellation_bits}b/sym  "
                             f"compressed={h.compressed}")
                lines.append(f"    payload: {h.compressed_size:,}B  "
                             f"errors_corrected={d.bit_errors_corrected}")
                lines.append(f"    sha256: {h.sha256_full.hex()}")
            except Exception as e:
                lines.append(f"    header decode FAILED: {e}")
        return "\n".join(lines)

    @app.post("/api/rec/start")
    async def api_rec_start(sample_rate: int = Form(48000),
                             channels: int = Form(2),
                             device: str = Form("")):
        dev: int | str | None = None
        if device:
            try: dev = int(device)
            except ValueError: dev = device
        loop = asyncio.get_running_loop()
        try:
            await asyncio.to_thread(_recording_session.start,
                                     sample_rate, channels, dev, loop)
        except Exception as e:
            raise HTTPException(500, f"start failed: {e}")
        # Surface which device + channel count we actually ended up with.
        try:
            import sounddevice as sd
            actual_dev = _recording_session.stream.device if _recording_session.stream else None
            dev_info = sd.query_devices(actual_dev, "input") if actual_dev is not None else {}
            dev_name = dev_info.get("name", str(actual_dev))
        except Exception:
            dev_name = "(unknown)"
        return {
            "status": "recording",
            "sample_rate": _recording_session.sample_rate,
            "channels": _recording_session.channels,
            "device": dev_name,
        }

    @app.post("/api/rec/stop")
    async def api_rec_stop():
        try:
            wav_bytes = await asyncio.to_thread(_recording_session.stop)
        except Exception as e:
            raise HTTPException(400, str(e))
        return StreamingResponse(
            io.BytesIO(wav_bytes),
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=tapecodec_recording.wav",
                "X-Tapecodec-Bytes": str(len(wav_bytes)),
            },
        )

    @app.websocket("/ws/rec")
    async def ws_rec(ws: WebSocket):
        """Stream recording-progress messages to a connected browser."""
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        _recording_session.subscribers.add(q)
        try:
            while True:
                msg = await q.get()
                await ws.send_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            _recording_session.subscribers.discard(q)

    @app.post("/api/chirps")
    async def api_chirps(file: UploadFile = File(...)):
        """Locate all sync chirps (main + resync) in a WAV and return times in seconds.

        Used by the player to draw chirp markers and to power 'jump to next chirp'.
        """
        data = await file.read()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(data)
            tf.flush()
            sig, sr = io_wav.read_wav(tf.name)
        # Mix to mono for chirp search
        if sig.ndim == 2:
            mono = sig.mean(axis=1).astype(np.float32)
        else:
            mono = sig.astype(np.float32)

        chirps_samples: list[int] = []

        # Main chirp (longer, lower-freq sweep)
        main_at = sync.find_chirp(mono, sr)
        if main_at >= 0:
            main_start = main_at - len(sync.make_chirp(sr))
            if main_start >= 0:
                chirps_samples.append(main_start)

        # Resync chirps: sliding matched filter over the whole signal.
        # Cheaper than calling find_resync per expected position; just convolve once.
        from scipy.signal import fftconvolve
        template = sync.make_resync_chirp(sr)
        if len(template) < len(mono):
            corr = np.abs(fftconvolve(mono, template[::-1], mode="valid"))
            # Adaptive threshold: noise-floor estimate × strong margin.
            thr = max(np.median(corr) * 6, np.percentile(corr, 99) * 0.7)
            # Local maxima above threshold, well-separated.
            min_gap = int(0.3 * sr)  # at least 300 ms apart
            i = 0
            while i < len(corr):
                if corr[i] >= thr:
                    # Find the local peak in a small window around i.
                    win_end = min(len(corr), i + min_gap)
                    local_peak = i + int(np.argmax(corr[i:win_end]))
                    chirps_samples.append(local_peak)
                    i = local_peak + min_gap
                else:
                    i += 1

        chirps_samples.sort()
        return {"sample_rate": sr,
                "chirps": [s / sr for s in chirps_samples]}

    @app.get("/api/devices")
    def api_devices():
        try:
            import sounddevice as sd
            devs = sd.query_devices()
        except Exception as e:
            raise HTTPException(500, f"audio device query failed: {e}")
        return [
            {"index": i, "name": d["name"],
             "max_input_channels": d["max_input_channels"],
             "max_output_channels": d["max_output_channels"],
             "default_samplerate": d["default_samplerate"]}
            for i, d in enumerate(devs)
        ]

    @app.websocket("/ws/levels")
    async def ws_levels(ws: WebSocket):
        """Stream peak+RMS dBFS per channel at ~20 Hz from a sounddevice input.

        Reads sample blocks on a background thread, queues them, and the async
        loop reads from the queue + emits JSON to the browser.
        """
        await ws.accept()
        try:
            import sounddevice as sd
        except Exception as e:
            await ws.send_json({"error": f"sounddevice unavailable: {e}"})
            await ws.close()
            return

        device = ws.query_params.get("device") or None
        if device is not None:
            try:
                device = int(device)
            except ValueError:
                pass
        sample_rate = 48000
        block_ms = 50
        block_frames = int(sample_rate * block_ms / 1000)

        try:
            dev_info = sd.query_devices(device, "input")
            channels = min(2, int(dev_info["max_input_channels"]))
            if channels < 1:
                raise RuntimeError("device has no input channels")
        except Exception as e:
            await ws.send_json({"error": f"can't open input device: {e}"})
            await ws.close()
            return

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=8)

        def cb(indata, _frames, _time, _status):
            try:
                loop.call_soon_threadsafe(queue.put_nowait, indata.copy())
            except asyncio.QueueFull:
                pass  # dropping a frame is fine; meters are an indication, not a recording

        try:
            with sd.InputStream(samplerate=sample_rate, blocksize=block_frames,
                                channels=channels, device=device,
                                dtype="float32", callback=cb):
                while True:
                    block = await queue.get()
                    if block.ndim == 1:
                        block = block.reshape(-1, 1)
                    peak = np.max(np.abs(block), axis=0)
                    rms = np.sqrt(np.mean(block ** 2, axis=0))
                    peak_db = 20 * np.log10(np.maximum(peak, 1e-6))
                    rms_db = 20 * np.log10(np.maximum(rms, 1e-6))
                    await ws.send_json({
                        "peak_db": peak_db.tolist(),
                        "rms_db": rms_db.tolist(),
                    })
        except WebSocketDisconnect:
            return
        except Exception as e:
            try:
                await ws.send_json({"error": str(e)})
                await ws.close()
            except Exception:
                pass

    @app.get("/api/calibrate")
    def api_calibrate():
        sig = calibration.make_calibration(48000)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            io_wav.write_wav(tf.name, sig, 48000)
            data = Path(tf.name).read_bytes()
        return StreamingResponse(
            io.BytesIO(data),
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=tapecodec_calibration.wav"},
        )

    @app.post("/api/loopback")
    async def api_loopback(size: int = Form(4096), mode: str = Form("robust")):
        import hashlib
        import os
        from tapecodec import io_live
        payload = os.urandom(size)
        constellation_bits = 2 if mode == "robust" else 4
        signals, _ = framing.encode_file(
            payload, sample_rate=48000, constellation_bits=constellation_bits,
            rs_k=204, side_minutes=999.0, compress=False,
        )
        if len(signals) != 1:
            raise HTTPException(400, "payload too large for single side; reduce size")
        stereo = io_wav.make_stereo(signals[0], np.zeros_like(signals[0]))
        try:
            recorded = io_live.play_and_record(stereo, sample_rate=48000)
        except Exception as e:
            raise HTTPException(500, f"audio I/O failed: {e}")
        peak = float(np.max(np.abs(recorded)))
        msg = [f"recorded peak: {20*np.log10(max(peak,1e-9)):.1f} dBFS"]
        if peak < 0.01:
            msg.append("ERROR: nothing audible on input — check cable")
            return "\n".join(msg)
        channels = [recorded[:, 0], recorded[:, 1]]
        for i, ch in enumerate(channels):
            if np.max(np.abs(ch)) < 0.01:
                continue
            try:
                d = framing.decode_side(ch, sample_rate=48000)
                msg.append(f"channel {i}: decoded, errors_corrected={d.bit_errors_corrected}")
                try:
                    out = framing.decode_sides([d])
                    if out == payload:
                        msg.append(f"LOOPBACK OK — {size:,} bytes recovered byte-identical")
                        return "\n".join(msg)
                    msg.append("LOOPBACK FAILED — recovered data differs")
                except ValueError as e:
                    msg.append(f"LOOPBACK FAILED — {e}")
            except Exception as e:
                msg.append(f"channel {i}: decode failed — {e}")
        return "\n".join(msg)

    return app


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn
    app = create_app()
    uvicorn.run(app, host=host, port=port)
