#!/usr/bin/env python3
"""Small local web app for reviewing plant ROIs on fixed-camera images."""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[1]
STATE: dict[str, Path] = {}


APP_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Horti-M3-Tomato ROI Review</title>
  <style>
    :root {
      --ink: #17211b;
      --muted: #617068;
      --line: #ccd5cf;
      --paper: #f3f5f1;
      --panel: #ffffff;
      --accent: #16784f;
      --accent-soft: #dff2e7;
      --warning: #a14d19;
      --box: rgba(22, 120, 79, 0.18);
      --box-selected: rgba(255, 177, 0, 0.24);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      background: var(--paper);
      font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    button { font: inherit; }
    .app {
      display: grid;
      grid-template-columns: 250px minmax(0, 1fr);
      min-height: 100vh;
    }
    aside {
      border-right: 1px solid var(--line);
      background: var(--panel);
      padding: 18px;
      overflow: auto;
    }
    h1 { font-size: 18px; margin: 0 0 4px; }
    .subtle { color: var(--muted); }
    .section-label {
      margin: 20px 0 8px;
      color: var(--muted);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: .08em;
      text-transform: uppercase;
    }
    .view-list, .plant-list { display: grid; gap: 6px; }
    .view-button, .plant-button {
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      border-radius: 6px;
      padding: 8px 10px;
      text-align: left;
      cursor: pointer;
    }
    .view-button.active, .plant-button.active {
      border-color: var(--accent);
      background: var(--accent-soft);
    }
    .plant-button.state-absent {
      color: #8a241c;
      border-color: #d9b4ae;
      background: #fff3f1;
    }
    .plant-button.state-uncertain {
      color: #714600;
      border-color: #e4c687;
      background: #fff8e8;
    }
    main { min-width: 0; padding: 18px; }
    .toolbar {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 12px;
    }
    .toolbar button {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--ink);
      padding: 8px 12px;
      cursor: pointer;
    }
    .toolbar button.primary {
      border-color: var(--accent);
      background: var(--accent);
      color: #fff;
    }
    .toolbar input {
      min-width: 130px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 10px;
      font: inherit;
    }
    .toolbar button:disabled { opacity: .45; cursor: default; }
    .status { margin-left: auto; color: var(--muted); }
    .workspace {
      position: relative;
      width: 100%;
      max-height: calc(100vh - 145px);
      aspect-ratio: 16 / 9;
      background: #1c211e;
      border: 1px solid #111;
      overflow: hidden;
      user-select: none;
    }
    #scene {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: contain;
      pointer-events: none;
    }
    .box {
      position: absolute;
      border: 2px solid var(--accent);
      background: var(--box);
      cursor: move;
      min-width: 20px;
      min-height: 20px;
    }
    .box.selected {
      border-color: #f0a000;
      background: var(--box-selected);
      z-index: 3;
    }
    .box.state-absent { display: none; }
    .box.state-uncertain {
      border-style: dashed;
      border-color: var(--warning);
      background: rgba(161, 77, 25, 0.13);
    }
    .box-label {
      position: absolute;
      left: -2px;
      top: -24px;
      padding: 2px 6px;
      color: #fff;
      background: var(--accent);
      white-space: nowrap;
      font-size: 12px;
      font-weight: 700;
    }
    .box.selected .box-label { background: var(--warning); }
    .resize {
      position: absolute;
      right: -7px;
      bottom: -7px;
      width: 14px;
      height: 14px;
      border: 2px solid #fff;
      background: var(--warning);
      cursor: nwse-resize;
    }
    .hint { margin-top: 10px; color: var(--muted); }
    @media (max-width: 900px) {
      .app { grid-template-columns: 1fr; }
      aside { border-right: 0; border-bottom: 1px solid var(--line); }
      .view-list { grid-template-columns: repeat(3, minmax(0, 1fr)); }
      .plant-list { grid-template-columns: repeat(4, minmax(0, 1fr)); }
      .workspace { max-height: none; }
    }
  </style>
</head>
<body>
  <div class="app">
    <aside>
      <h1>ROI Review</h1>
      <div class="subtle">Horti-M3-Tomato fixed cameras</div>
      <p><a href="/orientation" target="_blank">Open plant orientation diagram</a></p>
      <div class="section-label">Camera views</div>
      <div id="views" class="view-list"></div>
      <div class="section-label">Plants</div>
      <div id="plants" class="plant-list"></div>
    </aside>
    <main>
      <div class="toolbar">
        <button id="prev" type="button">Previous view</button>
        <button id="next" type="button">Next view</button>
        <select id="layout" aria-label="Box layout">
          <option value="6x2">2 rows x 6 columns</option>
          <option value="2x6">6 rows x 2 columns</option>
          <option value="4x3">3 rows x 4 columns</option>
          <option value="3x4">4 rows x 3 columns</option>
        </select>
        <button id="reset" type="button">Apply layout</button>
        <button id="present" type="button">Mark present</button>
        <button id="absent" type="button">Mark absent</button>
        <button id="uncertain" type="button">Mark uncertain</button>
        <input id="observedLabel" placeholder="Paper label">
        <input id="plantNote" placeholder="Mapping note">
        <input id="canonicalID" list="canonicalOptions" placeholder="Canonical ID">
        <datalist id="canonicalOptions"></datalist>
        <button id="nextUnresolved" type="button">Next unresolved</button>
        <button id="save" class="primary" type="button">Save ROI file</button>
        <span id="status" class="status">Loading...</span>
      </div>
      <div id="workspace" class="workspace">
        <img id="scene" alt="Representative greenhouse camera view">
      </div>
      <div class="hint">Drag boxes to move. Use the lower-right handle to resize. Arrow keys move the selected box; Shift+Arrow moves faster. Use Absent when a plant is not visible.</div>
    </main>
  </div>
  <script>
    const state = { data: null, viewIndex: 0, selectedPlant: null, dirty: false };
    const viewsEl = document.querySelector('#views');
    const plantsEl = document.querySelector('#plants');
    const workspace = document.querySelector('#workspace');
    const scene = document.querySelector('#scene');
    const statusEl = document.querySelector('#status');
    const layoutEl = document.querySelector('#layout');
    const observedLabelEl = document.querySelector('#observedLabel');
    const plantNoteEl = document.querySelector('#plantNote');
    const canonicalIDEl = document.querySelector('#canonicalID');
    const canonicalOptionsEl = document.querySelector('#canonicalOptions');

    const currentView = () => state.data.sessions[state.viewIndex];

    function setStatus(text) {
      statusEl.textContent = text;
    }

    function ensurePlantMetadata(view) {
      view.plant_states ||= {};
      view.observed_labels ||= {};
      view.notes ||= {};
      view.canonical_ids ||= {};
      view.plant_ids.forEach((plantId) => {
        view.plant_states[plantId] ||= 'unreviewed';
        view.canonical_ids[plantId] ||= '';
      });
    }

    function clamp(value, min, max) {
      return Math.max(min, Math.min(max, value));
    }

    function renderViewList() {
      viewsEl.innerHTML = '';
      state.data.sessions.forEach((view, index) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'view-button' + (index === state.viewIndex ? ' active' : '');
        button.textContent = view.view_id;
        button.addEventListener('click', () => switchView(index));
        viewsEl.appendChild(button);
      });
    }

    function renderPlantList() {
      plantsEl.innerHTML = '';
      const view = currentView();
      ensurePlantMetadata(view);
      view.plant_ids.forEach((plantId, index) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'plant-button' + (plantId === state.selectedPlant ? ' active' : '') + ` state-${view.plant_states[plantId]}`;
        const canonical = view.canonical_ids[plantId] || 'unresolved';
        button.textContent = `S${String(index + 1).padStart(2, '0')} ${canonical} [${view.plant_states[plantId]}]`;
        button.addEventListener('click', () => selectPlant(plantId));
        plantsEl.appendChild(button);
      });
    }

    function selectPlant(plantId) {
      state.selectedPlant = plantId;
      const view = currentView();
      ensurePlantMetadata(view);
      observedLabelEl.value = view.observed_labels[plantId] || '';
      plantNoteEl.value = view.notes[plantId] || '';
      canonicalIDEl.value = view.canonical_ids[plantId] || '';
      renderPlantList();
      renderBoxes();
    }

    function updateBoxElement(el, box) {
      el.style.left = `${box[0] * 100}%`;
      el.style.top = `${box[1] * 100}%`;
      el.style.width = `${box[2] * 100}%`;
      el.style.height = `${box[3] * 100}%`;
    }

    function renderBoxes() {
      workspace.querySelectorAll('.box').forEach((el) => el.remove());
      const view = currentView();
      ensurePlantMetadata(view);
      Object.entries(view.boxes).forEach(([plantId, box], index) => {
        const el = document.createElement('div');
        el.className = 'box' + (plantId === state.selectedPlant ? ' selected' : '') + ` state-${view.plant_states[plantId]}`;
        el.dataset.plantId = plantId;
        updateBoxElement(el, box);
        const label = document.createElement('span');
        label.className = 'box-label';
        label.textContent = view.canonical_ids[plantId] || `S${String(index + 1).padStart(2, '0')}`;
        el.appendChild(label);
        const handle = document.createElement('span');
        handle.className = 'resize';
        handle.dataset.action = 'resize';
        el.appendChild(handle);
        el.addEventListener('pointerdown', (event) => startPointer(event, plantId, el));
        workspace.appendChild(el);
      });
    }

    function startPointer(event, plantId, el) {
      event.preventDefault();
      state.selectedPlant = plantId;
      renderPlantList();
      renderBoxes();
      const activeEl = workspace.querySelector(`[data-plant-id="${CSS.escape(plantId)}"]`);
      const box = currentView().boxes[plantId];
      const rect = activeEl.getBoundingClientRect();
      const resize = event.target.dataset.action === 'resize';
      const startX = event.clientX;
      const startY = event.clientY;
      const start = [...box];
      const scaleX = rect.width / (box[2] * workspace.clientWidth);
      const scaleY = rect.height / (box[3] * workspace.clientHeight);
      activeEl.setPointerCapture(event.pointerId);

      function move(moveEvent) {
        const dx = (moveEvent.clientX - startX) / workspace.clientWidth;
        const dy = (moveEvent.clientY - startY) / workspace.clientHeight;
        if (resize) {
          box[2] = clamp(start[2] + dx * scaleX, 0.02, 1 - start[0]);
          box[3] = clamp(start[3] + dy * scaleY, 0.02, 1 - start[1]);
        } else {
          box[0] = clamp(start[0] + dx, 0, 1 - start[2]);
          box[1] = clamp(start[1] + dy, 0, 1 - start[3]);
        }
        state.dirty = true;
        updateBoxElement(activeEl, box);
        setStatus(`Editing ${plantId}; unsaved changes`);
      }

      function up() {
        activeEl.removeEventListener('pointermove', move);
        activeEl.removeEventListener('pointerup', up);
        activeEl.removeEventListener('pointercancel', up);
      }

      activeEl.addEventListener('pointermove', move);
      activeEl.addEventListener('pointerup', up);
      activeEl.addEventListener('pointercancel', up);
    }

    function switchView(index) {
      if (state.dirty && !confirm('Discard unsaved changes?')) return;
      state.viewIndex = index;
      ensurePlantMetadata(currentView());
      state.selectedPlant = currentView().plant_ids[0];
      state.dirty = false;
      renderViewList();
      renderPlantList();
      scene.onload = () => {
        renderBoxes();
        setStatus(`${currentView().view_id}; no unsaved changes`);
      };
      scene.src = `/image?view=${encodeURIComponent(currentView().view_id)}&t=${Date.now()}`;
    }

    function resetGrid() {
      const view = currentView();
      const [cols, rows] = layoutEl.value.split('x').map(Number);
      const xm = 0.015, ym = 0.015, gap = 0.008;
      const width = (1 - 2 * xm - (cols - 1) * gap) / cols;
      const height = (1 - 2 * ym - (rows - 1) * gap) / rows;
      view.plant_ids.forEach((plantId, index) => {
        const col = index % cols, row = Math.floor(index / cols);
        view.boxes[plantId] = [
          xm + col * (width + gap),
          ym + row * (height + gap),
          width,
          height,
        ];
      });
      state.dirty = true;
      renderBoxes();
      setStatus('Grid reset; unsaved changes');
    }

    function nudgeSelected(dx, dy) {
      if (!state.selectedPlant) return;
      const box = currentView().boxes[state.selectedPlant];
      box[0] = clamp(box[0] + dx, 0, 1 - box[2]);
      box[1] = clamp(box[1] + dy, 0, 1 - box[3]);
      state.dirty = true;
      renderBoxes();
      setStatus(`Editing ${state.selectedPlant}; unsaved changes`);
    }

    function setSelectedState(plantState) {
      if (!state.selectedPlant) return;
      const view = currentView();
      ensurePlantMetadata(view);
      view.plant_states[state.selectedPlant] = plantState;
      state.dirty = true;
      renderPlantList();
      renderBoxes();
      setStatus(`${state.selectedPlant}: ${plantState}; unsaved changes`);
    }

    function updateSelectedMetadata() {
      if (!state.selectedPlant) return;
      const view = currentView();
      ensurePlantMetadata(view);
      view.observed_labels[state.selectedPlant] = observedLabelEl.value.trim();
      view.notes[state.selectedPlant] = plantNoteEl.value.trim();
      state.dirty = true;
      setStatus(`Metadata updated for ${state.selectedPlant}; unsaved changes`);
    }

    function updateCanonicalID() {
      if (!state.selectedPlant) return;
      const view = currentView();
      ensurePlantMetadata(view);
      view.canonical_ids[state.selectedPlant] = canonicalIDEl.value.trim().toUpperCase();
      state.dirty = true;
      renderPlantList();
      renderBoxes();
      setStatus(`Canonical ID updated for ${state.selectedPlant}; unsaved changes`);
    }

    function nextUnresolved() {
      const sessions = state.data.sessions;
      const startView = state.viewIndex;
      const startPlant = state.selectedPlant;
      for (let offset = 0; offset <= sessions.length; offset += 1) {
        const viewIndex = (startView + offset) % sessions.length;
        const view = sessions[viewIndex];
        ensurePlantMetadata(view);
        const startIndex = offset === 0 ? view.plant_ids.indexOf(startPlant) + 1 : 0;
        for (let i = startIndex; i < view.plant_ids.length; i += 1) {
          const plantId = view.plant_ids[i];
          if (view.plant_states[plantId] !== 'absent' && !view.canonical_ids[plantId]) {
            if (viewIndex !== state.viewIndex) {
              state.viewIndex = viewIndex;
              state.dirty = false;
              renderViewList();
              scene.onload = () => renderBoxes();
              scene.src = `/image?view=${encodeURIComponent(currentView().view_id)}&t=${Date.now()}`;
            }
            selectPlant(plantId);
            setStatus(`Unresolved slot ${plantId} in ${currentView().view_id}`);
            return;
          }
        }
      }
      setStatus('No unresolved slots');
    }

    async function save() {
      const payload = JSON.stringify(state.data);
      const response = await fetch('/api/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: payload,
      });
      const result = await response.json();
      if (!response.ok) {
        setStatus(result.error || 'Save failed');
        return;
      }
      state.dirty = false;
      setStatus(`Saved ${result.path}`);
    }

    document.querySelector('#prev').addEventListener('click', () => {
      if (state.viewIndex > 0) switchView(state.viewIndex - 1);
    });
    document.querySelector('#next').addEventListener('click', () => {
      if (state.viewIndex < state.data.sessions.length - 1) switchView(state.viewIndex + 1);
    });
    document.querySelector('#reset').addEventListener('click', resetGrid);
    document.querySelector('#present').addEventListener('click', () => setSelectedState('present'));
    document.querySelector('#absent').addEventListener('click', () => setSelectedState('absent'));
    document.querySelector('#uncertain').addEventListener('click', () => setSelectedState('uncertain'));
    observedLabelEl.addEventListener('input', updateSelectedMetadata);
    plantNoteEl.addEventListener('input', updateSelectedMetadata);
    canonicalIDEl.addEventListener('change', updateCanonicalID);
    document.querySelector('#nextUnresolved').addEventListener('click', nextUnresolved);
    document.querySelector('#save').addEventListener('click', save);
    document.addEventListener('keydown', (event) => {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
      event.preventDefault();
      const step = event.shiftKey ? 0.01 : 0.002;
      if (event.key === 'ArrowLeft') nudgeSelected(-step, 0);
      if (event.key === 'ArrowRight') nudgeSelected(step, 0);
      if (event.key === 'ArrowUp') nudgeSelected(0, -step);
      if (event.key === 'ArrowDown') nudgeSelected(0, step);
    });

    async function boot() {
      const response = await fetch('/api/sessions');
      state.data = await response.json();
      state.data.sessions.forEach(ensurePlantMetadata);
      const allPlantIds = [...new Set(state.data.sessions.flatMap((view) => view.plant_ids))].sort();
      canonicalOptionsEl.innerHTML = allPlantIds.map((plantId) => `<option value="${plantId}"></option>`).join('');
      state.selectedPlant = currentView().plant_ids[0];
      observedLabelEl.value = currentView().observed_labels[state.selectedPlant] || '';
      plantNoteEl.value = currentView().notes[state.selectedPlant] || '';
      canonicalIDEl.value = currentView().canonical_ids[state.selectedPlant] || '';
      renderViewList();
      renderPlantList();
      scene.onload = () => {
        renderBoxes();
        setStatus(`${currentView().view_id}; no unsaved changes`);
      };
      scene.src = `/image?view=${encodeURIComponent(currentView().view_id)}`;
    }

    boot().catch((error) => setStatus(`Load failed: ${error.message}`));
  </script>
</body>
</html>
"""


def load_sessions(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if data.get("format_version") != 1 or not isinstance(data.get("sessions"), list):
        raise ValueError("Unsupported ROI session format")
    return data


def validate_and_save(payload: dict, session_path: Path, output_path: Path) -> None:
    original = load_sessions(session_path)
    by_view = {session["view_id"]: session for session in original["sessions"]}
    submitted = payload.get("sessions", [])
    if len(submitted) != len(by_view):
        raise ValueError("Wrong number of camera views")

    all_plant_ids = {plant_id for session in original["sessions"] for plant_id in session["plant_ids"]}
    canonical_owners: dict[str, str] = {}
    for view in submitted:
        view_id = view.get("view_id")
        if view_id not in by_view:
            raise ValueError(f"Unknown view: {view_id}")
        expected_plants = set(by_view[view_id]["plant_ids"])
        submitted_boxes = view.get("boxes", {})
        if set(submitted_boxes) != expected_plants:
            raise ValueError(f"{view_id}: plant IDs do not match")
        for plant_id, box in submitted_boxes.items():
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError(f"{view_id}/{plant_id}: invalid box")
            x, y, width, height = [float(value) for value in box]
            if min(x, y, width, height) < 0:
                raise ValueError(f"{view_id}/{plant_id}: negative coordinate")
            if width < 0.02 or height < 0.02:
                raise ValueError(f"{view_id}/{plant_id}: box is too small")
            if x + width > 1.000001 or y + height > 1.000001:
                raise ValueError(f"{view_id}/{plant_id}: box exceeds image")
            view["boxes"][plant_id] = [round(x, 6), round(y, 6), round(width, 6), round(height, 6)]
        states = view.get("plant_states", {})
        if set(states) != expected_plants:
            raise ValueError(f"{view_id}: plant states do not match plant IDs")
        if any(state not in {"present", "absent", "uncertain", "unreviewed"} for state in states.values()):
            raise ValueError(f"{view_id}: invalid plant state")
        canonical_ids = view.get("canonical_ids", {})
        if set(canonical_ids) != expected_plants:
            raise ValueError(f"{view_id}: canonical IDs do not match slots")
        for plant_id, canonical_id in canonical_ids.items():
            canonical_id = str(canonical_id).strip().upper()
            canonical_ids[plant_id] = canonical_id
            if not canonical_id:
                continue
            if canonical_id not in all_plant_ids:
                raise ValueError(f"{view_id}/{plant_id}: unknown canonical ID {canonical_id}")
            if canonical_id in canonical_owners:
                other_view, other_plant = canonical_owners[canonical_id]
                raise ValueError(
                    f"Canonical ID {canonical_id} is assigned to both "
                    f"{other_view}/{other_plant} and {view_id}/{plant_id}"
                )
            canonical_owners[canonical_id] = (view_id, plant_id)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp_path.replace(output_path)


class Handler(BaseHTTPRequestHandler):
    sessions: dict
    session_path: Path
    output_path: Path

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.address_string()} - {fmt % args}")

    def send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = APP_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/sessions":
            self.send_json(self.sessions)
            return

        if parsed.path == "/image":
            query = parse_qs(parsed.query)
            view_id = query.get("view", [""])[0]
            view = next(
                (item for item in self.sessions["sessions"] if item["view_id"] == view_id),
                None,
            )
            if view is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            image_path = Path(view["image_path"])
            if not image_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = image_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mimetypes.guess_type(image_path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/orientation":
            image_path = ROOT / "tooling" / "plant_orientation.png"
            if not image_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = image_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/save":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length))
            validate_and_save(payload, self.session_path, self.output_path)
            type(self).sessions = payload
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        self.send_json({"path": str(self.output_path)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", default=None)
    parser.add_argument("--output", default="tooling/roi_configs.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    output_path = Path(args.output)
    if args.sessions:
        session_path = Path(args.sessions)
    elif output_path.is_file():
        session_path = output_path
    else:
        session_path = Path("tooling/roi_sessions.json")
    sessions = load_sessions(session_path)
    Handler.sessions = sessions
    Handler.session_path = session_path
    Handler.output_path = output_path
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ROI annotator: http://{args.host}:{args.port}")
    print(f"Source: {session_path}")
    print(f"Output: {Handler.output_path}")
    server.serve_forever()


if __name__ == "__main__":
    main()
