#!/usr/bin/env python3
"""Local app for drawing plant-specific paper-label mask rectangles."""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


APP_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Paper-label Mask Annotation</title>
  <style>
    :root{--ink:#17211b;--muted:#627068;--line:#ccd5cf;--paper:#f3f5f1;--accent:#16784f;--danger:#a2412b}
    *{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
    .app{display:grid;grid-template-columns:280px minmax(0,1fr);min-height:100vh}
    aside{background:#fff;border-right:1px solid var(--line);padding:18px;overflow:auto}
    h1{font-size:19px;margin:0 0 4px}.muted{color:var(--muted)}
    .section{margin:18px 0 8px;color:var(--muted);font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase}
    select{width:100%;padding:8px;border:1px solid var(--line);border-radius:6px;background:#fff}
    main{padding:18px;min-width:0}.toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px}
    button{border:1px solid var(--line);border-radius:6px;background:#fff;padding:8px 12px;font:inherit;cursor:pointer}
    button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
    button.active{background:#fff2cc;border-color:#d69e00}
    button.danger{color:var(--danger)}button:disabled{opacity:.45;cursor:default}
    .status{margin-left:auto;color:var(--muted)}
    .workspace{position:relative;width:100%;background:#1d211f;border:1px solid #111;overflow:hidden;user-select:none;max-height:calc(100vh - 150px)}
    #scene{display:block;width:100%;height:100%;object-fit:fill;pointer-events:none}
    .mask{position:absolute;border:2px solid #ffb000;background:rgba(255,176,0,.25);cursor:pointer}
    .mask.selected{background:rgba(255,70,40,.34);border-color:#ff4c2f}
    .mask.new{background:rgba(22,120,79,.25);border-color:#45d391}
    .hint{margin-top:8px;color:var(--muted)}
    @media(max-width:800px){.app{grid-template-columns:1fr}aside{border-right:0;border-bottom:1px solid var(--line)}}
  </style>
</head>
<body>
  <div class="app">
    <aside>
      <h1>Paper-label Masks</h1>
      <div class="muted">Draw only over paper labels. Keep the plant intact.</div>
      <div class="section">Plant</div>
      <select id="plant"></select>
      <div class="muted" id="viewText"></div>
      <div class="section">Reference date</div>
      <select id="date"></select>
      <div class="section">Masks for this plant</div>
      <div id="maskList" class="muted"></div>
    </aside>
    <main>
      <div class="toolbar">
        <button id="prev">Previous plant</button>
        <button id="next">Next plant</button>
        <button id="nextUnreviewed">Next unreviewed</button>
        <button id="draw">Draw mask</button>
        <button id="delete" class="danger">Delete selected</button>
        <button id="reviewed">Mark reviewed</button>
        <button id="save" class="primary">Save mask file</button>
        <span id="status" class="status">Loading...</span>
      </div>
      <div id="workspace" class="workspace"><img id="scene" alt="Plant crop"></div>
      <div class="hint">Masks apply only to the selected date. Draw a rectangle on each date where a paper label is visible.</div>
    </main>
  </div>
  <script>
    const state={data:null,index:0,dateIndex:0,selectedMask:-1,drawing:false,dirty:false};
    const plantEl=document.querySelector('#plant'),dateEl=document.querySelector('#date'),workspace=document.querySelector('#workspace'),scene=document.querySelector('#scene'),statusEl=document.querySelector('#status'),drawBtn=document.querySelector('#draw'),reviewedBtn=document.querySelector('#reviewed'),maskList=document.querySelector('#maskList'),viewText=document.querySelector('#viewText');
    const plant=()=>state.data.plants[state.index];
    const currentDate=()=>plant().images[state.dateIndex].date;
    const currentMasks=()=>{
      plant().masks_by_date ||= Object.fromEntries(plant().images.map(im=>[im.date,[]]));
      plant().reviewed_dates ||= Object.fromEntries(plant().images.map(im=>[im.date,false]));
      return plant().masks_by_date[currentDate()];
    };
    const setStatus=t=>statusEl.textContent=t;
    function renderControls(){
      plantEl.innerHTML=state.data.plants.map((p,i)=>`<option value="${i}">${p.plant_id} [${p.camera_view}]</option>`).join('');
      plantEl.value=state.index; viewText.textContent=`Camera view: ${plant().camera_view}`;
      dateEl.innerHTML=plant().images.map((im,i)=>`<option value="${i}">${im.date}</option>`).join('');
      dateEl.value=state.dateIndex;
      drawBtn.classList.toggle('active',state.drawing);
      const reviewed=!!plant().reviewed_dates?.[currentDate()];
      reviewedBtn.classList.toggle('active',reviewed);
      reviewedBtn.textContent=reviewed?'Date reviewed':'Mark date reviewed';
      renderMasks();
    }
    function renderMasks(){
      workspace.querySelectorAll('.mask').forEach(el=>el.remove());
      const masks=currentMasks();
      masks.forEach((box,i)=>{
        const el=document.createElement('div'); el.className='mask'+(i===state.selectedMask?' selected':''); el.dataset.index=i;
        el.style.left=`${box[0]*100}%`; el.style.top=`${box[1]*100}%`; el.style.width=`${box[2]*100}%`; el.style.height=`${box[3]*100}%`;
        el.addEventListener('pointerdown',e=>{if(state.drawing)return;e.stopPropagation();state.selectedMask=i;renderMasks();setStatus(`Selected mask ${i+1}`)});
        workspace.appendChild(el);
      });
      maskList.textContent=masks.length?masks.map((b,i)=>`Mask ${i+1}: ${b.map(v=>v.toFixed(3)).join(', ')}`).join(' | '):'No masks for this date';
    }
    function loadPlant(){
      state.dateIndex=0; state.selectedMask=-1; state.drawing=false; state.dirty=false;
      renderControls();
      scene.onload=()=>{workspace.style.aspectRatio=`${scene.naturalWidth} / ${scene.naturalHeight}`;renderMasks();setStatus(`${plant().plant_id}; ${plant().images[0].date}`)};
      scene.src=`/image?plant=${encodeURIComponent(plant().plant_id)}&date=${encodeURIComponent(plant().images[0].date)}&t=${Date.now()}`;
    }
    function loadDate(){
      const image=plant().images[state.dateIndex];
      scene.onload=()=>{workspace.style.aspectRatio=`${scene.naturalWidth} / ${scene.naturalHeight}`;renderMasks();setStatus(`${plant().plant_id}; ${image.date}`)};
      scene.src=`/image?plant=${encodeURIComponent(plant().plant_id)}&date=${encodeURIComponent(image.date)}&t=${Date.now()}`;
    }
    workspace.addEventListener('pointerdown',e=>{
      if(!state.drawing)return;
      const rect=workspace.getBoundingClientRect(); const startX=Math.max(0,Math.min(1,(e.clientX-rect.left)/rect.width)); const startY=Math.max(0,Math.min(1,(e.clientY-rect.top)/rect.height));
      let box=[startX,startY,0,0]; state.drawing=false; renderControls();
      const el=document.createElement('div'); el.className='mask new'; workspace.appendChild(el);
      function move(ev){const x=Math.max(0,Math.min(1,(ev.clientX-rect.left)/rect.width)),y=Math.max(0,Math.min(1,(ev.clientY-rect.top)/rect.height));box=[Math.min(startX,x),Math.min(startY,y),Math.abs(x-startX),Math.abs(y-startY)];el.style.left=`${box[0]*100}%`;el.style.top=`${box[1]*100}%`;el.style.width=`${box[2]*100}%`;el.style.height=`${box[3]*100}%`}
      function up(){window.removeEventListener('pointermove',move);window.removeEventListener('pointerup',up);el.remove();if(box[2]>.01&&box[3]>.01){const masks=currentMasks();masks.push(box.map(v=>+v.toFixed(6)));plant().reviewed_dates[currentDate()]=true;state.selectedMask=masks.length-1;state.dirty=true;renderControls();setStatus(`Added mask ${masks.length} for ${currentDate()}; unsaved changes`)}}
      window.addEventListener('pointermove',move);window.addEventListener('pointerup',up);
    });
    plantEl.addEventListener('change',()=>{if(state.dirty&&!confirm('Discard unsaved changes?')){plantEl.value=state.index;return}state.index=+plantEl.value;loadPlant()});
    dateEl.addEventListener('change',()=>{state.dateIndex=+dateEl.value;state.selectedMask=-1;loadDate()});
    document.querySelector('#prev').addEventListener('click',()=>{if(state.index>0){if(state.dirty&&!confirm('Discard unsaved changes?'))return;state.index--;loadPlant()}});
    document.querySelector('#next').addEventListener('click',()=>{if(state.index<state.data.plants.length-1){if(state.dirty&&!confirm('Discard unsaved changes?'))return;state.index++;loadPlant()}});
    drawBtn.addEventListener('click',()=>{state.drawing=!state.drawing;state.selectedMask=-1;renderControls();setStatus(state.drawing?'Drag over paper label':'Draw mode off')});
    document.querySelector('#delete').addEventListener('click',()=>{if(state.selectedMask<0)return;currentMasks().splice(state.selectedMask,1);state.selectedMask=-1;state.dirty=true;renderControls();setStatus('Mask deleted; unsaved changes')});
    reviewedBtn.addEventListener('click',()=>{const date=currentDate();plant().reviewed_dates[date]=!plant().reviewed_dates[date];state.dirty=true;renderControls();setStatus(plant().reviewed_dates[date]?`${date} marked reviewed`:`${date} unreviewed`)});
    document.querySelector('#nextUnreviewed').addEventListener('click',()=>{const plants=state.data.plants;for(let step=0;step<plants.length;step++){const idx=(state.index+step)%plants.length;const p=plants[idx];const dateIndex=p.images.findIndex(im=>!p.reviewed_dates?.[im.date]);if(dateIndex>=0){state.index=idx;state.dateIndex=dateIndex;loadPlant();state.dateIndex=dateIndex;renderControls();loadDate();return}}setStatus('All plant dates reviewed')});
    document.querySelector('#save').addEventListener('click',async()=>{const res=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(state.data)});const j=await res.json();if(!res.ok){setStatus(j.error||'Save failed');return}state.dirty=false;setStatus(`Saved ${j.path}`)});
    async function boot(){const res=await fetch('/api/sessions');state.data=await res.json();loadPlant()}
    boot().catch(e=>setStatus(`Load failed: ${e.message}`));
  </script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    sessions: dict
    output_path: Path

    def send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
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
            plant_id = query.get("plant", [""])[0]
            date = query.get("date", [""])[0]
            plant = next((item for item in self.sessions["plants"] if item["plant_id"] == plant_id), None)
            if plant is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            image = next((item for item in plant["images"] if item["date"] == date), None)
            if image is None or not Path(image["path"]).is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            path = Path(image["path"])
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "image/jpeg")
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
        payload = json.loads(self.rfile.read(length))
        for plant in payload.get("plants", []):
            for date, masks in plant.get("masks_by_date", {}).items():
                for box in masks:
                    if len(box) != 4 or min(box) < 0 or box[2] <= 0 or box[3] <= 0 or box[0] + box[2] > 1.000001 or box[1] + box[3] > 1.000001:
                        self.send_json({"error": f"Invalid mask for {plant.get('plant_id')}/{date}"}, HTTPStatus.BAD_REQUEST)
                        return
        temp = self.output_path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.output_path)
        type(self).sessions = payload
        self.send_json({"path": str(self.output_path)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", default="tooling/tag_mask_sessions.json")
    parser.add_argument("--output", default="tooling/tag_masks.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    output = Path(args.output)
    source = output if output.is_file() else Path(args.sessions)
    sessions = json.loads(source.read_text(encoding="utf-8"))
    Handler.sessions = sessions
    Handler.output_path = output
    print(f"Tag-mask annotator: http://{args.host}:{args.port}")
    print(f"Source: {source}")
    print(f"Output: {output}")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
