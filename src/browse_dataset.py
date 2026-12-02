"""
Browse the dataset on a map: click a dot, see the photo with that photo's slices drawn on it.

    python browse_dataset.py ../outputs/manifest_all.csv --splits ../outputs/splits.csv
    python browse_dataset.py ../outputs/runs/big_run_3/manifest.csv          # no splits: dots are all "unsplit"

Opens a page in your browser (a small server on this computer; nothing leaves it). Left: every slice at its
place on the map (world x, y), coloured by split (train / val / test / gap). Click a dot to see its camera
photo on the right with all slices of that photo marked at their pixel position, labelled with the height in
cm and coloured by tier (green = raised_curb, orange = boundary_height), the clicked one ringed. A zoomed
view around the clicked slice sits below it, because far curbs are only a few pixels tall. The line under the
photos gives frame, run, depth, split, and the command that opens that frame in curb_viewer.py.

Needs only the manifest (and splits.csv if you have it); it reads no .npz files. Photos are read from the
image_path column, so run it on the computer that has the KITTI-360 images. Stop it with Ctrl-C.

Filters (top left) hide splits or tiers on the map; "show gap" is how you inspect the photos that were cut.
"""
import argparse
import csv
import json
import mimetypes
import sys
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import results_io

COLUMNS = ("x", "y", "u", "v", "height_cm", "camera_depth_m", "frame", "slice_index", "run_id", "seq", "evidence_tier",
           "side", "block_id", "sample_id", "npz_path", "image_path")


def load_rows(manifest, splits=None):
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{manifest} has no rows")
    missing = [c for c in ("x", "y", "u", "v", "height_cm", "frame", "run_id", "sample_id", "image_path")
               if c not in rows[0]]
    if missing:
        raise ValueError(f"manifest is missing columns {missing}; rebuild it with build_manifest.py")
    split_of = {}
    if splits:
        with open(splits, newline="") as f:
            split_of = {(r["run_id"], r["sample_id"]): r["split"] for r in csv.DictReader(f)}
    for r in rows:
        r["split"] = split_of.get((r["run_id"], r["sample_id"]), "unsplit" if not split_of else "not used")
    return rows


MAX_POINTS_PER_SLICE = 300


def _pixels(points, cam_to_world, proj_matrix, digits=1):
    uv = results_io._to_image(np.asarray(points, float), cam_to_world, proj_matrix)
    return [None if not np.isfinite(p).all() else [round(float(p[0]), digits), round(float(p[1]), digits)]
            for p in uv]


@lru_cache(maxsize=32)
def fit_json(npz_path):
    """Everything saved about one photo's slices, projected into the photo's pixels:
    per slice the fitted profile (a polyline across the curb) and the LiDAR points it was fitted to."""
    with np.load(npz_path, allow_pickle=False) as data:
        c2w, proj = np.asarray(data["cam_to_world"], float), np.asarray(data["proj_matrix"], float)
        road_id, sidewalk_id = int(data["road_id"]), int(data["sidewalk_id"])
        out = []
        for k in range(int(data["n_slices"])):
            xyz, lab = np.asarray(data[f"slice_{k}_xyz"], float), np.asarray(data[f"slice_{k}_lab"])
            keep = np.unique(np.linspace(0, len(xyz) - 1, min(len(xyz), MAX_POINTS_PER_SLICE)).astype(int))
            uv = _pixels(xyz[keep], c2w, proj)
            out.append(dict(
                slice_index=k, height_cm=float(data["steps_cm"][k]),
                curve=_pixels(data["curves_xyz"][k], c2w, proj),
                points=[[p[0], p[1], int(l)] for p, l in zip(uv, lab[keep]) if p is not None]))
    return json.dumps(dict(slices=out, road_id=road_id, sidewalk_id=sidewalk_id)).encode()


def as_columns(rows):
    def num(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    out = {}
    for name in COLUMNS + ("split",):
        values = [r.get(name, "") for r in rows]
        out[name] = [num(v) for v in values] if name in ("x", "y", "u", "v", "height_cm", "camera_depth_m") \
            else [int(float(v)) if name in ("frame", "slice_index") else v for v in values]
    return out


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>CurbDetect dataset</title>
<script src="/plotly.js"></script>
<style>
 html,body{margin:0;height:100%;font:13px system-ui,sans-serif;color:#222}
 #app{display:grid;grid-template-columns:minmax(380px,45%) 1fr;height:100vh}
 #left{display:flex;flex-direction:column;border-right:1px solid #ddd;min-width:0}
 #filters{padding:6px 10px;border-bottom:1px solid #eee;line-height:1.9}
 #filters label{margin-right:10px;white-space:nowrap}
 #map{flex:1;min-height:0}
 #right{padding:10px;overflow:auto;min-width:0}
 canvas{max-width:100%;border:1px solid #ccc;display:block;margin-bottom:8px;background:#f4f4f4}
 #info{line-height:1.5} code{background:#f0f0f0;padding:1px 4px;border-radius:3px;user-select:all}
 .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:3px;vertical-align:middle}
 #hint{color:#888}
</style></head>
<body><div id="app">
 <div id="left"><div id="filters"></div><div id="map"></div></div>
 <div id="right">
  <div id="hint">Click a dot on the map.</div>
  <div id="layers" style="display:none;margin-bottom:6px">
   <label><input type="checkbox" id="showCurve" checked> fitted profiles</label>
   <label style="margin-left:10px"><input type="checkbox" id="showPts" checked> LiDAR points
    (<span class="dot" style="background:#4670c8"></span>road <span class="dot" style="background:#d75a50"></span>sidewalk)</label>
   <span id="fitnote" style="color:#a00;margin-left:10px"></span>
  </div>
  <canvas id="photo" width="900" height="240" style="display:none"></canvas>
  <canvas id="zoom" width="480" height="320" style="display:none"></canvas>
  <div id="info"></div>
 </div>
</div>
<script>
const SPLITS={train:'#2b6cb0',val:'#dd8a1a',test:'#c0392b',gap:'#b5b5b5',unsplit:'#7a7a7a','not used':'#d9d9d9'};
const TIERS={raised_curb:'#1a9850',boundary_height:'#f28e2b'};
const tierColor=t=>TIERS[t]||'#777';
let D=null, photoRows={}, selected=null;
const hiddenSplits=new Set(['not used']), hiddenTiers=new Set();

fetch('/data.json').then(r=>r.json()).then(d=>{D=d;init()});

function init(){
  const n=D.x.length;
  for(let i=0;i<n;i++){const k=D.run_id[i]+'|'+D.seq[i]+'|'+D.frame[i];(photoRows[k]=photoRows[k]||[]).push(i)}
  const present=a=>[...new Set(a)];
  let html='<b>splits</b> ';
  for(const s of present(D.split).sort()){
    html+=`<label><input type="checkbox" data-split="${s}" ${hiddenSplits.has(s)?'':'checked'}><span class="dot" style="background:${SPLITS[s]||'#777'}"></span>${s} (${D.split.filter(x=>x===s).length})</label>`}
  html+='<br><b>tiers</b> ';
  for(const t of present(D.evidence_tier).sort()){
    html+=`<label><input type="checkbox" data-tier="${t}" checked><span class="dot" style="background:${tierColor(t)}"></span>${t}</label>`}
  document.getElementById('filters').innerHTML=html;
  document.getElementById('filters').addEventListener('change',e=>{
    const s=e.target.dataset.split,t=e.target.dataset.tier;
    if(s!==undefined)(e.target.checked?hiddenSplits.delete(s):hiddenSplits.add(s));
    if(t!==undefined)(e.target.checked?hiddenTiers.delete(t):hiddenTiers.add(t));
    render()});
  render();
  const map=document.getElementById('map');
  map.on('plotly_click',ev=>{const p=ev.points[0];if(p.customdata!==undefined&&p.curveNumber<TRACE_COUNT.n)select(p.customdata)});
}

let TRACE_COUNT={n:0};
function render(){
  const bySplit={};
  for(let i=0;i<D.x.length;i++){
    if(hiddenSplits.has(D.split[i])||hiddenTiers.has(D.evidence_tier[i]))continue;
    (bySplit[D.split[i]]=bySplit[D.split[i]]||[]).push(i)}
  const traces=[];
  for(const s of Object.keys(bySplit).sort((a,b)=>a==='gap'?-1:b==='gap'?1:0)){
    const idx=bySplit[s];
    traces.push({type:'scatter',mode:'markers',name:s,x:idx.map(i=>D.x[i]),y:idx.map(i=>D.y[i]),customdata:idx,
      marker:{size:5,color:SPLITS[s]||'#777',line:{width:0}},
      text:idx.map(i=>`frame ${D.frame[i]} · ${D.run_id[i]}<br>${D.evidence_tier[i]} · ${D.height_cm[i].toFixed(1)} cm · ${D.camera_depth_m[i].toFixed(1)} m`),
      hoverinfo:'text'})}
  TRACE_COUNT.n=traces.length;
  if(selected!==null){
    const rows=photoRows[key(selected)];
    traces.push({type:'scatter',mode:'markers',name:'this photo',x:rows.map(i=>D.x[i]),y:rows.map(i=>D.y[i]),
      marker:{size:11,color:'rgba(0,0,0,0)',line:{width:2,color:'#000'}},hoverinfo:'skip',showlegend:false})}
  const layout={margin:{l:50,r:10,t:10,b:40},xaxis:{title:'world x (m)'},yaxis:{title:'world y (m)',scaleanchor:'x'},
    legend:{orientation:'h',y:1.06},hovermode:'closest',dragmode:'pan'};
  Plotly.react('map',traces,layout,{scrollZoom:true,displaylogo:false});
}
const key=i=>D.run_id[i]+'|'+D.seq[i]+'|'+D.frame[i];

let cur=null;   // {i, img, fit}
function select(i){
  selected=i; render();
  const photo=document.getElementById('photo'),zoom=document.getElementById('zoom'),info=document.getElementById('info');
  document.getElementById('hint').style.display='none';
  document.getElementById('layers').style.display='block';
  document.getElementById('fitnote').textContent='';
  cur={i:i,img:null,fit:null};
  const mine=cur;
  const img=new Image();
  img.onload=()=>{if(cur===mine){mine.img=img;draw()}};
  img.onerror=()=>{if(cur!==mine)return;photo.style.display='none';zoom.style.display='none';
    info.innerHTML=`<b>image not found</b> on this computer:<br><code>${D.image_path[i]}</code>`+describe(i)};
  img.src='/image/'+i;
  fetch('/fit/'+i).then(r=>r.ok?r.json():Promise.reject()).then(f=>{if(cur===mine){mine.fit=f;draw()}})
    .catch(()=>{if(cur===mine){mine.fit=false;document.getElementById('fitnote').textContent='no fit file (npz not found)';draw()}});
  info.innerHTML=describe(i);
}
['showCurve','showPts'].forEach(id=>document.getElementById(id).addEventListener('change',()=>{if(cur&&cur.img)draw()}));

function describe(i){
  const rows=photoRows[key(i)];
  return `<div><span class="dot" style="background:${SPLITS[D.split[i]]||'#777'}"></span><b>${D.split[i]}</b> · ${D.evidence_tier[i]} ·
   <b>${D.height_cm[i].toFixed(1)} cm</b> · depth ${D.camera_depth_m[i].toFixed(1)} m · ${D.side[i]}</div>
   <div>${D.seq[i]} · frame ${D.frame[i]} · run ${D.run_id[i]} · ${rows.length} slices in this photo · block ${D.block_id[i]}</div>
   <div>sample <code>${D.sample_id[i]}</code></div>
   <div>3D view: <code>python curb_viewer.py ${D.npz_path[i]}</code></div>`}

const ROAD_RGB='rgba(70,110,200,.85)', SIDE_RGB='rgba(215,90,80,.85)';
function drawFit(ctx,fit,i,sx,sy,f,pointR,lineW){
  // sx,sy: source-pixel offset; f: source->canvas scale
  const sel=D.slice_index[i], T=(u,v)=>[(u-sx)*f,(v-sy)*f];
  if(document.getElementById('showPts').checked)
    for(const sl of fit.slices)for(const p of sl.points){
      const [u,v]=T(p[0],p[1]);ctx.fillStyle=p[2]===fit.sidewalk_id?SIDE_RGB:ROAD_RGB;
      ctx.fillRect(u-pointR,v-pointR,2*pointR,2*pointR)}
  if(document.getElementById('showCurve').checked)
    for(const sl of fit.slices){
      const isSel=sl.slice_index===sel;
      ctx.beginPath();let pen=false;
      for(const p of sl.curve){if(!p){pen=false;continue}const [u,v]=T(p[0],p[1]);if(pen)ctx.lineTo(u,v);else ctx.moveTo(u,v);pen=true}
      ctx.lineJoin='round';
      ctx.lineWidth=(isSel?lineW+2:lineW+1);ctx.strokeStyle='rgba(0,0,0,.75)';ctx.stroke();
      ctx.lineWidth=(isSel?lineW+0.5:lineW-0.5);ctx.strokeStyle=isSel?'#ffff00':'#ffffff';ctx.stroke()}
}

function draw(){
  const {i,img,fit}=cur; if(!img)return;
  const photo=document.getElementById('photo'),zoom=document.getElementById('zoom');
  const rows=photoRows[key(i)];
  const W=Math.min(900,document.getElementById('right').clientWidth-24), s=W/img.naturalWidth;
  photo.width=W;photo.height=Math.round(img.naturalHeight*s);photo.style.display='block';
  const c=photo.getContext('2d');c.drawImage(img,0,0,photo.width,photo.height);
  if(fit)drawFit(c,fit,i,0,0,s,1,2);
  const mark=(ctx,u,v,k,sel)=>{
    ctx.beginPath();ctx.arc(u,v,sel?5:4,0,7);ctx.fillStyle=tierColor(D.evidence_tier[k]);ctx.fill();
    ctx.lineWidth=1.5;ctx.strokeStyle='#fff';ctx.stroke();
    if(sel){ctx.beginPath();ctx.arc(u,v,10,0,7);ctx.lineWidth=2;ctx.strokeStyle='#000';ctx.stroke()}};
  c.font='11px system-ui';c.textBaseline='bottom';
  for(const k of rows){
    const u=D.u[k]*s,v=D.v[k]*s;mark(c,u,v,k,k===i);
    c.lineWidth=3;c.strokeStyle='rgba(0,0,0,.7)';c.strokeText(D.height_cm[k].toFixed(1),u+6,v-3);
    c.fillStyle='#fff';c.fillText(D.height_cm[k].toFixed(1),u+6,v-3)}
  // zoom: 200x133 source pixels around the clicked slice
  const zw=200,zh=133,sx=D.u[i]-zw/2,sy=D.v[i]-zh/2,f=zoom.width/zw;
  zoom.height=Math.round(zh*f);zoom.style.display='block';
  const z=zoom.getContext('2d');z.imageSmoothingEnabled=false;
  z.fillStyle='#222';z.fillRect(0,0,zoom.width,zoom.height);
  z.drawImage(img,sx,sy,zw,zh,0,0,zoom.width,zoom.height);
  if(fit)drawFit(z,fit,i,sx,sy,f,2,2);
  for(const k of rows){
    const u=(D.u[k]-sx)*f,v=(D.v[k]-sy)*f;
    if(u>=0&&v>=0&&u<zoom.width&&v<zoom.height)mark(z,u,v,k,k===i)}
}
</script></body></html>
"""


def make_handler(rows, columns):
    from plotly.offline import get_plotlyjs
    data = json.dumps(columns).encode()
    plotly_js = get_plotlyjs().encode()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, ctype, status=200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/data.json":
                self._send(data, "application/json")
            elif path == "/plotly.js":
                self._send(plotly_js, "application/javascript")
            elif path.startswith("/fit/"):
                try:
                    self._send(fit_json(rows[int(path.rsplit("/", 1)[1])]["npz_path"]), "application/json")
                except (ValueError, IndexError, OSError, KeyError):
                    self._send(b"no fit file", "text/plain", 404)
            elif path.startswith("/image/"):
                try:
                    row = rows[int(path.rsplit("/", 1)[1])]       # only paths that are in the manifest
                    file = Path(row["image_path"])
                    self._send(file.read_bytes(), mimetypes.guess_type(file.name)[0] or "image/png")
                except (ValueError, IndexError, OSError):
                    self._send(b"image not found", "text/plain", 404)
            else:
                self._send(b"not found", "text/plain", 404)

        def log_message(self, *args):
            pass

    return Handler


def serve(rows, port, open_browser=True):
    handler = make_handler(rows, as_columns(rows))
    for p in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), handler)
            break
        except OSError:
            continue
    else:
        raise OSError(f"no free port in {port}-{port + 19}")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    return server, url


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--splits", type=Path, help="splits.csv from assign_splits.py")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="don't open the browser automatically")
    a = ap.parse_args(argv)
    try:
        rows = load_rows(a.manifest, a.splits)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    found = sum(Path(r["image_path"]).is_file() for r in rows[:50])
    if found == 0:
        print("warning: none of the first 50 image paths exist on this computer; the photos won't show "
              "(run this where the KITTI-360 images are)", file=sys.stderr)
    server, url = serve(rows, a.port)
    print(f"{len(rows)} slices. Browse at {url}   (Ctrl-C to stop)")
    if not a.no_open:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())