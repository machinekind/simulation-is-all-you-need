"""Browser-based wrist-cam capture (works around macOS camera permission: Chrome already has it).
   .venv/bin/python scripts/diag/wristcam_web.py [PORT=8650]
Open http://localhost:PORT in Chrome, allow the camera, pick "USB HD Camera", press Capture.
Frames are saved as PNG to reports/wristcam/.
Live mode ("Stream" button): the page POSTs a 640x360 JPEG ~12x per second to /stream; GET /latest.jpg returns
the newest one (header X-Frame-Time = browser capture time, epoch seconds) for stacking/wrist_live.py."""
import http.server, json, os, sys, time, base64
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8650
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "reports", "wristcam")
os.makedirs(OUT, exist_ok=True)
PAGE = """<!doctype html><html><head><meta charset=utf-8><title>Wrist cam</title>
<style>body{font:14px system-ui;margin:16px;background:#111;color:#eee}video{max-width:100%;border:1px solid #444}
button,select{font:inherit;padding:6px 12px;margin:4px}#log{color:#9c9}</style></head><body>
<h3>Wrist cam capture</h3>
<select id=dev></select><button id=start>Start</button>
<button id=cap>Capture 1</button><button id=cap5>Capture 5 (0.5 s apart)</button>
folder <input id=sub value="" size=10 placeholder="(none)">
<button id=auto>Auto-capture 40 frames (1 every 1.5 s)</button>
<button id=stream>Stream (live, for the robot)</button>
<span id=log></span><br><video id=v autoplay playsinline muted></video>
<script>
const v=document.getElementById('v'),sel=document.getElementById('dev'),log=document.getElementById('log');
async function list(){
  const s=await navigator.mediaDevices.getUserMedia({video:true}); s.getTracks().forEach(t=>t.stop());
  const ds=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
  sel.innerHTML=ds.map(d=>`<option value="${d.deviceId}">${d.label||d.deviceId}</option>`).join('');
  const usb=ds.find(d=>/usb|uvc|hd camera/i.test(d.label)&&!/facetime|macbook|iphone/i.test(d.label)); if(usb) sel.value=usb.deviceId;
  start();
}
async function start(){
  if(v.srcObject) v.srcObject.getTracks().forEach(t=>t.stop());
  v.srcObject=await navigator.mediaDevices.getUserMedia({video:{deviceId:{exact:sel.value},width:{ideal:1280},height:{ideal:720}}});
  window.camReady=true; log.textContent='streaming '+sel.options[sel.selectedIndex].text;
}
async function grab(){
  const c=document.createElement('canvas'); c.width=v.videoWidth; c.height=v.videoHeight;
  c.getContext('2d').drawImage(v,0,0);
  const r=await fetch('/save',{method:'POST',body:JSON.stringify({sub:document.getElementById('sub').value,label:sel.options[sel.selectedIndex].text,png:c.toDataURL('image/png')})});
  const j=await r.json(); log.textContent='saved '+j.file+(j.corners!=null?'  board corners: '+j.corners:'')+' ('+c.width+'x'+c.height+')'; return j.file;
}
window.grab=grab;
document.getElementById('start').onclick=start; sel.onchange=start;
document.getElementById('cap').onclick=grab;
document.getElementById('cap5').onclick=async()=>{for(let i=0;i<5;i++){await grab();await new Promise(r=>setTimeout(r,500));}};
document.getElementById('auto').onclick=async()=>{for(let i=0;i<40;i++){await grab();await new Promise(r=>setTimeout(r,1500));} log.textContent+='  -- auto-capture done';};
let streaming=false;
document.getElementById('stream').onclick=async()=>{
  streaming=!streaming; document.getElementById('stream').textContent=streaming?'Stop stream':'Stream (live, for the robot)';
  const c=document.createElement('canvas'); c.width=640; c.height=360; const g=c.getContext('2d'); let n=0;
  while(streaming){
    const t0=performance.now();
    // grab straight from the camera track: a <video> element stops repainting when the window is hidden or
    // covered, which silently froze the stream (same image, fresh timestamps)
    try { if(!window.icap||window.icap.track!==v.srcObject.getVideoTracks()[0]) window.icap=new ImageCapture(v.srcObject.getVideoTracks()[0]);
          const bm=await window.icap.grabFrame(); g.drawImage(bm,0,0,640,360); bm.close(); }
    catch(e){ g.drawImage(v,0,0,640,360); }
    const b=await new Promise(r=>c.toBlob(r,'image/jpeg',0.85));
    await fetch('/stream',{method:'POST',headers:{'X-Frame-Time':String(Date.now()/1000)},body:b}).catch(()=>{});
    if(++n%50==0) log.textContent='streaming frame '+n;
  }
};
list().catch(e=>log.textContent='error: '+e);
</script></body></html>"""
def count_charuco(raw):
    """Number of ChArUco corners found (9x6 board, 20 mm squares) -- live feedback for calibration captures."""
    import cv2, numpy as np
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    b = cv2.aruco.CharucoBoard((9, 6), 0.020, 0.015, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    cc, ids, _, _ = cv2.aruco.CharucoDetector(b).detectBoard(g)
    return 0 if ids is None else int(len(ids))
LATEST = {"jpg": None, "t": 0.0}
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/latest.jpg"):
            if LATEST["jpg"] is None:
                self.send_response(404); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg")
            self.send_header("X-Frame-Time", str(LATEST["t"])); self.end_headers(); self.wfile.write(LATEST["jpg"]); return
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(PAGE.encode())
    def do_POST(self):
        if self.path == "/stream":
            LATEST["jpg"] = self.rfile.read(int(self.headers["Content-Length"]))
            LATEST["t"] = float(self.headers.get("X-Frame-Time", time.time()))
            dt = 0.08 - (time.time() - LATEST.get("last_post", 0.0))   # pace here: browsers throttle timers in
            if dt > 0:                                                   # background tabs, but not fetches
                time.sleep(dt)
            LATEST["last_post"] = time.time()
            self.send_response(204); self.end_headers(); return
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time()*1000)%1000:03d}.png"
        sub = "".join(ch for ch in d.get("sub", "") if ch.isalnum() or ch in "_-")
        folder = os.path.join(OUT, sub); os.makedirs(folder, exist_ok=True)
        raw = base64.b64decode(d["png"].split(",", 1)[1]); open(os.path.join(folder, name), "wb").write(raw)
        corners = count_charuco(raw) if sub else None
        if sub: name = sub + "/" + name
        print("saved", name, d.get("label"), "corners", corners, flush=True)
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"file": name, "corners": corners}).encode())
    def log_message(self, *a): pass
print(f"http://localhost:{PORT}", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
