import os
import cv2
import json
import sys
import time
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

class Camera:
    def __init__(self, device, compressed=False):
        self.device = device
        self.compressed = compressed
        self.cv = threading.Condition()
        self.clients = 0
        self.seq = 0
        self.jpeg = None
        self.fps = 0.0
        self.error = ''
        self.shape = None

    def capture(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.clients > 0)
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            ticks = deque(maxlen=25)
            try:
                if not cap.isOpened():
                    raise RuntimeError('카메라를 열 수 없습니다')
                if self.compressed:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 15)
                while True:
                    with self.cv:
                        if not self.clients:
                            break
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError('프레임 수신이 끊겼습니다')
                    ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if not ok:
                        continue
                    ticks.append(time.monotonic())
                    h,w = frame.shape[:2]
                    with self.cv:
                        self.seq += 1
                        self.jpeg = encoded.tobytes()
                        self.shape = [w,h]
                        self.error = ''
                        self.fps = (len(ticks)-1)/(ticks[-1]-ticks[0]) if len(ticks)>1 else 0.0
                        self.cv.notify_all()
            except Exception as exc:
                with self.cv:
                    self.error = str(exc)
                    self.cv.notify_all()
                time.sleep(1)
            finally:
                cap.release()
                with self.cv:
                    self.jpeg = None
                    self.fps = 0.0

prefix='/dev/v4l/by-id/'
cams = {
    'sonix': Camera(prefix+'usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera-video-index0'),
    'c922': Camera(prefix+'usb-046d_C922_Pro_Stream_Webcam_9D30FE4F-video-index0',True)
}
page = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>젯슨 카메라 비교</title>
<style>*{box-sizing:border-box}body{margin:0;background:#101416;color:#f3f6f5;font:16px system-ui,sans-serif;min-height:100vh;display:grid;align-items:center}main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:clamp(6px,1.5vw,24px);padding:2vw}h2{font-size:clamp(14px,1.7vw,22px);margin:0}header{display:flex;align-items:baseline;justify-content:space-between;gap:4px;flex-wrap:wrap;padding-bottom:.7em}output{font:clamp(11px,1.25vw,15px) system-ui;color:#b4c9c4;font-variant-numeric:tabular-nums}img{display:block;width:100%;max-height:82vh;object-fit:contain;background:#080b0c;aspect-ratio:4/3}</style>
<main><section data-camera="sonix"><header><h2>Sonix USB 2.0</h2><output>연결 중…</output></header><img alt="Sonix 카메라 실시간 화면"></section>
<section data-camera="c922"><header><h2>Logitech C922 Pro</h2><output>연결 중…</output></header><img alt="Logitech C922 실시간 화면"></section></main>
<script>for(const panel of document.querySelectorAll('section')){const key=panel.dataset.camera,img=panel.querySelector('img'),label=panel.querySelector('output');let prev=-1,stale=0;function connect(){img.src='/'+key+'.mjpg?t='+Date.now();stale=0}img.onerror=()=>setTimeout(connect,1200);connect();async function update(){try{const r=await fetch('/status/'+key,{cache:'no-store'}),s=await r.json();stale=s.frame===prev?stale+1:0;prev=s.frame;label.textContent=s.error||(s.size&&s.fps&&stale<3?s.size.join(' × ')+' · '+s.fps.toFixed(1)+' FPS':'연결 중…');if(stale>=4)connect()}catch(e){label.textContent='연결 확인 중…'}}setInterval(update,1000);update()}</script></html>"""

class Handler(BaseHTTPRequestHandler):
    def payload(self, mime, data):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/':
            return self.payload('text/html; charset=utf-8',page.encode())
        if path in ('/status','/status/c922','/status/sonix'):
            camera = cams['sonix' if path=='/status' else path.rsplit('/',1)[-1]]
            with camera.cv:
                data = dict(frame=camera.seq, fps=camera.fps,size=camera.shape,error=camera.error)
            return self.payload('application/json',json.dumps(data).encode())
        key = {'/stream.mjpg':'sonix','/sonix.mjpg':'sonix','/c922.mjpg':'c922'}.get(path)
        if key is None:
            return self.send_error(404)
        camera = cams[key]
        self.connection.settimeout(10)
        self.send_response(200)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        with camera.cv:
            seq = camera.seq
            camera.clients += 1
            camera.cv.notify_all()
        try:
            while True:
                with camera.cv:
                    if not camera.cv.wait_for(lambda: camera.jpeg and camera.seq!=seq, timeout=10):
                        return
                    seq, data = camera.seq, camera.jpeg
                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode()+b'\r\nX-Frame: '+str(seq).encode()+b'\r\n\r\n'+data+b'\r\n')
        except (OSError, IOError):
            pass
        finally:
            with camera.cv:
                camera.clients -= 1
    def log_message(self, fmt, *args):
        pass

class Server(ThreadingMixIn, HTTPServer):
    daemon_threads=True
for camera in cams.values():
    threading.Thread(target=camera.capture,daemon=True).start()
Server((sys.argv[1],8765),Handler).serve_forever()
