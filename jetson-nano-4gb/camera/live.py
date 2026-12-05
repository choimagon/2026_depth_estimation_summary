import cv2
import json
import sys
import time
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

class Camera:
    def __init__(self):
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
            cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
            ticks = deque(maxlen=25)
            try:
                if not cap.isOpened():
                    raise RuntimeError('카메라를 열 수 없습니다')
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

camera = Camera()
page = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Jetson Nano 카메라</title>
<style>*{box-sizing:border-box}body{margin:0;background:#101416;color:#f3f6f5;font:16px system-ui,sans-serif;min-height:100vh;display:grid;place-items:center}main{width:min(94vw,1080px);padding:12px 0}header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:.4rem}h1{font-size:clamp(16px,3vw,24px);font-weight:600}output{color:#b4c9c4;font-variant-numeric:tabular-nums}img{display:block;max-height:82vh;width:100%;object-fit:contain;background:#080b0c;aspect-ratio:4/3}</style>
<main><header><h1>Jetson Nano USB 카메라</h1><output>연결 중…</output></header><img id="view" alt="젯슨 카메라 실시간 화면"></main>
<script>const img=document.querySelector('img'),statusEl=document.querySelector('output');function connect(){img.src='/stream.mjpg?t='+Date.now()}img.onerror=()=>setTimeout(connect,1000);connect();async function update(){try{const s=await(await fetch('/status',{cache:'no-store'})).json();statusEl.textContent=s.error||(s.fps&&s.size?'실시간 · '+s.size.join(' × ')+' · '+s.fps.toFixed(1)+' FPS':'카메라 연결 중…')}catch(e){statusEl.textContent='연결 확인 중…'}}setInterval(update,1000);update()</script></html>"""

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
        if path == '/status':
            with camera.cv:
                data = dict(frame=camera.seq, fps=camera.fps,size=camera.shape,error=camera.error)
            return self.payload('application/json',json.dumps(data).encode())
        if path != '/stream.mjpg':
            return self.send_error(404)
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
threading.Thread(target=camera.capture,daemon=True).start()
Server((sys.argv[1],8765),Handler).serve_forever()
