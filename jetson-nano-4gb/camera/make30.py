from pathlib import Path
s=Path('dual.py').read_text().replace('import cv2','import subprocess')
s=s.replace('            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)', '''            width, height = (1920,1080) if self.compressed else (640,480)
            input_format = 'mjpeg' if self.compressed else 'yuyv422'
            encoder = ['-c:v','copy'] if self.compressed else ['-c:v','mjpeg','-threads','2','-q:v','2']
            cmd = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-f','v4l2',
                   '-input_format',input_format,'-video_size','%dx%d'%(width,height),
                   '-framerate','30','-i',self.device,'-an','-vsync','0'] + encoder + ['-f','mpjpeg','pipe:1']
            proc = subprocess.Popen(cmd,stdout=subprocess.PIPE)''')
a=s.index('                if not cap.isOpened():')
b=s.index('                while True:',a)
s=s[:a]+s[b:]
a=s.index('                    ok, frame = cap.read()')
b=s.index('                    with self.cv:',a)
s=s[:a]+'''                    line=proc.stdout.readline()
                    if not line:
                        raise RuntimeError('영상 수신 대기 중')
                    if not line.startswith(b'--'):
                        continue
                    length=None
                    while True:
                        line=proc.stdout.readline()
                        if not line:
                            raise RuntimeError('영상이 끊겼습니다')
                        if not line.strip():
                            break
                        if line.lower().startswith(b'content-length:'):
                            length=int(line.split(b':',1)[1])
                    if not length or length>8*1024*1024:
                        raise RuntimeError('프레임 크기 확인 중')
                    data=proc.stdout.read(length)
                    if len(data)!=length:
                        raise RuntimeError('프레임 수신 중단')
                    ticks.append(time.monotonic())
'''+s[b:]
s=s.replace('self.jpeg = encoded.tobytes()','self.jpeg = data').replace('self.shape = [w,h]','self.shape = [width,height]')
s=s.replace('                cap.release()','''                proc.stdout.close()
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()''')
s=s.replace('deque(maxlen=25)','deque(maxlen=60)')
s=s.replace('aspect-ratio:4/3','height:auto').replace('</style>','''section{min-width:0}.viewport{width:100%;overflow:auto;max-height:82vh}button{color:#d9e4e1;background:#222e30;border:1px solid #586565;border-radius:5px;padding:3px 8px;cursor:pointer}.native img{width:auto;max-width:none;max-height:none}</style>''')
s=s.replace('<output>연결 중…</output></header><img','<output>연결 중…</output><button type="button" aria-pressed="false">원본 1:1</button></header><div class="viewport"><img').replace('실시간 화면"></section>','실시간 화면"></div></section>')
s=s.replace("let prev=-1,stale=0;", """const zoom=panel.querySelector('button');zoom.onclick=()=>{const active=panel.classList.toggle('native');zoom.setAttribute('aria-pressed',String(active));zoom.textContent=active?'화면 맞춤':'원본 1:1'};let prev=-1,stale=0;""")
Path('dual30.py').write_text(s)
