import ctypes
import gc

if model_id == 'Omnidata-v2':
    torch.backends.cudnn.enabled = False
infer = load_model()
gc.collect()
ctypes.CDLL("libc.so.6").malloc_trim(0)
frames = json.loads((ROOT/'inputs/samples.json').read_text())['ETH3D']
output = ROOT/'camera_fps_1204'/(model_id+'.jsonl')
sizes = [(320,240), (640,360), (640,480), (960,540), (1280,720), (1920,1080), (3840,2160)]

def camera_input(row, width, height):
    source = cv2.imread(str(ROOT/row['file']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    h,w = source.shape[:2]
    crop_w = min(w,round(h*width/height))
    crop_h = min(h,round(w*height/width))
    x,y = (w-crop_w)//2,(h-crop_h)//2
    cropped = source[y:y+crop_h,x:x+crop_w]
    image = cv2.resize(cropped,(width,height),interpolation=cv2.INTER_AREA if width<=crop_w else cv2.INTER_LINEAR)
    camera = np.array(row['camera'],np.float32)
    if row['normalized']:
        camera *= np.array([[w],[h],[1]],np.float32)
    camera[0,2] -= x
    camera[1,2] -= y
    camera *= np.array([[width/crop_w],[height/crop_h],[1]],np.float32)
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB),camera

def run(row,width,height):
    rgb,cam=camera_input(row,width,height)
    torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():
        depth=infer(rgb,cam)
        if isinstance(depth,torch.Tensor):
            depth=depth.detach().float().cpu().numpy()
    torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)*1000
    assert depth.ndim==2 or depth.squeeze().ndim==2
    assert np.isfinite(depth).all() and np.ptp(depth)>0
    return elapsed

for _ in range(2):
    run(frames[0],640,480)
for w,h in sizes:
    print('start', model_id,w,h,flush=True)
    for _ in range(2):
        run(frames[0],w,h)
    for row in frames[1:]:
        ms=run(row,w,h)
        with output.open('a') as f:
            f.write(json.dumps(dict(model=model_id,w=w,h=h,id=row['id'],ms=ms))+'\n')
    print('done', model_id,w,h,flush=True)
