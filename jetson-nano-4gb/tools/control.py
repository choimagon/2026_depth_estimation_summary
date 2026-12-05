import cv2
from pathlib import Path
p=Path.home()/'mcslam-jetson-depth/inputs/ETH3D/0.jpg'
im=cv2.imread(str(p),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
h,w=im.shape[:2]
cw,ch=min(w,round(h*640/480)),min(h,round(w*480/640))
x,y=(w-cw)//2,(h-ch)//2
cv2.imwrite('control.png',cv2.resize(im[y:y+ch,x:x+cw],(640,480),interpolation=cv2.INTER_AREA))
