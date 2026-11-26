import numpy as np, cv2

_rng = np.random.default_rng(1)
TEX = cv2.equalizeHist(cv2.GaussianBlur((_rng.random((1600,1600))*255).astype(np.uint8),(0,0),2.0))
def render(cam, T, z_piso, borde_x, caida, liso=False, ruido=3, rng=_rng):
    W,H=cam.w,cam.h
    u,v=np.meshgrid(np.arange(W)+0.5,np.arange(H)+0.5)
    d=np.stack([(u-cam.cx)/cam.fx,(v-cam.cy)/cam.fy,np.ones_like(u)],-1)@T[:3,:3].T; o=T[:3,3]
    with np.errstate(divide='ignore',invalid='ignore'):
        t1=(z_piso-o[2])/d[...,2]; x1=o[0]+t1*d[...,0]
        far=(x1>borde_x)&(caida>0); t2=(z_piso-caida-o[2])/d[...,2]
        x=np.where(far,o[0]+t2*d[...,0],x1); y=np.where(far,o[1]+t2*d[...,1],o[1]+t1*d[...,1]); tt=np.where(far,t2,t1)
    val=(tt>0); ix=((x+1.0)*400).astype(int)%1600; iy=((y+2.0)*400).astype(int)%1600
    img=np.where(val, 128 if liso else TEX[iy,ix], 0).astype(float)
    return np.clip(img+rng.normal(0,ruido,img.shape),0,255).astype(np.uint8)
