"""Bounded native-pixel polish after approved crop and rotation decisions.

No luminance/color-class mask, resampling, main-rectangle search or angle
estimation. Every side needs a closed structural transition within the narrow
inspection band. Uniform complete frame lines and weak continuations abstain.
"""
import cv2
import numpy as np

INSPECT_DEPTH = 32

def trim_allowance(normal_length, edge_length, kind, jump, spread):
    """Scale-limited native allowance using already-measured residual evidence.

    Never exceed 1.5% of image depth or 1% of the relevant edge length.
    A flat fragment needs both strong contrast and consistent outer material;
    marginal fragments receive no allowance. Hairlines retain their existing
    stricter shape detector and need very little depth.
    """
    ceiling = min(normal_length * .015, edge_length * .01)
    if kind == 'fragment':
        separation = float(np.clip((jump - 20) / 25, 0, 1))
        consistency = float(np.clip((6 - spread) / 3, 0, 1))
        confidence = min(separation, consistency)
        weight = 0 if confidence < .2 else .25 + .75 * confidence
    else:
        confidence = float(np.clip((jump - 15) / 30, 0, 1))
        weight = .5 + .5 * confidence
    return int(np.floor(ceiling * weight)), confidence, float(ceiling)


def edge_inset(bgr, normal_length=None):
    band=cv2.cvtColor(bgr.astype(np.float32)/255,cv2.COLOR_BGR2LAB)
    span=band.shape[1];runs=np.zeros(span,np.int32);strength=np.zeros(span,np.float32)
    for k in range(1,21):
        outer=band[:max(1,k-2)];out=np.median(outer,axis=0);inside=np.median(band[k+1:k+6],axis=0)
        jump=np.linalg.norm(out-inside,axis=1)
        flat=np.percentile(np.linalg.norm(outer-out,axis=2),90,axis=0)
        quiet=np.percentile(np.linalg.norm(band[k+1:k+7]-inside,axis=2),75,axis=0)
        step=np.max(np.linalg.norm(np.diff(band[max(0,k-2):k+2],axis=0),axis=2),axis=0)
        baseline=np.percentile(np.linalg.norm(np.diff(band[k+2:k+9],axis=0),axis=2),75,axis=0)
        closed=np.linalg.norm(band[k+1]-inside,axis=1)<12
        valid=(jump>(5 if k<=2 else 12))&(flat<5)&(quiet<10)&(step>jump*.35)&(step>np.maximum(3,baseline*1.5))&closed
        valid &= runs==0;runs[valid]=k;strength[valid]=jump[valid]
    choices=[];records=[];deferred=False
    # Separate hairlines from deeper fragments so one-pixel scene noise cannot
    # connect a tapered remnant to an unrelated object farther along the edge.
    for kind in ('hairline','fragment'):
        mask=(runs>0) if kind=='hairline' else (runs>=3)&(strength>20)
        mask=cv2.morphologyEx(mask.astype(np.uint8)[None],cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))[0].astype(bool)
        c=np.diff(np.r_[False,mask,False].astype(np.int8));segments=zip(np.flatnonzero(c==1),np.flatnonzero(c==-1))
        for start,end in segments:
            if end-start<max(20,span*.025):continue
            rr=runs[start:end];ok=(rr>0) if kind=='hairline' else (rr>=3)&(strength[start:end]>20);rr=rr[ok]
            outside=band[0,start:end][ok];med=np.median(outside,axis=0)
            spread=float(np.percentile(np.linalg.norm(outside-med,axis=1),90));fraction=float((end-start)/span)
            jump=float(np.median(strength[start:end][ok]));near_corner=bool(start<span*.2 or end>span*.8)
            hairline=(kind=='hairline' and .1<=fraction<.8 and np.mean(rr<=2)>=.75 and np.std(rr)>.15 and jump>=15)
            fragment=(kind=='fragment' and near_corner and .025<=fraction<.5 and spread<6 and jump>20 and np.ptp(rr)>=1)
            cut=2 if hairline else int(rr.max()) if fragment else 0
            limit,_,_=trim_allowance(normal_length if normal_length is not None else bgr.shape[0],span,kind,jump,spread)
            status='ACCEPT' if 0<cut<=limit else 'DEFER_DEPTH' if cut>limit else 'REJECT'
            if status=='ACCEPT':choices.append(cut)
            if status=='DEFER_DEPTH':deferred=True
            records.append(dict(kind=kind,start=int(start),end=int(end),fraction=fraction,depth_min=int(rr.min()),depth_max=int(rr.max()),depth_med=float(np.median(rr)),depth_std=float(np.std(rr)),outer_spread=spread,jump=jump,cut=cut,status=status))
    if deferred:choices=[]
    return max(choices,default=0),records

def micro_insets(image: np.ndarray, protected=()):
    """Return top/bottom/left/right native insets; protected boxes use pixels."""
    h,w=image.shape[:2]
    if min(h,w)<64:return [0,0,0,0],[]
    trims=[];evidence=[]
    for side in range(4):
        plane=image if side<2 else image.transpose(1,0,2)
        if side in (1,3):plane=plane[::-1]
        cut,records=edge_inset(np.ascontiguousarray(plane[:INSPECT_DEPTH]),plane.shape[0])
        if cut and any(cut+2 >= (y0,h-y1,x0,w-x1)[side]
                       for x0,y0,x1,y1 in protected):
            cut=0
            for row in records:
                if row['status']=='ACCEPT':row['status']='PROTECTED'
        trims.append(cut)
        evidence.append([row for row in records if row['status']!='REJECT'])
    return trims,evidence
