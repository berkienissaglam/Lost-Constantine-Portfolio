"""Composition-aware offsets for an unchanged maximal proportional cover crop.

Independent of detail ranking, template geometry, source selection and category.
No model downloads, margin trimming, extra zoom, perspective or tonal changes.
"""
import math
import cv2
import numpy as np
from PIL import ImageOps


def _area(b):
    return max(0., b[2]-b[0])*max(0., b[3]-b[1])


def _coverage(window, region):
    a,b,c,d=window; x,y,z,t=region
    return max(0.,min(c,z)-max(a,x))*max(0.,min(d,t)-max(b,y))/max(1e-9,_area(region))


def _regions(analysis):
    groups={k:[] for k in ('people','faces','subjects','text')}
    thresholds={'people':(.55,.015),'faces':(.75,.003),'subjects':(.60,.025),'text':(.75,.0008)}
    for kind,(confidence,minimum) in thresholds.items():
        for item in analysis.get(kind,[]):
            box=item.get('box',[]); conf=item.get('confidence',0.)
            if len(box)!=4 or not all(math.isfinite(v) for v in box) or not 0<=box[0]<box[2]<=1 or not 0<=box[1]<box[3]<=1:continue
            if not math.isfinite(conf) or conf<confidence or _area(box)<minimum:continue
            # Face rectangles are not full heads: reserve modest hair/headroom.
            # This affects this selector only, never the shared detail analysis.
            if kind=='faces':
                # Shared detector boxes already include some head context. Grow
                # the extra allowance only for large, near-edge head estimates.
                headroom=max(.025, min(.08, (box[3]-box[1])*.5-.05))
                box=[max(0.,box[0]-.01),max(0.,box[1]-headroom),min(1.,box[2]+.01),min(1.,box[3]+.01)]
            headline=kind=='text' and box[1]<.25 and box[2]-box[0]>=.12 and box[3]-box[1]>=.025
            title=kind=='text' and _area(box)>=.012 and box[2]-box[0]>=.18
            groups[kind].append(dict(box=list(box),confidence=float(conf),role='headline' if headline else ('title' if title else kind)))
    # Weights are composition-dependent; a crowd never multiplies one group weight.
    heading=any(r['role']=='headline' for r in groups['text'])
    if heading:
        weights=dict(text=.50,people=.22,faces=.18,subjects=.10)
    elif groups['people']:
        weights=dict(people=.55,faces=.20,subjects=.20,text=.05)
    elif groups['subjects']:
        weights=dict(subjects=.65,text=.20,faces=.15,people=0.)
    elif groups['faces']:
        weights=dict(faces=.65,text=.35,people=0.,subjects=0.)
    else:
        weights=dict(text=1.,people=0.,faces=0.,subjects=0.)
    active=sum(weights[k] for k,v in groups.items() if v)
    important=[]
    for kind,items in groups.items():
        # Headline structure gets more weight than isolated small lettering.
        relative=[r['confidence']*((3. if r['role']=='headline' else (2. if r['role']=='title' else 1.))*math.sqrt(_area(r['box'])) if kind=='text' else 1.) for r in items]
        total=sum(relative)
        for r,v in zip(items,relative):
            important.append(dict(r,kind=kind,weight=weights[kind]/max(active,1e-9)*v/max(total,1e-9)))
    return important,heading


def _texture(image):
    gray=np.asarray(ImageOps.contain(image.convert('L'),(320,320)),np.float32)/255.
    smooth=cv2.GaussianBlur(gray,(0,0),1.2)
    local=np.abs(smooth-cv2.GaussianBlur(smooth,(0,0),5.))
    # Absolute texture, not whiteness: dark or pale flat strips are equivalent.
    texture=np.minimum(local/.08,1.)
    texture[:2]=0;texture[-2:]=0;texture[:,:2]=0;texture[:,-2:]=0
    return texture


def _texture_retained(texture,box):
    h,w=texture.shape;a,b,c,d=box
    return float(texture[round(b*h):round(d*h),round(a*w):round(c*w)].sum())/max(1e-8,float(texture.sum()))


def crop_decision(image,size,analysis=None,base_anchor=(.5,.5)):
    """Keep the mechanical crop width/height; select only its source-space offset."""
    w,h=image.size;ratio=size[0]/size[1];cw=min(w,h*ratio);ch=min(h,w/ratio)
    dx,dy=max(0.,w-cw),max(0.,h-ch)
    def box(anchor):return (dx*anchor[0],dy*anchor[1],dx*anchor[0]+cw,dy*anchor[1]+ch)
    centered=box(base_anchor)
    result=dict(anchor=list(base_anchor),required_total_crop_pixels=[dx,dy],previous_crop_pixels=list(centered),crop_pixels=list(centered),important_regions=[],confidence='LOW',reason='Centered fallback: no reliable composition evidence.',score_gain=0.)
    if max(dx,dy)<2:return dict(result,reason='No meaningful crop is required.')
    if not analysis:return result
    important,heading=_regions(analysis);result['important_regions']=important
    if not important:return result
    # Dispersed tiny labels alone do not justify moving a whole composition.
    credible=[r for r in important if r['kind']!='text' or r['role']=='headline' or _area(r['box'])>=.012]
    if not credible:return dict(result,reason='Centered fallback: only small dispersed text was detected.')
    texture=_texture(image)
    confidence=max(r['confidence'] for r in credible)
    strong=confidence>=.85
    # Moderate evidence permits only 30/70 distribution. Strong evidence may
    # use the full available offset, but only with a substantial retention gain.
    limit=.5 if strong else .2
    axis=0 if dx>dy else 1
    candidates=set(float(v) for v in np.linspace(.5-limit,.5+limit,41));candidates.add(float(base_anchor[axis]))
    span=[cw/w,ch/h][axis];slack=[dx/w,dy/h][axis]
    for r in important:
        a=r['box'][axis];b=r['box'][axis+2]
        if slack>0:
            for start in (a,b-span,(a+b-span)/2):candidates.add(float(np.clip(start/slack,.5-limit,.5+limit)))
    def score(anchor):
        crop=box(anchor);window=(crop[0]/w,crop[1]/h,crop[2]/w,crop[3]/h)
        retention=sum(r['weight']*_coverage(window,r['box']) for r in important)
        cut_penalty=0.
        for r in important:
            covered=_coverage(window,r['box'])
            critical=r['kind'] in ('faces','subjects') or r['role'] in ('headline','title')
            cut_penalty+=r['weight']*(.60 if r['kind']=='faces' else (.45 if critical else .08))*4*covered*(1-covered)
        return retention-cut_penalty+.06*_texture_retained(texture,window),retention
    oldscore,oldretention=score(base_anchor)
    group_weights={kind:sum(r['weight'] for r in important if r['kind']==kind) for kind in ('people','faces','subjects','text')}
    primary=max(group_weights,key=group_weights.get)
    critical=[r for r in important if (primary in ('people','faces') and r['kind']=='faces') or (primary=='subjects' and r['kind']=='subjects') or (primary=='text' and r['kind']=='text' and (r['role']=='headline' or _area(r['box'])>=.012))]
    previous_window=(centered[0]/w,centered[1]/h,centered[2]/w,centered[3]/h)
    preserved=[(r,_coverage(previous_window,r['box'])) for r in critical]
    result['primary_composition_signal']=primary
    ranked=[]
    for value in candidates:
        anchor=list(base_anchor);anchor[axis]=value
        crop=box(anchor);window=(crop[0]/w,crop[1]/h,crop[2]/w,crop[3]/h)
        # Redistribute crop without introducing a new cut into already retained
        # critical parts of the dominant composition (not a universal face rule).
        if any(_coverage(window,r['box'])<previous-.01 for r,previous in preserved):continue
        s,retained=score(anchor)
        distance=abs(value-base_anchor[axis])
        # Tie/near-tie preference for the existing centered composition.
        ranked.append((s-.02*distance**2,-distance,anchor,s,retained))
    best=max(ranked,key=lambda r:(r[0],r[1]));gain=best[3]-oldscore
    direction=best[2][axis]-base_anchor[axis]
    if abs(direction)>.15 and any((r[2][axis]-base_anchor[axis])*direction<0 and abs(r[2][axis]-base_anchor[axis])>.15 and r[3]>=best[3]-.02 for r in ranked):
        return dict(result,reason='Centered fallback: conflicting important regions favor opposite offsets.',score_gain=float(gain))
    # A tiny physical translation may close a critical cut even when its
    # diluted group score misses the usual global-gain threshold.
    def closure(candidate):
        crop=box(candidate);window=(crop[0]/w,crop[1]/h,crop[2]/w,crop[3]/h)
        shift=abs(candidate[axis]-base_anchor[axis])*slack
        rescued=[r for r,previous in preserved if previous<.99 and _coverage(window,r['box'])>=.995 and _coverage(window,r['box'])>previous+.005]
        return strong and shift<=.05 and bool(rescued)
    threshold=.004 if closure(best[2]) else (.015 if strong else .04)
    if gain<threshold:return dict(result,reason='Centered fallback: alternate offsets do not improve retained composition enough.',score_gain=float(gain))
    if abs(best[2][axis]-.5)>.3 and gain<.10 and not closure(best[2]):
        # Large shifts require a clearly measured content-preservation benefit.
        restricted=[r for r in ranked if abs(r[2][axis]-.5)<=.3+1e-9]
        best=max(restricted,key=lambda r:(r[0],r[1]));gain=best[3]-oldscore
        if gain<threshold:return dict(result,reason='Centered fallback: evidence does not justify a large offset.',score_gain=float(gain))
    result['critical_edge_closure']=closure(best[2])
    result['translation_fraction']=float(abs(best[2][axis]-base_anchor[axis])*slack)
    result.update(anchor=best[2],crop_pixels=list(box(best[2])),confidence='HIGH' if strong else 'MODERATE',score_gain=float(gain),previous_region_retention=float(oldretention),new_region_retention=float(best[4]),reason=('Preserve headline/editorial structure and the main visual regions' if heading else 'Preserve the detected primary figure/object composition')+'; redistribute the fixed '+('horizontal' if axis==0 else 'vertical')+' crop toward less important content. Flat paper/background is not positively protected; text and detected subjects remain eligible regardless of tone.')
    return result
