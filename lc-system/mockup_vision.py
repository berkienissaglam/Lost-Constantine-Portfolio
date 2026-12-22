"""Separate subject-first detail ranking from text-preserving mockup fitting."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from mockup_subjects import SubjectDetector

SYSTEM = Path(__file__).resolve().parent


def area(box):
    return max(0.,box[2]-box[0])*max(0.,box[3]-box[1])


def intersection(a,b):
    return max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))


def deduplicate(regions):
    kept=[]
    for r in sorted(regions,key=lambda r:r['confidence'],reverse=True):
        if all(intersection(r['box'],k['box'])/max(1e-8,area(r['box'])+area(k['box'])-intersection(r['box'],k['box'])) < .4 for k in kept):
            kept.append(r)
    return kept


class Analyzer:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.ocr=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
        model=SYSTEM/'orientation-models/face_detection_yunet_2023mar.onnx'
        self.face=cv2.FaceDetectorYN.create('onnx',np.frombuffer(model.read_bytes(),np.uint8),np.empty(0,np.uint8),(640,640),.60,.3)
        self.subject=SubjectDetector(SYSTEM/'mockup-models/object_detection_nanodet_2022nov.onnx')

    def analyze(self,image):
        result={'faces':[],'people':[],'subjects':[],'text':[]}
        small=image.copy();small.thumbnail((1200,1200));bgr=np.asarray(small)[:,:,::-1].copy();h,w=bgr.shape[:2]
        lines,_=self.ocr(bgr,use_cls=False)
        for box,text,confidence in lines or []:
            if confidence < .55 or len(text.strip()) < 2: continue
            q=np.asarray(box);pad=.008
            result['text'].append({'box':[max(0.,float(q[:,0].min()/w)-pad),max(0.,float(q[:,1].min()/h)-pad),min(1.,float(q[:,0].max()/w)+pad),min(1.,float(q[:,1].max()/h)+pad)],'confidence':float(confidence)})
        for edge in (640,1000):
            view=ImageOps.contain(small,(edge,edge));self.face.setInputSize(view.size)
            _,faces=self.face.detect(np.asarray(view)[:,:,::-1].copy())
            for face in ([] if faces is None else faces):
                x,y,fw,fh=map(float,face[:4]);vw,vh=view.size
                result['faces'].append({'box':[max(0.,(x-.1*fw)/vw),max(0.,(y-.18*fh)/vh),min(1.,(x+1.1*fw)/vw),min(1.,(y+1.10*fh)/vh)],'confidence':float(face[-1])})
        result['faces']=deduplicate(result['faces'])
        for r in self.subject.infer(small):
            # Signs, logos and false object detections over lettering cannot become
            # preferred graphic subjects. People are classified independently.
            text_overlap=sum(intersection(r['box'],t['box']) for t in result['text'])/max(1e-8,area(r['box']))
            if r['class_id']==0:
                result['people'].append(r)
            elif text_overlap < .18:
                result['subjects'].append(r)
        return result


def subject_map(image,analysis):
    small=ImageOps.contain(image.convert('L'),(256,256));gray=np.asarray(small,dtype=np.float32)/255
    h,w=gray.shape;blur=cv2.GaussianBlur(gray,(0,0),2)
    contrast=np.abs(blur-cv2.GaussianBlur(gray,(0,0),10))
    spectrum=np.fft.fft2(cv2.resize(gray,(64,64)))
    amplitude=np.log(np.abs(spectrum)+1e-6)
    residual=amplitude-cv2.blur(amplitude,(3,3))
    spectral=np.abs(np.fft.ifft2(np.exp(residual+1j*np.angle(spectrum))))**2
    spectral=cv2.resize(cv2.GaussianBlur(spectral.astype(np.float32),(0,0),2),(w,h))
    saliency=contrast/(float(contrast.max())+1e-6)+spectral/(float(spectral.max())+1e-6)
    text=np.zeros((h,w),np.float32)
    for r in analysis.get('text',[]):
        a,b,c,d=r['box'];text[max(0,int(b*h)):min(h,int(d*h)+1),max(0,int(a*w)):min(w,int(c*w)+1)]=1
    # Text is never positive visual energy. Suppress frame/scanner edges too.
    saliency*=1-text
    saliency[:3]=0;saliency[-3:]=0;saliency[:,:3]=0;saliency[:,-3:]=0
    return cv2.integral(saliency),cv2.integral(text),(w,h)


def window_mean(integral,box,size):
    w,h=size;a,b,c,d=box
    x0,y0=max(0,int(a*w)),max(0,int(b*h));x1,y1=min(w,max(x0+1,int(c*w))),min(h,max(y0+1,int(d*h)))
    return float((integral[y1,x1]-integral[y0,x1]-integral[y1,x0]+integral[y0,x0])/max(1,(x1-x0)*(y1-y0)))


def candidate_positions(length,span,regions,axis):
    values=list(np.linspace(0,max(0,length-span),17))
    for r in regions:
        a=r['box'][axis]*length;b=r['box'][axis+2]*length
        values.extend((a-(span-(b-a))*.5,a,b-span))
    return sorted(set(round(float(np.clip(v,0,length-span)),4) for v in values))


def choose_detail_crop(image,analysis):
    """Lexicographic human priority; text is exclusively a penalty.

    Adaptive aspect/scale windows retain complete faces first, people second,
    and salient non-text subjects third. No image pixels are resized here.
    """
    w,h=image.size;short=min(w,h);saliency,text,size=subject_map(image,analysis)
    faces=analysis.get('faces',[]);people=analysis.get('people',[]);subjects=analysis.get('subjects',[])
    regions=faces+people+subjects;best=None
    for fraction in (.50,.62,.74):
        for ratio in (.9,1.,1.1):
            cw=min(w,short*fraction*(ratio**.5));ch=min(h,short*fraction/(ratio**.5))
            for y in candidate_positions(h,ch,regions,1):
                for x in candidate_positions(w,cw,regions,0):
                    box=(x/w,y/h,(x+cw)/w,(y+ch)/h)
                    face_cov=[intersection(box,r['box'])/max(1e-8,area(r['box'])) for r in faces]
                    person_cov=[intersection(box,r['box'])/max(1e-8,area(r['box'])) for r in people]
                    complete=sum(r['confidence'] for r,c in zip(faces,face_cov) if c>=.97)
                    face_priority=round(complete,3) if complete else round(max(face_cov,default=0)*.25,3)
                    human=round(max(person_cov,default=0),2)
                    face_pixels=sum(intersection(box,r['box']) for r in faces)/area(box)
                    person_pixels=sum(intersection(box,r['box']) for r in people)/area(box)
                    object_pixels=sum(intersection(box,r['box'])*r['confidence'] for r in subjects)/area(box)
                    cut_faces=sum(.05<c<.97 for c in face_cov)
                    score=5*face_pixels+2*person_pixels+object_pixels+3*window_mean(saliency,box,size)-9*window_mean(text,box,size)-cut_faces*.8
                    score-=.15*((x+cw/2-w/2)/w)**2+.15*((y+ch/2-h/2)/h)**2
                    key=(face_priority,human,score)
                    if best is None or key>best[0]:best=(key,(x,y,x+cw,y+ch))
    return best[1]


def choose_crop(image,dimensions,regions=None,detail=False):
    analysis=regions or {'faces':[],'people':[],'subjects':[],'text':[]}
    if detail:return choose_detail_crop(image,analysis)
    w,h=image.size;ratio=dimensions[0]/dimensions[1];cw,ch=min(w,h*ratio),min(h,w/ratio)
    saliency,_,size=subject_map(image,analysis);best=None
    protected=[(r,8.) for r in analysis.get('faces',[])]+[(r,3.) for r in analysis.get('people',[])]+[(r,2.) for r in analysis.get('text',[])]
    for y in np.linspace(0,h-ch,21):
        for x in np.linspace(0,w-cw,21):
            box=(x/w,y/h,(x+cw)/w,(y+ch)/h);score=0.
            for r,weight in protected:
                fraction=intersection(box,r['box'])/max(1e-8,area(r['box']))
                score+=weight*(fraction-(.5 if 0<fraction<.97 else 0))
            central=((x+cw/2-w/2)/w)**2+((y+ch/2-h/2)/h)**2
            key=(score+window_mean(saliency,box,size)*.2-central*.3,-central)
            if best is None or key>best[0]:best=(key,(x,y,x+cw,y+ch))
    return best[1]


def fit(image,size,regions=None):
    box=choose_crop(image,size,regions)
    return image.resize(size,Image.Resampling.LANCZOS,box=box),box
