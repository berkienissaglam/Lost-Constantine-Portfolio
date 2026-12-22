"""
Auto-crop scanned vintage items to their clean usable content rectangle,
correcting confident upright orientation at native pixel detail, then apply
levels, a light denoise, unsharp masking, and subtle film grain.
"""

import argparse
import io
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import Base
from PIL.TiffImagePlugin import IFDRational


# Downsampling is used only to analyze geometry, never to crop/export pixels.
CROP_ANALYSIS_MAX = 1600
MIN_ITEM_AREA_RATIO = 0.03

# Levels (Photopea-style Input Levels): black / gamma / white ranges.
LEVELS_BLACK_MIN, LEVELS_BLACK_MAX = 15, 30
LEVELS_WHITE_MIN, LEVELS_WHITE_MAX = 240, 255
LEVELS_GAMMA_MIN, LEVELS_GAMMA_MAX = 0.90, 0.95  # < 1 darkens midtones slightly

# NL-Means strength (5–7). Small windows + 50% original mix keep grain.
DENOISE_STRENGTH = 6
DENOISE_DETAIL_PRESERVE = 0.50
DENOISE_TEMPLATE_WINDOW = 5  # odd; smaller than default 7 → less blur
DENOISE_SEARCH_WINDOW = 11  # odd; smaller than default 21 → local specks only

# Unsharp Mask: amount 80–100%, radius 0.5–0.8 px (mapped from scan softness).
USM_AMOUNT_MIN, USM_AMOUNT_MAX = 0.80, 1.00
USM_RADIUS_MIN, USM_RADIUS_MAX = 0.50, 0.80

# Film grain amplitude as a fraction of the 8-bit range (~2–3%).
GRAIN_AMOUNT_MIN, GRAIN_AMOUNT_MAX = 0.02, 0.03
# RGB channels within this delta count as black-and-white.
MONOCHROME_CHANNEL_TOLERANCE = 2

# Archival output density written into file headers (JFIF / EXIF / pHYs).
OUTPUT_DPI = 600

# Strict decimal size cap: exhaust JPEG quality before any dimension reduction.
MAX_OUTPUT_BYTES = 15_000_000

# Desktop sibling folders; independent of the current working directory.
SYSTEM_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = SYSTEM_DIR.parent / 'LC INPUT'
DEFAULT_OUTPUT_DIR = SYSTEM_DIR.parent / 'LC OUTPUT'

def load_and_grayscale(image_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Step 1: Load the image and convert it to grayscale."""
    # Decode bytes so Windows paths containing Turkish characters work too.
    image = cv2.imdecode(np.frombuffer(Path(image_path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image, gray


@lru_cache(maxsize=1)
def _orientation_engines():
    """Local OCR and face landmarks; no runtime downloads or remote images."""
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    model = Path(__file__).parent / 'orientation-models' / 'face_detection_yunet_2023mar.onnx'
    if not model.is_file():
        raise FileNotFoundError(f"Orientation face model is missing: {model}")
    face = cv2.FaceDetectorYN.create('onnx', np.frombuffer(model.read_bytes(), np.uint8),
                                   np.empty(0, np.uint8), (640, 640), .75, .3)
    return ocr, face


def orientation_evidence(image: np.ndarray) -> list[dict]:
    """Compare all four upright choices, without a text auto-flip hiding direction.

    Horizontal Latin lettering is weighted by recognition confidence and length.
    Face landmarks must have eyes above the mouth. Head position is a weak body/
    gravity cue, never an independent reason to rotate a picture.
    """
    ocr, detector = _orientation_engines()
    h, w = image.shape[:2]
    scale = min(1., 1400/max(h, w))
    small = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image
    evidence = []
    for k in range(4):
        view = np.ascontiguousarray(np.rot90(small, k))
        vh, vw = view.shape[:2]
        lines, _ = ocr(view, use_cls=False)
        text_score, words, protected = 0., [], []
        for box, text, confidence in lines or []:
            q = np.asarray(box)
            bw, bh = np.linalg.norm(q[1]-q[0]), np.linalg.norm(q[3]-q[0])
            letters = sum(c.isascii() and c.isalpha() for c in text)
            if confidence < .70 or letters < 3 or bw <= bh*1.5:
                continue
            text_score += min(40, letters)*float(confidence)**3
            words.append(text)
            if confidence >= .75:
                protected.append([float(q[:,0].min()/vw), float(q[:,1].min()/vh),
                                  float(q[:,0].max()/vw), float(q[:,1].max()/vh)])
        fs = min(1., 640/max(vh, vw))
        face_view = cv2.resize(view, (round(vw*fs), round(vh*fs)), interpolation=cv2.INTER_AREA)
        detector.setInputSize((face_view.shape[1], face_view.shape[0]))
        _, faces = detector.detect(face_view)
        face_score, confidences = 0., []
        for f in ([] if faces is None else faces):
            x, y, fw, fh = map(float, f[:4])
            eyes = f[4:8].reshape(2,2); mouth = f[10:14].reshape(2,2)
            if np.mean(mouth[:,1])-np.mean(eyes[:,1]) < fh*.12:
                continue
            if abs(float(eyes[0,0]-eyes[1,0])) < fw*.12:
                continue
            confidence = float(f[-1]); confidences.append(confidence)
            head_y = (y+fh*.5)/face_view.shape[0]
            face_score += ((confidence-.7)/.3)**2 * (1.2-.7*np.clip(head_y,0,1))
            protected.append([max(0.,(x-fw*.08)/face_view.shape[1]),
                              max(0.,(y-fh*.2)/face_view.shape[0]),
                              min(1.,(x+fw*1.08)/face_view.shape[1]),
                              min(1.,(y+fh*1.05)/face_view.shape[0])])
        evidence.append({'ccw':k*90, 'text_score':text_score, 'face_score':float(face_score),
                         'faces':len(confidences), 'max_face':max(confidences,default=0.),
                         'words':words, 'protected':protected})
    return evidence


def choose_orientation(evidence: list[dict], requested: str = 'auto', image: np.ndarray | None = None) -> dict:
    """Abstain on conflicting/absent cues; allow an explicit reviewed choice."""
    if requested != 'auto':
        chosen = dict(evidence[int(requested)//90])
        chosen.update(reason='reviewed choice', needs_review=False)
        return chosen
    text_rank = sorted(evidence,key=lambda e:e['text_score'],reverse=True)
    face_rank = sorted(evidence,key=lambda e:e['face_score'],reverse=True)
    text, face = text_rank[0], face_rank[0]
    text_clear = text['text_score'] >= 6 and text['text_score'] >= text_rank[1]['text_score']*1.8+2
    face_clear = (face['face_score'] > face_rank[1]['face_score']*1.6+.02
                  and (face['max_face'] >= .80 or face['faces'] >= 2))
    conflicting = text_clear and face_clear and text['ccw'] != face['ccw']
    # Abundant readable lettering outranks incidental faces; a small word and
    # a contradictory face should instead cause review, not a forced rotation.
    if (text_clear or face_clear) and (not conflicting or text['text_score']>=20):
        best = text if text_clear else face
        chosen = dict(best)
        chosen.update(reason='text + faces' if text_clear and face_clear and not conflicting else
                      'readable text' if text_clear else 'face landmarks + head position', needs_review=False)
    else:
        chosen = dict(evidence[0])
        chosen.update(reason='insufficient/conflicting cues; review scene direction', needs_review=True)
        # Only unresolved scenes may use semantic evidence. Clear OCR/face
        # decisions (including conflicts) and explicit reviewed choices stand.
        if image is not None and not text_clear and not face_clear:
            from coarse_orientation import scene_orientation
            scene = scene_orientation(image)
            if scene['ccw'] is not None and scene['ccw'] != chosen['ccw']:
                # Retain the original candidate's crop-protection regions.
                chosen = dict(evidence[scene['ccw']//90])
                chosen.update(reason='scene orientation; four-view consensus',
                              needs_review=False, scene_orientation=scene)
    return chosen


def refine_crop_edges(image: np.ndarray, protected: list[list[float]]) -> tuple[np.ndarray, dict]:
    """Clean thin faded/black remnants independently on each side.

    Require a sustained structural transition and a quiet outer strip, rather
    than interpreting any bright sky, water or pale page layout as paper.
    Recognized text and face/head regions limit every proposed inward move.
    """
    h, w = image.shape[:2]
    scale = min(1., 1600/max(h,w))
    sw, sh = round(w*scale), round(h*scale)
    small = cv2.resize(image,(sw,sh),interpolation=cv2.INTER_AREA) if scale < 1 else image
    lab = cv2.cvtColor(small.astype(np.float32)/255,cv2.COLOR_BGR2LAB)
    trims = []
    for side in range(4):
        plane = lab if side < 2 else lab.transpose(1,0,2)
        if side in (1,3): plane = plane[::-1]
        depth, span = plane.shape[:2]
        plane = plane[:,int(span*.08):int(span*.92)]
        # Thin cover frames can exceed 3.5% on their narrower dimension.
        # Hard, quiet paper transitions get more reach than gradual fades.
        limit = max(4,int(depth*.055))
        choices = []
        paper_choices = []
        # A scanner rim can precede the pale paper. Assess the paper after that
        # short contaminated prefix, while still removing the rim with it.
        pale_rows = np.flatnonzero(np.mean(plane[:max(3,int(depth*.012)),:,0]>65,axis=1)>.8)
        paper_start = int(pale_rows[0]) if len(pale_rows) else 0
        for k in range(2,min(limit,depth-5)):
            strip = plane[paper_start:k,:,0] if k-paper_start >= 3 else plane[:k,:,0]
            flatness = float(np.median(np.std(strip,axis=0)))
            spread = float(np.std(np.median(strip,axis=0)))
            pale = np.mean(strip > 65) > .75 and flatness < 6 and spread < 12
            dark = (k < depth*.012 and np.mean(strip < 25) > .75
                    and flatness < 4 and spread < 8)
            if not (pale or dark): continue
            outside = np.median(plane[max(0,k-3):k],axis=0)
            inside = np.median(plane[k+1:k+4],axis=0)
            delta = np.linalg.norm(inside-outside,axis=1)
            continuity, jump = float(np.mean(delta>3)),float(np.percentile(delta,65))
            if continuity < .55 or jump < max(4,flatness*2.5): continue
            trim = k+2
            blocked = False
            for x0,y0,x1,y1 in protected:
                margin = (y0*sh, (1-y1)*sh, x0*sw, (1-x1)*sw)[side]
                if trim >= margin-2: blocked = True; break
            if not blocked:
                option = (continuity*min(jump,40)-flatness,trim)
                choices.append(option)
                if pale and np.median(outside[:,0]-inside[:,0])>3:
                    paper_choices.append(option)
        # Faded photo emulsion has a coherent gradual bright rim rather than a
        # hard white-paper step. Demand agreement along most of the whole side,
        # low edge detail and a predominantly monotone fade toward the interior.
        fade_limit = max(4,int(depth*.035))
        band = plane[:fade_limit,:,0]
        if len(band) >= 12:
            edge = np.median(band[:3],axis=0)
            interior = np.median(band[-4:],axis=0)
            profile = np.median(band,axis=1).astype(np.float32)
            smooth = cv2.GaussianBlur(profile[:,None],(1,7),1.5)[:,0]
            gradient = np.diff(smooth)
            coherent = float(np.mean(edge-interior>6))
            edge_residual = np.abs(band[:4]-cv2.GaussianBlur(band[:4],(0,0),1))
            residue = float(np.mean(edge_residual>4))
            quiet = (residue < .015 or (coherent>.9 and np.mean(gradient<.15)>.9
                                       and residue<.12))
            if (np.median(edge-interior)>8 and coherent>.65 and quiet
                and np.std(edge)<22 and np.mean(gradient<.15)>.8):
                near_plateau = np.flatnonzero(smooth <= np.median(interior)+1.5)
                trim = int(near_plateau[0])+1 if len(near_plateau) else fade_limit-1
                if all(trim < (y0*sh,(1-y1)*sh,x0*sw,(1-x1)*sw)[side]-2
                       for x0,y0,x1,y1 in protected):
                    choices.append((coherent*min(float(np.median(edge-interior)),40),trim))
        # A very thin, irregular white remnant may cover only part of a side.
        # Limit this cleanup to <0.8% and require a rapid disappearance of the
        # bright edge, so a broad scene highlight cannot trigger it.
        edge_bright = float(np.mean(plane[0,:,0]>80))
        if (edge_bright>.2 and np.mean(plane[0,:,0]-np.median(plane[3:6,:,0],axis=0)>12)>.35):
            for k in range(2,max(3,int(depth*.008))):
                if np.mean(plane[k,:,0]>80) < edge_bright*.15:
                    trim = k+1
                    if all(trim < (y0*sh,(1-y1)*sh,x0*sw,(1-x1)*sw)[side]-2
                           for x0,y0,x1,y1 in protected):
                        choices.append((40.,trim))
                    break
        # Once scanner-to-paper and paper-to-picture are both found, the latter
        # is the final boundary. Require near-peak support before going deeper.
        if paper_choices:
            peak = max(c[0] for c in paper_choices)
            trims.append(max(c[1] for c in paper_choices if c[0]>=peak*.7))
        else:
            trims.append(max(choices)[1] if choices else 0)
    top,bottom,left,right = trims
    native = (int(np.ceil(left*w/sw)),int(np.ceil(top*h/sh)),
              w-1-int(np.ceil(right*w/sw)),h-1-int(np.ceil(bottom*h/sh)))
    refined = crop_image(image,*native)
    rh,rw = refined.shape[:2]
    rs = min(1.,1600/max(rh,rw))
    preview = cv2.resize(refined,(round(rw*rs),round(rh*rs)),interpolation=cv2.INTER_AREA) if rs<1 else refined
    scanner_trims = []
    for side in range(4):
        plane = preview if side<2 else preview.transpose(1,0,2)
        if side in (1,3): plane = plane[::-1]
        depth,span = plane.shape[:2]
        cap = max(3,int(depth*.015))
        strip = plane[:cap]
        neutral = strip.max(axis=2).astype(np.int16)-strip.min(axis=2)<4
        masks = [neutral & (strip.max(axis=2)<16),
                 neutral & (strip.min(axis=2)>251)]
        selected = 0
        for kind,mask in enumerate(masks):
            runs = np.argmin(mask,axis=0)
            runs[np.all(mask,axis=0)] = cap
            present = runs>0
            changes = np.diff(np.r_[False,present,False].astype(np.int8))
            lengths = np.flatnonzero(changes==-1)-np.flatnonzero(changes==1)
            if not len(lengths) or max(lengths)<max(8,span*.008): continue
            if np.mean(runs==cap)>.05: continue  # actual dark/bright scene area
            # White slivers must be confined to a corner, not a bright sky.
            if kind==1 and (np.mean(present)>.06 or not (present[0] or present[-1])): continue
            finite = runs[(runs>0)&(runs<cap)]
            if not len(finite): continue
            cut = int(max(finite))+1
            safe = True
            for x0,y0,x1,y1 in protected:
                remaining = (y0*h-native[1],native[3]+1-y1*h,
                             x0*w-native[0],native[2]+1-x1*w)[side]*rs
                if cut >= remaining-2: safe=False; break
            if safe: selected=max(selected,cut)
        # Multiple pale paper layers can exceed the quiet-strip variance test
        # above. Permit a narrow cleanup only when the layers run across almost
        # the entire side and end at one strong, sustained content transition.
        # Different row plateaus distinguish this from a smooth pale scene.
        lab_strip = cv2.cvtColor(plane[:cap+5].astype(np.float32)/255,cv2.COLOR_BGR2LAB)
        central = lab_strip[:,int(span*.04):max(int(span*.04)+1,int(span*.96)),0]
        for cut in range(5,cap):
            band=central[:cut]
            profile=np.median(band,axis=1)
            row_spread=float(np.median(np.std(band,axis=1)))
            outside=np.median(central[max(0,cut-2):cut],axis=0)
            inside=np.median(central[cut+1:cut+4],axis=0)
            transitions=np.abs(np.diff(profile))
            # Flat plateaus separated by at least one physical layer boundary.
            layered=(np.ptp(profile)>7 and np.count_nonzero(transitions>3)>=1
                     and np.mean(transitions<1.5)>.55)
            if not (layered and np.mean(band>68)>.92 and row_spread<7
                    and np.mean(outside-inside>8)>.8):
                continue
            if all(cut < (y0*h-native[1],native[3]+1-y1*h,
                          x0*w-native[0],native[2]+1-x1*w)[side]*rs-2
                   for x0,y0,x1,y1 in protected):
                selected=max(selected,cut+1)
        # A short pale sliver can remain along a side after an inscribed crop.
        # Compare only its own columns: a bright wall elsewhere on the side
        # must neither hide the remnant nor be mistaken for removable paper.
        wedge_cap = max(4, int(depth*.005))
        light = lab_strip[:wedge_cap+3,:,0]
        interior = np.median(light[wedge_cap:wedge_cap+3],axis=0)
        wedge = (light[:wedge_cap]>84) & (light[:wedge_cap]-interior>12)
        runs = np.argmin(wedge,axis=0)
        runs[np.all(wedge,axis=0)] = wedge_cap
        present = runs>0
        segments = np.diff(np.r_[False,present,False].astype(np.int8))
        lengths = np.flatnonzero(segments==-1)-np.flatnonzero(segments==1)
        if (len(lengths) and max(lengths)>=span*.025 and np.mean(present)>.025
            and (present[0] or present[-1]) and not np.any(runs==wedge_cap)):
            cut = int(runs.max())+1
            if all(cut < (y0*h-native[1],native[3]+1-y1*h,
                          x0*w-native[0],native[2]+1-x1*w)[side]*rs-2
                   for x0,y0,x1,y1 in protected):
                selected=max(selected,cut)
        scanner_trims.append(int(np.ceil(selected/rs)))
    st,sb,sl,sr = scanner_trims
    native = (native[0]+sl,native[1]+st,native[2]-sr,native[3]-sb)
    # Native micro-polish runs only after all existing crop decisions.
    from micro_edges import micro_insets
    refined = crop_image(image,*native)
    boxes = [(x0*w-native[0],y0*h-native[1],x1*w-native[0],y1*h-native[1])
             for x0,y0,x1,y1 in protected]
    micro, evidence = micro_insets(refined,boxes)
    metadata = {'bounds':native,'analysis_trims_tblr':trims,
                'scanner_insets_tblr':scanner_trims}
    if any(micro):
        metadata.update(pre_micro_bounds=native,micro_insets_tblr=micro,micro_evidence=evidence)
        mt,mb,ml,mr = micro
        native = (native[0]+ml,native[1]+mt,native[2]-mr,native[3]-mb)
        metadata['bounds'] = native
    return crop_image(image,*native), metadata


def _ordered_quad(points: np.ndarray) -> np.ndarray:
    """Order corners around their center, without assigning image orientation."""
    center = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    return points[np.argsort(angles)].astype(np.float32)


def _structural_edges(gray: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Include chromatic paper/bed transitions with little luminance contrast."""
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0.8), 2, 6)
    for plane in cv2.split(lab)[1:]:
        encoded = np.clip(plane*4+128, 0, 255).astype(np.uint8)
        encoded = cv2.GaussianBlur(encoded, (5, 5), 0.8)
        edges = cv2.bitwise_or(edges, cv2.Canny(encoded, 8, 24))
    return edges


def _line_candidates(gray: np.ndarray, lab: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """Join long side segments into four-sided hypotheses, even with open edges.

    Contours alone miss prints touching the scan boundary or with scalloped,
    faint or interrupted sides. Intersections permit modest nonparallel sides.
    """
    h, w = gray.shape
    edges = _structural_edges(gray, lab)
    lines = cv2.HoughLinesP(edges, 1, np.pi/720, threshold=50,
                            minLineLength=max(30, int(min(h, w)*0.18)),
                            maxLineGap=max(6, int(min(h, w)*0.025)))
    if lines is None:
        return []
    horizontal, vertical = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = float(x2-x1), float(y2-y1)
        length = float(np.hypot(dx, dy))
        coefficients = np.array([dy, -dx, dx*y1-dy*x1], np.float64)/length
        record = (length, coefficients, (x1, y1, x2, y2))
        if abs(dy) < abs(dx)*0.25:
            horizontal.append(record)
        elif abs(dx) < abs(dy)*0.25:
            vertical.append(record)
    def distinct(records, horizontal_axis):
        chosen = []
        for record in sorted(records, key=lambda r: r[0], reverse=True):
            _, line, _ = record
            coord = -(line[0]*w/2+line[2])/line[1] if horizontal_axis else -(line[1]*h/2+line[2])/line[0]
            if all(abs(coord-other[0]) > 5 for other in chosen):
                chosen.append((coord, record))
            if len(chosen) == 10:
                break
        return sorted(chosen, key=lambda r:r[0])
    hs, vs = distinct(horizontal, True), distinct(vertical, False)
    proposals = []
    for hi, (top_y, top) in enumerate(hs):
        for bottom_y, bottom in hs[hi+1:]:
            if bottom_y-top_y < h*0.12:
                continue
            for vi, (left_x, left) in enumerate(vs):
                for right_x, right in vs[vi+1:]:
                    bw, bh = right_x-left_x, bottom_y-top_y
                    if bw < w*0.12 or min(top[0], bottom[0]) < bw*0.55 or min(left[0], right[0]) < bh*0.55:
                        continue
                    points = []
                    for first, second in ((top, left), (top, right), (bottom, right), (bottom, left)):
                        matrix = np.array([first[1][:2], second[1][:2]])
                        if abs(np.linalg.det(matrix)) < 0.5:
                            break
                        points.append(np.linalg.solve(matrix, -np.array([first[1][2], second[1][2]])))
                    if len(points) != 4:
                        continue
                    quad = _ordered_quad(np.asarray(points))
                    if (np.min(quad[:, 0]) < -3 or np.min(quad[:, 1]) < -3
                            or np.max(quad[:, 0]) > w+2 or np.max(quad[:, 1]) > h+2):
                        continue
                    proposals.append((quad, "four-side-lines"))
    return proposals


def _boundary_candidates(gray: np.ndarray, lab: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """Independent edge, tone and border-color signals propose whole items.

    Thresholds merely generate hypotheses; none directly determines a crop.
    All contour levels are examined so a scanner frame cannot hide the paper.
    """
    h, w = gray.shape
    proposals = _line_candidates(gray, lab)
    masks = []
    color_edges = _structural_edges(gray, lab)
    for size in (3, 9):
        closed = cv2.morphologyEx(color_edges, cv2.MORPH_CLOSE,
                                 np.ones((size, size), np.uint8))
        masks.append((closed, f"color-edges-{size}"))
    blurred = cv2.GaussianBlur(gray, (5, 5), 0.8)
    for low, high in ((2, 6), (8, 24), (20, 60), (40, 120)):
        edges = cv2.Canny(blurred, low, high)
        for size in (3, 9):
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE,
                                     np.ones((size, size), np.uint8))
            masks.append((closed, f"edges-{low}-{size}"))
        connected = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        connected = cv2.morphologyEx(connected, cv2.MORPH_CLOSE,
                                     np.ones((9, 9), np.uint8))
        masks.append((connected, f"connected-edges-{low}"))
    _, tone = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.extend([(tone, "tone-light"), (cv2.bitwise_not(tone), "tone-dark")])

    # Multiple corner colors handle dark beds and colored/yellowed scans.
    # A corner is a supporting background hypothesis, not assumed to be bed.
    patch = max(3, min(h, w) // 100)
    models = []
    for y, x in ((0, 0), (0, w-patch), (h-patch, 0), (h-patch, w-patch)):
        pixels = lab[y:y+patch, x:x+patch].reshape(-1, 3)
        center = np.median(pixels, axis=0)
        scatter = np.median(np.linalg.norm(pixels-center, axis=1))
        if scatter < 12:
            models.append(center)
    for model in models:
        distance = np.linalg.norm(lab-model, axis=2)
        for threshold in (3, 5, 8, 16):
            foreground = (distance > threshold).astype(np.uint8) * 255
            foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN,
                                         np.ones((3, 3), np.uint8))
            foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE,
                                         np.ones((5, 5), np.uint8))
            masks.append((foreground, f"border-color-{threshold}"))
    # Scanner beds vary slowly across the scan. A palette supported by several
    # corners is a better background model than a single fixed white value.
    # It also prevents a paper-colored corner from explaining away the item.
    if models:
        groups = [[other for other in models if np.linalg.norm(other-center) < 4]
                  for center in models]
        palette = max(groups, key=len)
        if len(palette) >= 2:
            residual = np.minimum.reduce([np.linalg.norm(lab-center, axis=2)
                                          for center in palette])
            chroma = np.minimum.reduce([np.linalg.norm(lab[:, :, 1:]-center[1:], axis=2)
                                        for center in palette])
            for signal, thresholds, label in ((residual, (3, 5, 8), "background-palette"),
                                               (chroma, (2, 4), "background-chroma")):
                for threshold in thresholds:
                    foreground = (signal > threshold).astype(np.uint8)*255
                    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN,
                                                 np.ones((3, 3), np.uint8))
                    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE,
                                                 np.ones((7, 7), np.uint8))
                    masks.append((foreground, f"{label}-{threshold}"))

    minimum = MIN_ITEM_AREA_RATIO * w * h
    for mask, origin in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=lambda c: cv2.contourArea(cv2.convexHull(c)),
                              reverse=True)[:30]:
            area = cv2.contourArea(contour)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area < minimum:
                continue
            perimeter = cv2.arcLength(hull, True)
            for tolerance in (0.008, 0.015, 0.03):
                approx = cv2.approxPolyDP(hull, tolerance * perimeter, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = _ordered_quad(approx[:, 0, :])
                    quad_area = cv2.contourArea(quad)
                    # Irregular internal blobs are not four-sided paper items.
                    if (area / max(quad_area, 1) >= 0.78
                            or ("edges" in origin and hull_area / max(quad_area, 1) >= 0.88)):
                        proposals.append((quad, origin))
                    break
            # Open or scalloped paper outlines can have negligible enclosed
            # contour area. Fit the enclosing rectangle only when their hull
            # agrees geometrically, then demand independent evidence on sides.
            if "edges" in origin or origin.startswith("background"):
                rect = cv2.minAreaRect(hull)
                rect_area = float(np.prod(rect[1]))
                if rect_area > minimum and hull_area/rect_area >= 0.88:
                    proposals.append((_ordered_quad(cv2.boxPoints(rect)), origin+"-box"))
    return proposals


def _score_boundary(
    quad: np.ndarray, lab: np.ndarray, edge_distance: np.ndarray,
    texture: np.ndarray,
) -> dict | None:
    """Evaluate four sides, corners, tone/texture separation and crop safety."""
    h, w = texture.shape
    area = abs(cv2.contourArea(quad))
    if area < MIN_ITEM_AREA_RATIO*w*h:
        return None
    vectors = np.roll(quad, -1, axis=0)-quad
    lengths = np.linalg.norm(vectors, axis=1)
    if min(lengths) < 12 or max(lengths)/min(lengths) > 8:
        return None
    cosines = []
    for i in range(4):
        cosines.append(abs(float(np.dot(vectors[i-1], vectors[i]) /
                                 (lengths[i-1]*lengths[i]))))
    # Allow modest perspective, never a wedge or an arbitrary content hull.
    if max(cosines) > 0.45:
        return None
    corner_quality = 1.0-float(np.mean(cosines))
    rect_area = np.prod(cv2.minAreaRect(quad)[1])
    rectangularity = min(1.0, area/max(float(rect_area), 1.0))
    support, transitions, clipped = [], [], []
    for i in range(4):
        start, end = quad[i], quad[(i+1)%4]
        # Exclude tiny corner rounding from side continuity measurements.
        t = np.linspace(0.06, 0.94, max(32, int(lengths[i])))
        line = start[None, :]*(1-t[:, None])+end[None, :]*t[:, None]
        clipped.append(float(np.mean((line[:, 0] <= 2) | (line[:, 0] >= w-3)
                                     | (line[:, 1] <= 2) | (line[:, 1] >= h-3))) > 0.8)
        normal = np.array([-vectors[i, 1], vectors[i, 0]]) / lengths[i]
        sampled = []
        for offset in (-2, -1, 0, 1, 2):
            pts = line + offset*normal
            xx = np.clip(np.round(pts[:, 0]).astype(int), 0, w-1)
            yy = np.clip(np.round(pts[:, 1]).astype(int), 0, h-1)
            sampled.append(edge_distance[yy, xx])
        support.append(float(np.mean(np.min(sampled, axis=0) <= 1.5)))
        inner, outer = line+4*normal, line-4*normal
        xi=np.clip(inner[:, 0].astype(int), 0, w-1);yi=np.clip(inner[:, 1].astype(int), 0, h-1)
        xo=np.clip(outer[:, 0].astype(int), 0, w-1);yo=np.clip(outer[:, 1].astype(int), 0, h-1)
        delta = np.linalg.norm(lab[yi, xi]-lab[yo, xo], axis=1)
        transitions.append(float(np.median(delta)))
    # Missing a faint side can be tolerated, but disconnected text/face
    # contours generally lack consistent supporting sides and transitions.
    continuity = float(np.mean(support))
    if min(support) < 0.18 or continuity < 0.5:
        return None
    # Nearby scanner scratches can provide weak Canny hits almost anywhere.
    # Each proposed side also needs a sustained perceptual-color transition;
    # three strong sides cannot compensate for an invented fourth side.
    if any(delta < 2.0 and not touches_frame
           for delta, touches_frame in zip(transitions, clipped)):
        return None
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    margin = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    exterior = margin == 0
    inside = mask != 0
    exterior_fraction = float(np.mean(exterior))
    inside_texture = float(np.mean(texture[inside]))
    outside_texture = float(np.mean(texture[exterior])) if np.any(exterior) else 0.0
    # A highly textured discarded region is evidence of real content loss.
    texture_ratio = outside_texture / max(inside_texture, 1.0)
    if exterior_fraction > 0.08 and texture_ratio > 0.85:
        return None
    uniformity = float(np.clip(1.0-texture_ratio, 0, 1))
    separation = float(np.clip(np.mean(transitions)/15.0, 0, 1))
    fraction = area/(w*h)
    score = (2.0*continuity + 0.8*min(support) + rectangularity +
             corner_quality + 0.7*separation + 0.8*uniformity + 1.2*np.sqrt(fraction))
    return {"quad": quad, "area": area, "fraction": fraction,
            "score": float(score), "continuity": continuity,
            "texture_ratio": texture_ratio, "support": support,
            "transitions": transitions}


def _clean_content_box(small: np.ndarray, quad: np.ndarray, frame_limit: float = .12, protect_printed_edges: bool = False) -> tuple[int, int, int, int]:
    """An inscribed rectangle plus sustained paper-to-content transitions.

    Side profiles require a transition across most of the side, so a face,
    caption or local shadow cannot independently become the crop boundary.
    No geometric resampling is performed; slight corner sacrifices are intended.
    """
    h, w = small.shape[:2]
    q = _ordered_quad(quad)
    center = np.mean(q, axis=0)
    left, top = np.min(q, axis=0)
    right, bottom = np.max(q, axis=0)
    # Move inside tilted sides rather than enclosing protruding corners/layers.
    for i in range(4):
        a, b = q[i], q[(i+1)%4]
        if abs(b[0]-a[0]) > abs(b[1]-a[1]):
            if (a[1]+b[1])/2 < center[1]: top = max(top, a[1], b[1])
            else: bottom = min(bottom, a[1], b[1])
        else:
            if (a[0]+b[0])/2 < center[0]: left = max(left, a[0], b[0])
            else: right = min(right, a[0], b[0])
    inset = 2
    l, t = max(0, int(np.ceil(left))+inset), max(0, int(np.ceil(top))+inset)
    r, b = min(w-1, int(np.floor(right))-inset), min(h-1, int(np.floor(bottom))-inset)
    lab = cv2.cvtColor(small.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
    region = lab[t:b+1, l:r+1]
    if min(region.shape[:2]) < 20:
        raise ValueError("Detected content rectangle is too small")
    trims = []
    worn_boundaries = []
    plain_boundaries = []
    for side in range(4):
        plane = region if side < 2 else np.transpose(region, (1, 0, 2))
        if side in (1, 3): plane = plane[::-1]
        depth, span = plane.shape[:2]
        # Avoid worn corners; allow genuine paper frames up to 12% of a side.
        full_plane = plane
        plane = plane[:, int(span*.12):max(int(span*.12)+1, int(span*.88))]
        limit = max(4, int(depth*frame_limit))
        choices = []
        worn_choices = []
        plain_choices = []
        for k in range(3, min(limit, depth-5)):
            outside = np.median(plane[max(0,k-3):k], axis=0)
            inside = np.median(plane[k+1:k+4], axis=0)
            delta = np.linalg.norm(inside-outside, axis=1)
            continuity = float(np.mean(delta > 3))
            jump = float(np.percentile(delta, 65))
            # Empty paper before the transition has little variation down the
            # inward direction, unlike photographic detail or printed lettering.
            strip = plane[:k]
            variation = float(np.median(np.std(strip[:,:,0], axis=0)))
            luminance = strip[:,:,0].astype(np.float32)
            full_strip = full_plane[:k]
            full_luminance = full_strip[:,:,0].astype(np.float32)
            residual = np.abs(full_luminance-cv2.GaussianBlur(full_luminance,(0,0),1.0))
            printed_detail = float(np.mean(residual > 4))
            dark_ink = (full_luminance < np.median(full_luminance)-40).astype(np.uint8)
            _, _, ink_stats, _ = cv2.connectedComponentsWithStats(dark_ink, connectivity=8)
            glyphs = sum(5 <= stat[4] <= 500 and min(stat[2],stat[3]) >= 2
                         for stat in ink_stats[1:])
            paper_color = np.median(full_strip[:,:,1:].reshape(-1,2),axis=0)
            colored_marks = float(np.mean(np.linalg.norm(full_strip[:,:,1:]-paper_color,axis=2)>12))
            # Inspect ALL of the discarded strip: corner logos/captions must
            # not disappear merely because central samples resemble a border.
            pale_paper = (float(np.mean(luminance > 65)) > .8 and variation < 10
                          and (glyphs < 3 or (continuity > .85 and jump > 15))
                          and colored_marks < .005)
            # A major paper frame may contain wear/stacked-page texture.
            # Require a long, strong print boundary and predominantly plain
            # paper; corroboration on the opposite edge is checked below.
            if (protect_printed_edges and k >= max(8, int(depth*.012))
                and continuity >= .9 and jump >= 20 and variation < 10
                and float(np.mean(luminance > 65)) > .9 and colored_marks < .04):
                worn_choices.append((continuity*min(jump,30)-variation*.3, k+2))
            # Faint print against white artwork needs less contrast, but only
            # a corroborated major frame may enable this independent edge.
            if (protect_printed_edges and k >= max(8, int(depth*.012))
                and continuity >= .48 and jump >= 4.5 and variation < 4
                and float(np.mean(luminance > 65)) > .995 and colored_marks < .02):
                plain_choices.append((continuity*min(jump,30)-variation*.3, k+2))
            spatial_spread = float(np.std(np.median(luminance,axis=0)))
            if not pale_paper and spatial_spread > 5:
                continue
            required_continuity = .40 if pale_paper else .65
            if (continuity >= required_continuity and jump >= (3 if pale_paper else 6)
                and (printed_detail < .008 or pale_paper) and variation < max(6, jump*.55)):
                choices.append((continuity*min(jump,30)-variation*.3, k+2))
        trims.append(max(choices, key=lambda choice: choice[1])[1] if choices else 0)
        worn_boundaries.append(worn_choices)
        plain_boundaries.append(plain_choices)
    # Retain the large main rectangle. Only an otherwise unresolved opposite
    # pair can establish a worn paper frame; do not push already accepted edges
    # inward. Each side uses its own strongest transition, not the deepest one.
    corroborated_frame = False
    for first, second in ((0,1), (2,3)):
        if trims[first] or trims[second]: continue
        if not worn_boundaries[first] or not worn_boundaries[second]: continue
        a = max(worn_boundaries[first]); bnd = max(worn_boundaries[second])
        if max(a[1], bnd[1]) <= 2.5*min(a[1], bnd[1]):
            trims[first], trims[second] = a[1], bnd[1]
            corroborated_frame = True
    if corroborated_frame:
        for side, choices in enumerate(plain_boundaries):
            if choices: trims[side] = max(trims[side], max(choices)[1])
    t += trims[0]; b -= trims[1]; l += trims[2]; r -= trims[3]
    if protect_printed_edges:
        # Straightening the crop envelope must not chop a corner caption.
        # Restore groups of glyph-sized dark components on pale, plain paper,
        # rather than restoring all foreground or the complete physical frame.
        ink = (lab[:,:,0] < 40).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        groups = [[], [], [], []]
        for xx, yy, bw, bh, area in stats[1:]:
            if not (8 <= area <= 1000 and min(bw,bh) >= 3): continue
            if cv2.pointPolygonTest(q,(float(xx+bw/2),float(yy+bh/2)),False) < 0: continue
            patch = lab[max(0,yy-4):min(h,yy+bh+4),max(0,xx-4):min(w,xx+bw+4),0]
            if float(np.mean(patch > 65)) < .55: continue
            if t-h*.06 <= yy < t: groups[0].append((xx,yy,bw,bh))
            if b < yy+bh <= b+h*.06: groups[1].append((xx,yy,bw,bh))
            if l-w*.06 <= xx < l: groups[2].append((xx,yy,bw,bh))
            if r < xx+bw <= r+w*.06: groups[3].append((xx,yy,bw,bh))
        if len(groups[0]) >= 3: t = min(t,min(g[1] for g in groups[0])-2)
        if len(groups[1]) >= 3: b = max(b,max(g[1]+g[3] for g in groups[1])+2)
        if len(groups[2]) >= 3: l = min(l,min(g[0] for g in groups[2])-2)
        if len(groups[3]) >= 3: r = max(r,max(g[0]+g[2] for g in groups[3])+2)
    return max(0,l), max(0,t), min(w-1,r), min(h-1,b)


def _plain_surrounding_frame(lab: np.ndarray, outer: np.ndarray, inner: np.ndarray) -> bool:
    """Distinguish a disposable paper ring from a caption-bearing page layout."""
    mask = np.zeros(lab.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(outer).astype(np.int32), 1)
    inset = np.zeros_like(mask)
    cv2.fillConvexPoly(inset, np.round(inner).astype(np.int32), 1)
    inset = cv2.dilate(inset, np.ones((5,5),np.uint8))
    ring = (mask != 0) & (inset == 0)
    if np.count_nonzero(ring) < 20: return False
    colors = lab[ring]
    if float(np.mean(colors[:,0] > 65)) < .75: return False
    paper_chroma = np.median(colors[:,1:],axis=0)
    if float(np.mean(np.linalg.norm(colors[:,1:]-paper_chroma,axis=1)>12)) > .02: return False
    ink = (ring & (lab[:,:,0] < 40)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    glyphs = sum(5 <= stat[4] <= 1000 and min(stat[2],stat[3]) >= 2 for stat in stats[1:])
    return glyphs < 3


def find_outer_item(image: np.ndarray) -> tuple[tuple[int, int, int, int], dict]:
    """Find the main item, then crop its clean usable content rectangle.

    Physical paper is a localization clue, not the final target. A contained
    main image may replace it when supported on all four sides; independent
    side profiles remove frames and secondary layers. Orientation is preserved.
    """
    height, width = image.shape[:2]
    channels = image if image.ndim == 3 else image[:, :, None]
    row_range = np.max(np.max(channels, axis=1).astype(np.int16)-np.min(channels, axis=1), axis=1)
    col_range = np.max(np.max(channels, axis=0).astype(np.int16)-np.min(channels, axis=0), axis=1)
    rows, cols = np.flatnonzero(row_range > 1), np.flatnonzero(col_range > 1)
    if not len(rows) or not len(cols):
        raise ValueError("No usable visual content found")
    x0, x1 = int(cols[0]), int(cols[-1])+1
    y0, y1 = int(rows[0]), int(rows[-1])+1
    if x0 > width*.05 or width-x1 > width*.05: x0, x1 = 0, width
    if y0 > height*.05 or height-y1 > height*.05: y0, y1 = 0, height
    analysis = image[y0:y1, x0:x1]
    ah, aw = analysis.shape[:2]
    scale = min(1., CROP_ANALYSIS_MAX/max(aw, ah))
    small = cv2.resize(analysis, (round(aw*scale), round(ah*scale)), interpolation=cv2.INTER_AREA) if scale < 1 else analysis
    if small.ndim == 2: small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
    edges = _structural_edges(gray, lab)
    edge_distance = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
    texture = np.abs(gray.astype(np.float32)-cv2.GaussianBlur(gray.astype(np.float32), (0,0), 2))
    candidates, seen = [], set()
    sh, sw = gray.shape
    for quad, origin in _boundary_candidates(gray, lab):
        frame_band = max(3, .004*min(sh,sw))
        if (np.min(quad[:,0]) <= frame_band and np.min(quad[:,1]) <= frame_band
            and np.max(quad[:,0]) >= sw-1-frame_band and np.max(quad[:,1]) >= sh-1-frame_band): continue
        signature = tuple(np.round(quad/3).astype(int).ravel())
        if signature in seen: continue
        seen.add(signature)
        result = _score_boundary(quad, lab, edge_distance, texture)
        if result is not None:
            result['origin'] = origin; candidates.append(result)
    # Localize the full item first, avoiding faces and isolated text blocks.
    outer = [c for c in candidates if not any(o['area'] > c['area']*1.04
             and o['continuity'] >= .75 and o['score'] >= c['score']-1
             and all(cv2.pointPolygonTest(o['quad'],tuple(map(float,p)),True)>=-3 for p in c['quad'])
             for o in candidates)]
    if outer:
        best = max(outer, key=lambda c:c['score'])
        # Only a substantial, four-sided image inside an actual paper frame
        # can replace the whole item. Near-full-page text layouts stay whole.
        ratio_min = .68
        nested = [c for c in candidates if ratio_min <= c['area']/best['area'] <= .97
                  and (best['fraction'] <= .85 or _plain_surrounding_frame(lab,best['quad'],c['quad']))
                  and min(c['support']) >= .65 and c['continuity'] >= .8
                  and all(cv2.pointPolygonTest(best['quad'],tuple(map(float,p)),True)>=-2 for p in c['quad'])]
        if nested: best = max(nested,key=lambda c:c['score'])
        quad = best['quad']; score = best['score']; origin = best['origin']
    else:
        # Still produce a crop, with conservative bounds when edge evidence is
        # weak. Report this explicitly rather than silently claiming detection.
        quad = np.array([[0,0],[sw-1,0],[sw-1,sh-1],[0,sh-1]],np.float32)
        score, origin = 0., 'estimated-frame'
    frame_limit = .06 if outer and best['fraction'] > .85 else .12
    l,t,r,b = _clean_content_box(small,quad,frame_limit, bool(outer and best['fraction'] > .85))
    bounds = (int(np.ceil(l*aw/sw))+x0, int(np.ceil(t*ah/sh))+y0,
              int(np.floor((r+1)*aw/sw))-1+x0, int(np.floor((b+1)*ah/sh))-1+y0)
    left,top,right,bottom = bounds
    if (right-left+1)*(bottom-top+1) < width*height*MIN_ITEM_AREA_RATIO:
        raise ValueError("Content crop rejected: implausibly small region")
    return bounds, {'mode':'clean-content','origin':origin,'candidates':len(candidates),
                    'score':score,'coverage':(right-left+1)*(bottom-top+1)/(width*height),
                    'physical_quad':(quad*np.array([aw/sw,ah/sh])+np.array([x0,y0])).tolist(),
                    'side_support':best['support'] if outer else [0.]*4}


def geometric_deskew(image: np.ndarray, detection: dict) -> tuple[np.ndarray, dict]:
    """Fine rotation from independently supported physical sides, never semantics.

    Four supported physical sides, or three long paper-backed print boundaries,
    must agree within a 0.28-degree angular range.
    Ambiguous/perspective/weak rectangles and sub-0.18-degree noise are left alone.
    Native pixel pitch is retained; a single cubic affine rotation expands canvas.
    """
    result = {'angle_ccw':0., 'applied':False, 'reason':'insufficient physical boundary evidence'}
    if detection.get('origin') == 'estimated-frame' or 'physical_quad' not in detection:
        return image, result
    quad = np.asarray(detection['physical_quad'],np.float64)
    vectors = np.roll(quad,-1,axis=0)-quad
    lengths = np.linalg.norm(vectors,axis=1)
    angles = (np.degrees(np.arctan2(vectors[:,1],vectors[:,0]))+45)%90-45
    support = np.asarray(detection.get('side_support',[0.]*4))
    valid = support >= .65
    clusters = [valid & (np.abs(angles-angle)<=.28) for angle in angles[valid]]
    if not clusters: return image,result
    agreed = max(clusters,key=lambda mask:(int(mask.sum()),float(np.sum(lengths[mask]*support[mask]))))
    reason = 'consensus of physical print sides'
    if agreed.sum()<4 or float(np.ptp(angles))>.28:
        # A warped paper outline may surround a straighter printed rectangle.
        # Keep perspective/weak boundaries out of this geometric-only fallback.
        if min(support)<.55 or float(np.ptp(angles))>1.2: return image,result
        from fine_deskew import printed_boundary_angle
        boundary = printed_boundary_angle(image, detection)
        if boundary is None: return image,result
        angle = boundary['angle']
        result.update(side_angles=[line['angle'] for line in boundary['lines']],
                      agreeing_sides=len(boundary['lines']), estimated_angle_ccw=angle,
                      printed_boundary_lines=boundary['lines'])
        reason = 'consensus of long paper-backed printed boundaries'
    else:
        angle = float(np.average(angles[agreed],weights=lengths[agreed]*support[agreed]))
        result.update(side_angles=angles.tolist(), agreeing_sides=int(agreed.sum()), estimated_angle_ccw=angle)
    if not .18 <= abs(angle) <= 3.:
        result['reason']='already straight or outside conservative fine-angle range'
        return image,result
    h,w = image.shape[:2]
    matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,1.)
    cosine,sine=abs(matrix[0,0]),abs(matrix[0,1])
    nw,nh=int(np.ceil(w*cosine+h*sine)),int(np.ceil(h*cosine+w*sine))
    matrix[:,2]+=np.array([(nw-w)/2,(nh-h)/2])
    rotated=cv2.warpAffine(image,matrix,(nw,nh),flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    result.update(angle_ccw=angle,applied=True,reason=reason,
                  matrix=matrix.tolist(),canvas_size=[nw,nh])
    return rotated,result



def preserve_crop_extent(bounds: tuple, previous: tuple, matrix: list) -> tuple[tuple, bool]:
    """Prevent redetection after rotation from jumping to an internal scene edge.

    The prior usable crop is an independent safety reference. If redetection
    removes over 2% from any of its sides, retain its rotated inscribed region.
    This only guards against new content loss; it never expands into scanner bed.
    """
    left,top,right,bottom = previous
    corners = np.array([[left,top,1],[right,top,1],[right,bottom,1],[left,bottom,1]])
    q = corners @ np.asarray(matrix).T
    safe = (int(np.ceil(max(q[0,0],q[3,0]))), int(np.ceil(max(q[0,1],q[1,1]))),
            int(np.floor(min(q[1,0],q[2,0]))), int(np.floor(min(q[2,1],q[3,1]))))
    w,h = safe[2]-safe[0]+1,safe[3]-safe[1]+1
    excessive = (bounds[0]>safe[0]+w*.02 or bounds[1]>safe[1]+h*.02
                 or bounds[2]<safe[2]-w*.02 or bounds[3]<safe[3]-h*.02)
    return (safe,True) if excessive else (bounds,False)


def isolate_photo_from_background(gray: np.ndarray) -> np.ndarray:
    """Compatibility mask for callers; uses the clean main content rectangle."""
    (left, top, right, bottom), _ = find_outer_item(gray)
    mask = np.zeros(gray.shape[:2], np.uint8)
    mask[top:bottom+1, left:right+1] = 255
    return mask


def largest_valid_contour(mask: np.ndarray) -> np.ndarray:
    """Retain full-canvas and near-full-canvas items as legitimate contours."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Item mask is empty.")
    return max(contours, key=cv2.contourArea)


def deskew_to_zero(
    image: np.ndarray, gray: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Step 3: Find the minimum-area rectangle of the main object, calculate
    its skew angle, and rotate (deskew) the image to precisely 0 degrees.
    """
    contour = largest_valid_contour(mask)
    # minAreaRect: ((cx, cy), (width, height), angle)
    # OpenCV angle is in [-90, 0). We convert it to a deskew rotation
    # that brings the long sides of the photo to horizontal.
    (cx, cy), (rect_w, rect_h), angle = cv2.minAreaRect(contour)

    # If the rectangle is "taller than wide" in OpenCV's box, the stored
    # angle is off by 90 degrees relative to the visual photo orientation.
    if rect_w < rect_h:
        angle = angle + 90

    # Already square to the pixel grid: skip warp so 600 DPI samples are untouched.
    if abs(angle) < 0.01:
        return image, gray, mask

    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    # Scale is exactly 1.0 — deskew never downsamples the scan.
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Expand the canvas so corners of the rotated photo are not clipped.
    cos_a = abs(rotation_matrix[0, 0])
    sin_a = abs(rotation_matrix[0, 1])
    new_w = int(height * sin_a + width * cos_a)
    new_h = int(height * cos_a + width * sin_a)
    rotation_matrix[0, 2] += (new_w / 2.0) - center[0]
    rotation_matrix[1, 2] += (new_h / 2.0) - center[1]

    # Cubic resample at native pixel pitch only (no pyramid / no shrink).
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    rotated_gray = cv2.warpAffine(
        gray,
        rotation_matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    # Rotate the isolation mask the same way so edge-scanning ignores bed dirt.
    rotated_mask = cv2.warpAffine(
        mask,
        rotation_matrix,
        (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated, rotated_gray, rotated_mask


def crop_image(
    image: np.ndarray,
    left: int,
    top: int,
    right: int,
    bottom: int,
) -> np.ndarray:
    """Step 6: Crop by integer-pixel slice — no resize, no interpolation."""
    cropped = image[top : bottom + 1, left : right + 1]
    if cropped.size == 0:
        raise ValueError("Crop region is empty; check the source scan.")
    return cropped


def _levels_lut(black: int, white: int, gamma: float) -> np.ndarray:
    """Build a 256-entry LUT for Photopea/Photoshop Input Levels."""
    # normalized = (v - black) / (white - black), then gamma as 1/gamma
    # (gamma < 1 darkens midtones, matching Levels gamma 0.90–0.95).
    x = np.arange(256, dtype=np.float32)
    span = max(float(white - black), 1.0)
    t = np.clip((x - black) / span, 0.0, 1.0)
    y = np.round(255.0 * np.power(t, 1.0 / gamma))
    return np.clip(y, 0, 255).astype(np.uint8)


def _lab_planes(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float Lab avoids repeated 8-bit color-conversion quantization."""
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    return lightness * 2.55, a, b


def _from_lab(lightness: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lab = cv2.merge([lightness / 2.55, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255.0


def levels_settings(lightness: np.ndarray) -> tuple[int, int, float]:
    """Reference ranges are preferences, never mandatory clipping floors.

    Use the outer 0.1% tails with headroom; protect already occupied tails.
    Reduce darkening on dark images and preserve near-flat originals.
    """
    low, median, high = np.percentile(lightness, [0.1, 50, 99.9])
    if high - low < 20:
        return 0, 255, 1.0
    black = int(max(0, min(LEVELS_BLACK_MAX, np.floor(low) - 2)))
    white = int(min(255, max(LEVELS_WHITE_MIN, np.ceil(high) + 2)))
    gamma = float(np.interp(median, [70, 120, 190], [1.0, 0.95, 0.90]))
    return black, white, gamma


def apply_levels(image: np.ndarray) -> np.ndarray:
    """Adaptive input Levels on lightness, preserving original chroma."""
    lightness, a, b = _lab_planes(image)
    black, white, gamma = levels_settings(lightness)
    t = np.clip((lightness - black) / (white - black), 0.0, 1.0)
    adjusted = 255.0 * np.power(t, 1.0 / gamma)
    return _from_lab(adjusted, a, b)


def _nlm_plane(plane: np.ndarray) -> np.ndarray:
    """Full-resolution NL-Means on the filter's required 8-bit plane."""
    plane8 = np.clip(np.round(plane), 0, 255).astype(np.uint8)
    return cv2.fastNlMeansDenoising(
        plane8, None, h=float(DENOISE_STRENGTH),
        templateWindowSize=DENOISE_TEMPLATE_WINDOW,
        searchWindowSize=DENOISE_SEARCH_WINDOW,
    ).astype(np.float32)


def denoise_scan(image: np.ndarray) -> np.ndarray:
    """Retain h=6, small windows and 50% original detail.

    Only lightness is filtered; original color and scanner tint survive.
    Float blending avoids rounding the entire image between stages.
    """
    lightness, a, b = _lab_planes(image)
    filtered = _nlm_plane(lightness)
    lightness = (DENOISE_DETAIL_PRESERVE * lightness
                 + (1.0 - DENOISE_DETAIL_PRESERVE) * filtered)
    return _from_lab(lightness, a, b)


def _softness_t(image: np.ndarray) -> float:
    """Heuristic 0=crisp, 1=soft; mild preblur limits noise-driven sharpness."""
    luma = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)
    luma = cv2.GaussianBlur(luma, (3, 3), 0.5)
    focus = float(cv2.Laplacian(luma, cv2.CV_32F).var())
    return float(1.0 - np.clip((focus - 40.0) / 220.0, 0.0, 1.0))


def sharpening_settings(softness: float) -> tuple[float, float]:
    t = float(np.clip(softness, 0.0, 1.0))
    return (USM_AMOUNT_MIN + (USM_AMOUNT_MAX - USM_AMOUNT_MIN) * t,
            USM_RADIUS_MIN + (USM_RADIUS_MAX - USM_RADIUS_MIN) * t)


def apply_unsharp_mask(image: np.ndarray, softness: float) -> np.ndarray:
    """Adaptive luminance sharpening with noise threshold and halo limits.

    A conservative Gaussian USM approximation, not Photopea's proprietary
    Smart Sharpen filter. Local extrema constrain artificial edge overshoot.
    """
    amount, radius = sharpening_settings(softness)
    lightness, a, b = _lab_planes(image)
    blurred = cv2.GaussianBlur(lightness, (0, 0), sigmaX=radius, sigmaY=radius)
    detail = lightness - blurred
    # Soft threshold suppresses amplification of tiny noise differences.
    detail = np.sign(detail) * np.maximum(np.abs(detail) - 1.0, 0.0)
    sharp = lightness + amount * np.clip(detail, -8.0, 8.0)
    kernel = np.ones((3, 3), dtype=np.uint8)
    lower = cv2.erode(lightness, kernel)
    upper = cv2.dilate(lightness, kernel)
    sharp = np.clip(sharp, lower, upper)
    return _from_lab(sharp, a, b)


def _is_monochrome(image: np.ndarray) -> bool:
    """Classify nearly neutral scans without one outlier changing the result."""
    spread = np.max(image, axis=2) - np.min(image, axis=2)
    return float(np.percentile(spread, 99)) <= MONOCHROME_CHANNEL_TOLERANCE


def grain_sigma(softness: float) -> float:
    # Interpret 2–3% as a uniform-noise half-range; Gaussian uses equivalent
    # standard deviation, then a light blend to keep visible grain subtle.
    amount = GRAIN_AMOUNT_MIN + (GRAIN_AMOUNT_MAX - GRAIN_AMOUNT_MIN) * softness
    return float(255.0 * amount / np.sqrt(3.0) * 0.5)


def add_film_grain(
    image: np.ndarray, softness: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Shared luminance grain for neutral and color scans; no color speckles.

    Fade noise near tonal endpoints to protect deep shadows and highlights.
    Optional RNG supports reproducible verification.
    """
    rng = np.random.default_rng() if rng is None else rng
    luma = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)
    envelope = np.clip(np.minimum(luma, 255.0 - luma) / 32.0, 0.0, 1.0)
    noise = rng.normal(0.0, grain_sigma(softness), luma.shape).astype(np.float32)
    return np.clip(image + (noise * envelope)[:, :, None], 0.0, 255.0)


def postprocess(image: np.ndarray) -> np.ndarray:
    """Native dimensions; floating-point enhancements, one final quantization."""
    lightness, _, _ = _lab_planes(image)
    black, white, gamma = levels_settings(lightness)
    image = apply_levels(image)
    image = denoise_scan(image)
    softness = _softness_t(image)
    amount, radius = sharpening_settings(softness)
    image = apply_unsharp_mask(image, softness)
    image = add_film_grain(image, softness)
    print(f"Levels: black={black}, gamma={gamma:.4f}, white={white}; "
          f"denoise h={DENOISE_STRENGTH}, original={DENOISE_DETAIL_PRESERVE:.0%}; "
          f"softness={softness:.4f}, sharpening={amount:.1%}/{radius:.3f}px; "
          f"luminance grain sigma={grain_sigma(softness):.3f}")
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def _dpi_exif() -> Image.Exif:
    """IFD0 resolution tags: 600 dpi, unit = inches."""
    exif = Image.Exif()
    exif[Base.ResolutionUnit] = 2  # 2 = inches
    exif[Base.XResolution] = IFDRational(OUTPUT_DPI, 1)
    exif[Base.YResolution] = IFDRational(OUTPUT_DPI, 1)
    return exif


def _jpeg_bytes(pil: Image.Image, quality: int, exif: Image.Exif) -> bytes:
    """Encode JPEG at the given quality; pixels and 600 DPI are unchanged."""
    buf = io.BytesIO()
    pil.save(
        buf,
        format="JPEG",
        quality=quality,
        subsampling=0,
        optimize=True,
        dpi=(OUTPUT_DPI, OUTPUT_DPI),
        exif=exif,
    )
    return buf.getvalue()


def _jpeg_under_size_limit(pil: Image.Image, exif: Image.Exif) -> bytes:
    """
    Start at quality=100. If the payload reaches 15,000,000 bytes,
    walk quality downward and keep the highest quality that fits.
    Dimensions change only if even quality 1 cannot meet the cap.
    """
    original = pil
    while True:
        # One-point steps guarantee the highest fitting integer quality,
        # even if encoded sizes are not perfectly monotonic.
        for quality in range(100, 0, -1):
            data = _jpeg_bytes(pil, quality, exif)
            if len(data) < MAX_OUTPUT_BYTES:
                print(f"JPEG quality={quality}, bytes={len(data):,}, "
                      f"dimensions={pil.width}x{pil.height}")
                return data
        if pil.width == 1 and pil.height == 1:
            raise ValueError("JPEG headers alone exceed the configured size limit.")
        # Every quality failed. Any fallback resize starts from the original
        # pixel buffer, avoiding accumulated resampling or JPEG generations.
        scale = min(0.99, np.sqrt((MAX_OUTPUT_BYTES - 1) / len(data)) * 0.98)
        size = (max(1, int(pil.width * scale)), max(1, int(pil.height * scale)))
        pil = original.resize(size, Image.Resampling.LANCZOS)
        print(f"Even JPEG quality 1 exceeded the cap; required dimensions: {size}")


def save_image(image: np.ndarray, output_path: str) -> None:
    """
    Write the processed array 1:1 (no resample) and embed 600×600 DPI
    in the container headers (JFIF/EXIF for JPEG, pHYs for PNG, TIFF tags).
    JPEG uses 4:4:4 (subsampling=0). If the JPEG is over 15 MB, quality
    is lowered first; dimensions shrink only if quality 1 cannot fit.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    ext = Path(output_path).suffix.lower()
    dpi = (OUTPUT_DPI, OUTPUT_DPI)

    try:
        if ext in {".jpg", ".jpeg"}:
            payload = _jpeg_under_size_limit(pil, _dpi_exif())
            Path(output_path).write_bytes(payload)
            return

        kwargs: dict = {"dpi": dpi}
        if ext in {".tif", ".tiff"}:
            kwargs.update({"compression": "tiff_lzw", "exif": _dpi_exif()})
        elif ext == ".webp":
            kwargs.update({"quality": 100, "exact": True, "exif": _dpi_exif()})
        elif ext == ".png":
            kwargs["compress_level"] = 6
        else:
            kwargs["exif"] = _dpi_exif()
        pil.save(output_path, **kwargs)
    except OSError as exc:
        raise IOError(f"Failed to write cropped image: {output_path}") from exc


def auto_crop(input_path: str, output_path: str, orientation: str = 'auto') -> dict:
    """Run the full auto-crop pipeline on one scanned photo."""
    if Path(input_path).resolve() == Path(output_path).resolve():
        raise ValueError("Output must differ from the original input file.")
    if Path(output_path).exists() and Path(input_path).samefile(output_path):
        raise ValueError("Output points to the original input file.")
    # 1 — Load and convert to grayscale.
    image, gray = load_and_grayscale(input_path)

    # Detect physical geometry before an inscribed crop can discard tilted corners.
    bounds, detection = find_outer_item(image)
    image, deskew = geometric_deskew(image, detection)
    if deskew['applied']:
        previous_bounds = bounds
        bounds, detection = find_outer_item(image)
        bounds, detection['extent_guard'] = preserve_crop_extent(bounds, previous_bounds, deskew['matrix'])
    print(f"Geometric deskew: {deskew['angle_ccw']:.4f} degrees CCW; {deskew['reason']}")
    left, top, right, bottom = bounds
    print(f"Crop: {bounds}; mode={detection['mode']}, "
          f"candidates={detection['candidates']}, score={detection['score']:.3f}")
    cropped = crop_image(image, left, top, right, bottom)
    evidence = orientation_evidence(cropped)
    upright = choose_orientation(evidence, orientation, cropped)
    # Right-angle transpose changes neither pixel values nor pixel pitch.
    # Semantics choose only 0/90/180/270; fine angle came solely from geometry.
    cropped = np.ascontiguousarray(np.rot90(cropped, upright['ccw']//90))
    cropped, refinement = refine_crop_edges(cropped, upright['protected'])
    print(f"Orientation: {upright['ccw']} degrees CCW; {upright['reason']}; "
          f"needs_review={upright['needs_review']}; edge refinement={refinement['bounds']}")
    finished = postprocess(cropped)
    save_image(finished, output_path)
    return {'crop':detection, 'source_bounds':bounds, 'deskew':deskew,
            'bounds_coordinate_space':'deskewed-canvas' if deskew['applied'] else 'source',
            'orientation':upright,
            'orientation_candidates':evidence, 'refinement':refinement,
            'processed_dimensions':(cropped.shape[1],cropped.shape[0])}


def resolve_runtime_paths(input_path: str, output_path: str | None) -> tuple[Path, Path]:
    """Resolve CLI filenames in the separated input/output folders."""
    source = Path(input_path).expanduser()
    if not source.is_absolute():
        source = DEFAULT_INPUT_DIR / source
    source = source.resolve()
    target = Path(output_path).expanduser() if output_path else Path(source.stem + '_final.jpg')
    if not target.is_absolute():
        target = DEFAULT_OUTPUT_DIR / target
    target = target.resolve()
    if target.is_relative_to(DEFAULT_INPUT_DIR.resolve()):
        raise ValueError('Outputs must be separate from LC INPUT; original inputs are protected.')
    if source == target or (target.exists() and source.samefile(target)):
        raise ValueError('Output must differ from the original input file.')
    if not source.is_file():
        raise FileNotFoundError(f'Input image is missing: {source}')
    target.parent.mkdir(parents=True, exist_ok=True)
    return source, target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop clean content, correct upright orientation, and enhance a scanned vintage item."
    )
    parser.add_argument("input", help="Filename in Desktop/LC INPUT, or an absolute image path")
    parser.add_argument('--orientation', choices=['auto','0','90','180','270'], default='auto',
                        help='Upright correction in counterclockwise degrees; use a reviewed choice for ambiguous scenes')
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output filename in Desktop/LC OUTPUT, or an absolute path (default: <input stem>_final.jpg)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        source, target = resolve_runtime_paths(args.input, args.output)
        auto_crop(str(source), str(target), args.orientation)
        print(f"Saved cropped photo to {target}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
