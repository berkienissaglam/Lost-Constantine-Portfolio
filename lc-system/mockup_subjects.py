"""Local NanoDet decoder, adapted from Apache-2.0 OpenCV Zoo (../licenses/Apache-2.0.txt).
Outputs are paired by tensor shape: OpenCV 5 changes their iteration order.
"""
from pathlib import Path
import hashlib
import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_SHA256 = '4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186'

class SubjectDetector:
    def __init__(self, model):
        data = Path(model).read_bytes()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError('Mockup subject model checksum mismatch')
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))

    def infer(self, image):
        fitted = ImageOps.contain(image, (416, 416))
        dx, dy = (416-fitted.width)//2, (416-fitted.height)//2
        padded = Image.new('RGB', (416, 416)); padded.paste(fitted, (dx, dy))
        bgr = np.asarray(padded, dtype=np.float32)[:, :, ::-1].copy()
        bgr = (bgr-np.array([103.53,116.28,123.675], np.float32))/np.array([57.375,57.12,58.395], np.float32)
        self.net.setInput(cv2.dnn.blobFromImage(bgr))
        tensors = [p.reshape(-1, p.shape[-1]) for p in self.net.forward(self.net.getUnconnectedOutLayersNames())]
        scores_by_n = {len(p): p for p in tensors if p.shape[-1] == 80}
        regressions = {len(p): p for p in tensors if p.shape[-1] == 32}
        if set(scores_by_n) != {2704,676,169} or set(regressions) != set(scores_by_n):
            raise ValueError('Unexpected NanoDet output tensors')
        boxes, scores, classes = [], [], []
        for n, score in scores_by_n.items():
            side = round(n**.5); stride = 416//side
            y, x = np.mgrid[:side,:side]
            anchors = np.column_stack((x.ravel(),y.ravel()))*stride + (stride-1)*.5
            reg = regressions[n].reshape(-1,8)
            exp = np.exp(reg-reg.max(axis=1,keepdims=True))
            distance = (exp/exp.sum(axis=1,keepdims=True) @ np.arange(8)).reshape(-1,4)*stride
            for i in np.flatnonzero(score.max(axis=1) >= .30):
                a = anchors[i]; v = distance[i]
                box = np.clip([a[0]-v[0],a[1]-v[1],a[0]+v[2],a[1]+v[3]],0,416)
                boxes.append(box); scores.append(float(score[i].max())); classes.append(int(score[i].argmax()))
        result = []
        for label in set(classes):
            indices = [i for i,c in enumerate(classes) if c == label]
            wh = [[boxes[i][0],boxes[i][1],boxes[i][2]-boxes[i][0],boxes[i][3]-boxes[i][1]] for i in indices]
            chosen = cv2.dnn.NMSBoxes(wh,[scores[i] for i in indices],.30,.55)
            for j in np.asarray(chosen).ravel():
                i = indices[int(j)]; b = boxes[i]
                box = [max(0.,(b[0]-dx)/fitted.width),max(0.,(b[1]-dy)/fitted.height),
                       min(1.,(b[2]-dx)/fitted.width),min(1.,(b[3]-dy)/fitted.height)]
                if box[2] > box[0] and box[3] > box[1]:
                    result.append({'box':box,'confidence':scores[i],'class_id':label})
        return result
