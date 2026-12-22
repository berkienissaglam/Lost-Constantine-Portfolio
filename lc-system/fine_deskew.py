"""Fine-angle evidence from long printed boundaries backed by plain paper.

Analysis only: never crop, rotate, enhance, inspect faces or interpret text.
Called only when the existing physical quad is supported but not precise enough.
"""
import cv2, numpy as np

def printed_boundary_angle(image, detection):
    h, w = image.shape[:2]
    scale = min(1.0, 1600 / max(h, w))
    im = cv2.resize(image, (round(w * scale), round(h * scale))) if scale < 1 else image
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    sh, sw = gray.shape
    q = np.asarray(detection['physical_quad']) * scale
    l, t = q.min(axis=0)
    r, b = q.max(axis=0)
    bw, bh = (r - l, b - t)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0.8), 30, 90)
    yy, xx = np.indices(edges.shape)
    edges[(xx < l + 4) | (xx > r - 4) | (yy < t + 4) | (yy > b - 4)] = 0
    edges[(xx > l + bw * 0.22) & (xx < r - bw * 0.22) & (yy > t + bh * 0.22) & (yy < b - bh * 0.22)] = 0
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, 60, minLineLength=int(min(bw, bh) * 0.3), maxLineGap=int(min(bw, bh) * 0.04))
    records = []
    if lines is None:
        return None
    for raw in lines.reshape(-1, 4):
        x1, y1, x2, y2 = raw
        dx, dy = (float(x2 - x1), float(y2 - y1))
        length = np.hypot(dx, dy)
        angle = (np.degrees(np.arctan2(dy, dx)) + 45) % 90 - 45
        if not 0.18 <= abs(angle) <= 3:
            continue
        horizontal = abs(dx) > abs(dy)
        mx, my = ((x1 + x2) / 2, (y1 + y2) / 2)
        if horizontal:
            side = 0 if my < (t + b) / 2 else 2
            pos = (my - t) / bh
            if 0.22 < pos < 0.78 or length < 0.55 * bw:
                continue
        else:
            side = 3 if mx < (l + r) / 2 else 1
            pos = (mx - l) / bw
            if 0.22 < pos < 0.78 or length < 0.55 * bh:
                continue
        points = np.linspace([x1, y1], [x2, y2], max(50, int(length)))
        normal = np.array([-dy, dx]) / length
        if np.dot(normal, np.array([mx, my]) - np.array([(l + r) / 2, (t + b) / 2])) < 0:
            normal = -normal
        available = [my - t, r - mx, b - my, mx - l][side]
        outside = points + normal * min(max(8, min(bw, bh) * 0.035), max(3, available * 0.5))
        ix = np.rint(points[:, 0]).astype(int).clip(0, sw - 1)
        iy = np.rint(points[:, 1]).astype(int).clip(0, sh - 1)
        ox = np.rint(outside[:, 0]).astype(int).clip(0, sw - 1)
        oy = np.rint(outside[:, 1]).astype(int).clip(0, sh - 1)
        support = float(np.mean(distance[iy, ix] < 2.5))
        paper = gray[oy, ox]
        if support < 0.75 or np.median(paper) < 130 or np.percentile(paper, 90) - np.percentile(paper, 10) > 65:
            continue
        records.append(dict(angle=float(angle), side=side, length=float(length), support=support, line=raw.tolist()))
    accepted = []
    for record in records:
        cluster = [x for x in records if 0 <= x['angle'] - record['angle'] <= 0.28]
        sides = {x['side'] for x in cluster}
        if len(sides) < 3:
            continue
        per_side = [max((x for x in cluster if x['side'] == side), key=lambda x: x['length']) for side in sides]
        angle = float(np.average([x['angle'] for x in per_side], weights=[x['length'] * x['support'] for x in per_side]))
        accepted.append((sum((x['length'] for x in per_side)), angle, per_side))
    if not accepted:
        return None
    best = max(accepted, key=lambda x: x[0])
    return {'angle': best[1], 'lines': best[2]}
