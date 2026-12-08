#!/usr/bin/env python3
"""Find the printed sheet in each photo and warp it to a flat, straight rectangle."""
import os, sys, json, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RAW, OUT = os.path.join(HERE, "illustrations", "raw"), os.path.join(HERE, "illustrations")
CORNERS_FILE = os.path.join(HERE, "illustrations", "corners.json")


def order(pts):
    pts = np.array(pts, dtype=np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def detect(img, day):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    if day == 4:                                   # blue construction paper
        mask = ((h > 95) & (h < 125) & (s > 25) & (v > 110)).astype(np.uint8) * 255
    else:                                          # bright white printer paper
        mask = ((v > 205) & (s < 28)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.1, 40):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return order(ap.reshape(4, 2))
    x, y, w, hh = cv2.boundingRect(c)
    return order([(x, y), (x + w, y), (x + w, y + hh), (x, y + hh)])


def warp(img, q):
    w = int(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))
    M = cv2.getPerspectiveTransform(q, np.array([(0, 0), (w, 0), (w, h), (0, h)], np.float32))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC)


if __name__ == "__main__":
    manual = json.load(open(CORNERS_FILE)) if os.path.exists(CORNERS_FILE) else {}
    found = {}
    for day in range(1, 13):
        img = cv2.imread(os.path.join(RAW, f"day{day:02d}.jpg"))
        q = order(manual[str(day)]) if str(day) in manual else detect(img, day)
        found[day] = q.tolist()
        flat = warp(img, q)
        cv2.imwrite(os.path.join(OUT, f"day{day:02d}.jpg"), flat, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if len(sys.argv) > 1:                       # debug overlay
            dbg = img.copy()
            cv2.polylines(dbg, [q.astype(int)], True, (0, 0, 255), 8)
            cv2.imwrite(os.path.join(sys.argv[1], f"ov{day:02d}.jpg"), cv2.resize(dbg, (800, 600)))
    print(json.dumps({k: [[round(a) for a in p] for p in v] for k, v in found.items()}))
