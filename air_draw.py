"""AIR DRAWING: draw in the air with your finger, and the AI cleans up your shapes.

    python air_draw.py                      # webcam
    python air_draw.py --record out.mp4     # also save a clean recording for the reel
    python air_draw.py --source clip.mov --record out.mp4   # run on a phone video instead

Gestures (one hand):
    index finger up            draw (neon line follows your fingertip)
    index + middle up          pen up: move without drawing; hover a colour at the top to pick it
    open hand, held 1 second   clear the canvas
Keys: S toggle shape snapping | C clear | H hide hand skeleton | P save PNG | Q/ESC quit

Shape snapping: when you lift the pen, a rough circle, triangle, rectangle or line gets replaced
with a perfect one.
"""
import argparse
import math
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from cvkit import YELLOW, WHITE, Recorder, Source, model_path, put_text, show

PALETTE = [("YELLOW", YELLOW), ("CYAN", (255, 229, 0)), ("PINK", (216, 79, 255)), ("GREEN", (120, 255, 80)),
           ("WHITE", WHITE)]
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def fingers_up(p):
    """Which of [thumb, index, middle, ring, pinky] are extended. p: (21, 2) pixel coords."""
    wrist = p[0]
    d = lambda a: np.linalg.norm(p[a] - wrist)
    up = [d(4) > d(3) * 1.05 and np.linalg.norm(p[4] - p[17]) > np.linalg.norm(p[2] - p[17])]
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        up.append(d(tip) > d(pip) * 1.1)
    return up


def snap(points):
    """Turn a rough stroke into a clean shape. Returns ('circle', (c, r)) / ('poly', pts) / ('line', pts) / None."""
    pts = np.array(points, np.float32)
    if len(pts) < 8:
        return None
    perim = cv2.arcLength(pts, False)
    if perim < 60:
        return None
    closed = np.linalg.norm(pts[0] - pts[-1]) < 0.25 * perim
    if not closed:
        # straight line? every point close to the chord
        a, b = pts[0], pts[-1]
        ab = b - a
        if np.linalg.norm(ab) > 0.85 * perim:
            return "line", np.int32([a, b])
        return None
    hull = cv2.convexHull(pts)
    area = cv2.contourArea(hull)
    (cx, cy), r = cv2.minEnclosingCircle(pts)
    approx = cv2.approxPolyDP(hull, 0.06 * cv2.arcLength(hull, True), True)
    if len(approx) == 3:
        return "poly", approx.reshape(-1, 2).astype(np.int32)
    if len(approx) == 4:
        box = cv2.boxPoints(cv2.minAreaRect(pts))
        return "poly", box.astype(np.int32)
    if area / (math.pi * r * r + 1e-6) > 0.6:
        return "circle", ((int(cx), int(cy)), int(r))
    return None


def glow(canvas):
    """Neon look: the strokes plus two blurred copies of themselves."""
    g1 = cv2.GaussianBlur(canvas, (0, 0), 6)
    g2 = cv2.GaussianBlur(canvas, (0, 0), 18)
    return cv2.add(canvas, cv2.add(g1, g2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video file instead of the webcam")
    ap.add_argument("--record", help="save the output to this mp4")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--thickness", type=int, default=8)
    args = ap.parse_args()

    src = Source(args.source, args.cam)
    opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=model_path("hand_landmarker.task")),
                                        running_mode=vision.RunningMode.VIDEO, num_hands=1,
                                        min_hand_detection_confidence=0.6, min_tracking_confidence=0.5)
    det = vision.HandLandmarker.create_from_options(opts)
    rec = Recorder(args.record, src.fps)

    canvas = None
    color_i, snapping, show_hand = 0, True, True
    stroke, smooth, palm_since, last_ts = [], None, None, -1
    flash = None                                    # (text, until) for "CIRCLE" etc.
    while True:
        frame, ts = src.read()
        if frame is None:
            break
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts
        now = ts / 1000                              # video time, so file mode behaves like live
        h, w = frame.shape[:2]
        if canvas is None:
            canvas = np.zeros_like(frame)
        u = w / 1280
        th = max(2, int(args.thickness * u))
        color = PALETTE[color_i][1]

        res = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
        mode = "none"
        tip = None
        if res.hand_landmarks:
            p = np.array([[l.x * w, l.y * h] for l in res.hand_landmarks[0]], np.float32)
            up = fingers_up(p)
            raw = p[8]
            smooth = raw if smooth is None else smooth + 0.5 * (raw - smooth)
            tip = tuple(int(v) for v in smooth)
            if all(up[1:]):
                mode = "palm"
            elif up[1] and up[2]:
                mode = "hover"
            elif up[1]:
                mode = "draw"
            if show_hand:
                for a, b in HAND:
                    cv2.line(frame, tuple(p[a].astype(int)), tuple(p[b].astype(int)), WHITE, max(1, int(2 * u)), cv2.LINE_AA)
                for q in p:
                    cv2.circle(frame, tuple(q.astype(int)), max(2, int(3 * u)), WHITE, -1, cv2.LINE_AA)
        else:
            smooth = None

        # pen logic
        if mode == "draw" and tip is not None:
            if stroke:
                cv2.line(canvas, stroke[-1], tip, color, th, cv2.LINE_AA)
            stroke.append(tip)
        elif stroke:                                 # pen lifted: try to snap the stroke
            shape = snap(stroke) if snapping else None
            if shape:
                kind, geo = shape
                pts = np.array(stroke)
                x0, y0 = np.maximum(pts.min(0) - th * 2, 0)
                x1, y1 = pts.max(0) + th * 2
                canvas[y0:y1, x0:x1] = 0             # erase the rough version
                if kind == "circle":
                    cv2.circle(canvas, geo[0], geo[1], color, th, cv2.LINE_AA)
                    name = "CIRCLE"
                elif kind == "line":
                    cv2.line(canvas, tuple(geo[0]), tuple(geo[1]), color, th, cv2.LINE_AA)
                    name = "LINE"
                else:
                    cv2.polylines(canvas, [geo], True, color, th, cv2.LINE_AA)
                    name = "TRIANGLE" if len(geo) == 3 else "RECTANGLE"
                flash = (name, now + 0.9)
            stroke = []

        # open palm held = clear
        if mode == "palm":
            palm_since = palm_since or now
            if now - palm_since > 1.0:
                canvas[:] = 0
                flash = ("CLEARED", now + 0.7)
                palm_since = None
        else:
            palm_since = None

        # palette at the top
        sw = int(90 * u)
        x0 = w // 2 - len(PALETTE) * sw // 2
        for i, (_, c) in enumerate(PALETTE):
            cx, cy = x0 + i * sw + sw // 2, int(52 * u)
            r = int(24 * u) if i != color_i else int(32 * u)
            cv2.circle(frame, (cx, cy), r, c, -1, cv2.LINE_AA)
            if i == color_i:
                cv2.circle(frame, (cx, cy), r + int(5 * u), WHITE, max(2, int(3 * u)), cv2.LINE_AA)
            if mode == "hover" and tip is not None and abs(tip[0] - cx) < sw // 2 and tip[1] < int(100 * u):
                color_i = i

        out = cv2.add(frame, glow(canvas))
        if tip is not None:
            if mode == "draw":
                cv2.circle(out, tip, th + int(4 * u), color, -1, cv2.LINE_AA)
            elif mode == "hover":
                cv2.circle(out, tip, th + int(8 * u), color, max(2, int(3 * u)), cv2.LINE_AA)
            elif mode == "palm" and palm_since:
                k = min(1.0, (now - palm_since) / 1.0)
                cv2.ellipse(out, tip, (int(40 * u), int(40 * u)), -90, 0, int(360 * k), WHITE, max(3, int(5 * u)), cv2.LINE_AA)
        if flash and now < flash[1]:
            put_text(out, flash[0], (w // 2, int(h * 0.82)), int(64 * u), YELLOW)
        if not snapping:
            put_text(out, "SNAP OFF", (int(20 * u), h - int(30 * u)), int(22 * u), WHITE, anchor="ls", mono=True)

        rec.write(out)
        k = show("AIR DRAWING  (Q to quit)", out, src.live)
        if k in (27, ord("q")):
            break
        if k == ord("c"):
            canvas[:] = 0
        elif k == ord("s"):
            snapping = not snapping
        elif k == ord("h"):
            show_hand = not show_hand
        elif k == ord("p"):
            name = time.strftime("drawing-%H%M%S.png")  # keep
            cv2.imwrite(name, glow(canvas))
            print("saved", name)
    src.release()
    rec.close()
    det.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
