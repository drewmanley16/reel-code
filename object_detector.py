"""OBJECT DETECTOR: everything the camera sees gets outlined, labelled and counted, live.
Uses YOLO11 segmentation (80 everyday object types: people, laptops, cups, phones, cars, chairs...).

    python object_detector.py                         # webcam
    python object_detector.py --source walk.mov --record out.mp4   # phone video of you walking around
    python object_detector.py --only person cup laptop  # just these

Keys: M masks on/off | B boxes on/off | Q/ESC quit
"""
import argparse
import time
from collections import Counter

import cv2
import numpy as np

from cvkit import YELLOW, Recorder, Source, model_path, put_text, show

# bright colours, one per object type (BGR)
PALETTE = [(255, 229, 0), (216, 79, 255), (120, 255, 80), (160, 247, 247), (255, 160, 60), (90, 120, 255),
           (255, 90, 160), (60, 220, 255), (200, 255, 160), (255, 255, 255)]


def corner_box(img, box, col, th):
    x1, y1, x2, y2 = map(int, box)
    L = max(8, int(0.22 * min(x2 - x1, y2 - y1)))
    for (ax, ay), (dx, dy) in [((x1, y1), (1, 1)), ((x2, y1), (-1, 1)), ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))]:
        cv2.line(img, (ax, ay), (ax + dx * L, ay), col, th, cv2.LINE_AA)
        cv2.line(img, (ax, ay), (ax, ay + dy * L), col, th, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video file instead of the webcam")
    ap.add_argument("--record", help="save the output to this mp4")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--model", default="yolo11s-seg.pt", help="yolo11n-seg.pt is faster, yolo11m-seg.pt is more accurate")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--only", nargs="*", help="only these object names, e.g. person cup laptop")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from ultralytics import YOLO
    import os
    local = model_path(args.model)
    model = YOLO(local if os.path.exists(local) else args.model)
    names = model.names
    classes = None
    if args.only:
        lookup = {v: k for k, v in names.items()}
        bad = [n for n in args.only if n not in lookup]
        if bad:
            raise SystemExit(f"Unknown object names: {bad}. Options: {', '.join(names.values())}")
        classes = [lookup[n] for n in args.only]
    device = args.device
    if device is None:
        import torch
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    src = Source(args.source, args.cam)
    rec = Recorder(args.record, src.fps)
    masks_on, boxes_on = True, True
    fps_s, t_prev = None, time.time()
    seen_ids = set()
    while True:
        frame, ts = src.read()
        if frame is None:
            break
        h, w = frame.shape[:2]
        u = max(w, h) / 1280
        th = max(2, int(3 * u))
        r = model.track(frame, persist=True, conf=args.conf, classes=classes, verbose=False, device=device,
                        tracker="bytetrack.yaml")[0]
        out = frame.copy()
        counts = Counter()
        tags = []
        if r.boxes is not None and len(r.boxes):
            cls = r.boxes.cls.int().tolist()
            confs = r.boxes.conf.tolist()
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(cls)
            polys = r.masks.xy if (r.masks is not None and masks_on) else [None] * len(cls)
            fill = out.copy()
            for c, cf, box, tid, poly in zip(cls, confs, boxes, ids, polys):
                col = PALETTE[c % len(PALETTE)]
                counts[names[c]] += 1
                if tid is not None:
                    seen_ids.add((c, tid))
                if poly is not None and len(poly) >= 3:
                    pts = poly.astype(np.int32)
                    cv2.fillPoly(fill, [pts], col)
                    cv2.polylines(out, [pts], True, col, th, cv2.LINE_AA)
                if boxes_on:
                    corner_box(out, box, col, th)
                tags.append((int(box[0]), int(box[1]), f"{names[c]} {cf:.2f}", col))
            out = cv2.addWeighted(fill, 0.35, out, 0.65, 0) if masks_on else out
        for x, y, text, col in tags:
            put_text(out, text.upper(), (x, max(y - 6, int(20 * u))), int(18 * u), (15, 15, 15), anchor="lb",
                     mono=True, bg=col)

        # HUD: what's in view right now
        now = time.time()
        inst = 1 / max(now - t_prev, 1e-3)
        t_prev = now
        fps_s = inst if fps_s is None else fps_s * 0.9 + inst * 0.1
        rows = counts.most_common(6)
        x, y = int(24 * u), int(28 * u)
        put_text(out, f"● OBJECTS IN VIEW  {sum(counts.values()):02d}", (x, y), int(22 * u), YELLOW, anchor="lt", mono=True)
        for i, (n, k) in enumerate(rows):
            put_text(out, f"{n.upper():<14}{k:>3}", (x, y + int(32 * u) * (i + 1)), int(20 * u), (255, 255, 255),
                     anchor="lt", mono=True)
        if src.live:
            put_text(out, f"{fps_s:4.1f} FPS", (w - int(24 * u), int(28 * u)), int(18 * u), (200, 200, 200),
                     anchor="rt", mono=True)

        rec.write(out)
        k = show("OBJECT DETECTOR  (Q to quit)", out, src.live)
        if k in (27, ord("q")):
            break
        if k == ord("m"):
            masks_on = not masks_on
        elif k == ord("b"):
            boxes_on = not boxes_on
    src.release()
    rec.close()
    cv2.destroyAllWindows()
    print(f"unique objects tracked: {len(seen_ids)}")


if __name__ == "__main__":
    main()
