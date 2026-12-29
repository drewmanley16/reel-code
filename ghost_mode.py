"""GHOST MODE: AI makes you invisible. No green screen: a segmentation model finds you pixel by pixel,
then those pixels are swapped for a clean photo of the empty room.

    python ghost_mode.py                     # webcam
    python ghost_mode.py --record out.mp4    # also save a clean recording (plus the untouched camera video)
    python ghost_mode.py --source clip.mov --record out.mp4 --auto 5   # phone video, vanish at 5s

Live:
    1. Step ALL the way out of the shot. When the room is empty it takes the photo and dings.
    2. Step back in and press SPACE to vanish.
Phone video: keep the phone still and leave the room empty for 2 seconds somewhere in the clip.

Modes: 1 GHOST whole body | 2 HEADLESS only your clothes | 3 PREDATOR see-through shimmer
Keys: SPACE vanish/appear | 1/2/3 mode | B take the room photo again | M show the AI's mask | Q/ESC quit
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from cvkit import YELLOW, Recorder, Source, model_path, put_text, show

# selfie_multiclass_256x256 categories
BG, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = range(6)
MODES = {1: "GHOST", 2: "HEADLESS", 3: "PREDATOR"}
MASK_COLORS = {HAIR: (255, 229, 0), BODY_SKIN: (120, 255, 80), FACE_SKIN: (160, 247, 247), CLOTHES: (216, 79, 255),
               OTHER: (255, 160, 60)}
EMPTY = 0.003          # nobody is there when less than this share of the frame looks like a person
WHITE = (255, 255, 255)


class Segmenter:
    def __init__(self):
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=model_path("selfie_multiclass_256x256.tflite")),
            running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True, output_category_mask=False))
        self.last = -1

    def __call__(self, frame, ts):
        """One soft mask per category, at half the frame's size."""
        self.last = max(ts, self.last + 1)
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        r = self.seg.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)), self.last)
        c = [np.squeeze(m.numpy_view()).astype(np.float32) for m in r.confidence_masks]
        return [x if x.shape == (h // 2, w // 2) else cv2.resize(x, (w // 2, h // 2)) for x in c]


def nobody(conf):
    """No hair, face or skin anywhere. Clothes don't count: dark furniture can look like a shirt to the model."""
    return ((conf[HAIR] + conf[FACE_SKIN] + conf[BODY_SKIN]) > 0.5).mean() < EMPTY


def only_you(conf):
    """1 on the blobs that have a head or skin, 0 on furniture the model mistook for clothes."""
    skin = (conf[HAIR] + conf[FACE_SKIN] + conf[BODY_SKIN]) > 0.5
    n, lab = cv2.connectedComponents(((1 - conf[BG]) > 0.35).astype(np.uint8))
    hits = np.bincount(lab[skin], minlength=n) > 0.0008 * lab.size
    hits[0] = False
    return cv2.GaussianBlur(hits[lab].astype(np.float32), (0, 0), 2)


def grow(m, px, feather):
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))
    return np.clip(cv2.GaussianBlur(m, (0, 0), feather), 0, 1)


def refine(m, guide, r):
    """Guided filter: pulls a soft mask onto the real edges in the picture (hands, neck, hair)."""
    box = lambda x: cv2.blur(x, (r, r))
    mg, mm = box(guide), box(m)
    a = (box(guide * m) - mg * mm) / (box(guide * guide) - mg * mg + 1e-3)
    return np.clip(box(a) * guide + box(mm - a * mg), 0, 1)


class Room:
    """The clean photo of the empty room, matched to each frame's light and to small camera bumps."""

    def __init__(self, image):
        self.img = image.astype(np.uint8)
        self.h, self.w = image.shape[:2]
        self.gray = cv2.cvtColor(cv2.resize(self.img, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        self.pts = cv2.goodFeaturesToTrack(self.gray, 300, 0.01, 8)
        self.shift, self.fit = np.zeros(2), None

    def match(self, frame, person):
        """person: half-size mask. Returns the room as it would look in this frame."""
        near = cv2.dilate((person > 0.1).astype(np.uint8), np.ones((9, 9), np.uint8))
        self._bump(cv2.cvtColor(cv2.resize(frame, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), near)
        room = self.img
        if np.abs(self.shift).max() > 0.3:
            room = cv2.warpAffine(room, np.float32([[1, 0, self.shift[0]], [0, 1, self.shift[1]]]), (self.w, self.h), borderMode=cv2.BORDER_REPLICATE)
        # The webcam changes its exposure when you walk in. Fit that change over the parts of the room we can still
        # see, ignoring anything that got darker than the rest: that's your shadow, and it should vanish with you.
        s = (96, max(2, round(96 * self.h / self.w)))
        f = cv2.resize(frame, s, interpolation=cv2.INTER_AREA).astype(np.float32) + 4
        r = cv2.resize(room, s, interpolation=cv2.INTER_AREA).astype(np.float32) + 4
        hide = cv2.dilate(cv2.resize(person, s, interpolation=cv2.INTER_AREA), np.ones((5, 5), np.uint8)) > 0.1
        yy, xx = np.mgrid[-1:1:s[1] * 1j, -1:1:s[0] * 1j]
        A = np.stack([np.ones_like(xx), xx, yy], -1).reshape(-1, 3)
        L = np.log(f / r).reshape(-1, 3)
        use, light = ~hide.reshape(-1), L.mean(1)
        if use.sum() < 100:
            return room.astype(np.float32)
        wt = use.astype(np.float64)
        for _ in range(6):
            Aw = A * wt[:, None]
            fit = np.linalg.solve(Aw.T @ A + np.diag([1e-3, 8, 8]), Aw.T @ L)       # the 8s keep the slope gentle
            e = light - (A @ fit).mean(1)
            wt = use * np.where(e < 0, np.exp(-(e / 0.03) ** 2), np.exp(-(e / 0.08) ** 2)) + 1e-9
        self.fit = fit if self.fit is None else self.fit * 0.7 + fit * 0.3
        g = np.exp((A @ self.fit).reshape(s[1], s[0], 3)).astype(np.float32)
        return np.clip(room.astype(np.float32) * cv2.resize(np.clip(g, 0.3, 3), (self.w, self.h)), 0, 255)

    def _bump(self, gray, near):
        if self.pts is None or len(self.pts) < 12:
            return
        new, st, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.pts, None, winSize=(21, 21), maxLevel=2)
        p, q = self.pts[:, 0], new[:, 0]
        xy = np.clip(q.round().astype(int), 0, [self.w // 2 - 1, self.h // 2 - 1])
        good = (st[:, 0] == 1) & (near[xy[:, 1], xy[:, 0]] == 0)
        if good.sum() < 12:
            return
        d = (q - p)[good]
        mid = np.median(d, axis=0)
        if np.abs(d - mid).mean() < 1.5 and np.abs(mid).max() < 20:
            self.shift = self.shift * 0.5 + mid * 2 * 0.5


def find_room(path, seg_ts=0):
    """Phone video: find the longest stretch with nobody in it and make the photo from that."""
    seg, src, run, best, i = Segmenter(), Source(path), [], [], 0
    while True:
        frame, ts = src.read()
        if frame is None:
            break
        if i % 3 == 0:
            if nobody(seg(frame, ts)):
                run.append(frame)
                if len(run) > len(best):
                    best = list(run[-30:])
            else:
                run = []
        i += 1
    src.release()
    if len(best) < 5:
        raise SystemExit("Nobody ever leaves the shot in this clip. Leave the room empty for 2 seconds, or pass --background photo.png")
    return np.median(np.stack(best), axis=0)


def ding():
    if sys.platform == "darwin":
        subprocess.Popen(["afplay", "/System/Library/Sounds/Glass.aiff"], stdout=-3, stderr=-3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video file instead of the webcam")
    ap.add_argument("--record", help="save the output to this mp4")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--mode", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--auto", type=float, help="vanish automatically at this many seconds (for video files)")
    ap.add_argument("--background", help="a photo of the empty room, from the same camera position")
    args = ap.parse_args()

    room = None
    if args.background:
        room = Room(cv2.imread(args.background))
    elif args.source:
        room = Room(find_room(args.source))
    src, seg = Source(args.source, args.cam), Segmenter()
    rec = Recorder(args.record, src.fps)
    raw = Recorder(os.path.splitext(args.record)[0] + " (camera only).mp4" if args.record and src.live else None, src.fps)
    mode, on, fade, show_mask, written, shots, clear, held = args.mode, False, 0.0, False, 0, [], 0, None
    say, say_until, prev, before = "", 0, 0, None
    while True:
        frame, ts = src.read()
        if frame is None:
            break
        now, dt, prev = ts / 1000, max((ts - prev) / 1000, 1e-3), ts
        h, w = frame.shape[:2]
        u = min(w, h) / 720
        conf = seg(frame, ts)
        person = 1 - conf[BG]

        if room is None:                 # waiting for you to leave, then taking the photo
            tiny = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            still = before is not None and np.abs(tiny - before).max() < 14      # an arm or shoulder still leaving moves
            before = tiny
            clear = clear + dt if nobody(conf) and still else 0
            if clear == 0:
                shots = []
            elif clear > 1.0:            # a second to let the camera settle
                shots.append(frame)
            if len(shots) >= 30:
                room, shots, held, on = Room(np.median(np.stack(shots), axis=0)), [], None, False
                if args.record:
                    cv2.imwrite(os.path.splitext(args.record)[0] + " (empty room).png", room.img)
                ding()
                say, say_until = "Got it. Step back in, then press SPACE", now + 5

        if args.auto is not None:
            on = now >= args.auto
        on = on and room is not None
        fade += np.clip((1.0 if on else 0.0) - fade, -dt / 0.35, dt / 0.35)

        if fade > 0:
            held = person if held is None else np.maximum(person, held * 0.6)      # don't lag behind fast moves
            body = grow((held > 0.12).astype(np.float32), int(11 * u), 5 * u)
            tiny = cv2.resize(body, (160, max(2, round(160 * h / w))), interpolation=cv2.INTER_AREA)
            wide = np.clip(grow(tiny, 20, 9) * 1.15, 0, 1)                          # reaches past you to cover your shadow
            body = np.maximum(body, cv2.resize(wide, (w // 2, h // 2)))
            behind = room.match(frame, person)
            if mode == 2:
                g = cv2.cvtColor(cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
                keep = conf[HAIR] + conf[FACE_SKIN] + conf[BODY_SKIN]
                keep = np.clip((refine(np.clip(keep, 0, 1), g, int(9 * u) | 1) - 0.35) / 0.4, 0, 1)
                m = body * (1 - keep)
            else:
                m = body
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            f32 = frame.astype(np.float32)
            if mode == 3:
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                bent = cv2.remap(behind, xx + 7 * u * np.sin(yy / (18 * u) + now * 6), yy + 7 * u * np.cos(xx / (22 * u) + now * 5), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                edge = cv2.resize(cv2.morphologyEx((person * only_you(conf) > 0.5).astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3))), (w, h))
                behind = np.clip(bent * 1.03 + cv2.GaussianBlur(edge, (0, 0), 2 * u)[..., None] * 45, 0, 255)
            a = (m * fade)[..., None]
            out = np.clip(f32 * (1 - a) + behind * a, 0, 255).astype(np.uint8)
        else:
            out, held = frame.copy(), None

        if show_mask:                    # what the AI sees: each body part in its own colour
            over = np.zeros((h // 2, w // 2, 3), np.float32)
            me = only_you(conf)
            for cat, col in MASK_COLORS.items():
                over += (conf[cat] * me)[..., None] * np.array(col, np.float32)
            out = np.clip(frame * 0.45 + cv2.resize(over, (w, h)) * 0.55, 0, 255).astype(np.uint8)
            put_text(out, "HAIR  SKIN  FACE  CLOTHES", (w // 2, h - int(40 * u)), int(26 * u), WHITE, mono=True)

        # keep real speed even when the computer can't do 30 a second
        copies = max(1, int(now * src.fps) + 1 - written) if src.live else 1
        for _ in range(min(copies, 15)):
            rec.write(out)
            raw.write(frame)
        written += copies
        if not src.live:
            continue

        hud = out.copy()
        if room is None:
            msg = "Hold on, taking the photo..." if clear else "Step ALL the way out of the shot"
            put_text(hud, msg, (w // 2, h // 2), int(44 * u), WHITE, bg=(27, 32, 216))
        elif now < say_until:
            put_text(hud, say, (w // 2, h // 2), int(40 * u), WHITE, bg=(60, 140, 40))
        put_text(hud, f"{MODES[mode]}  {'ON' if on else 'OFF'}", (int(20 * u), int(30 * u)), int(22 * u), YELLOW if on else WHITE, anchor="lt", mono=True)
        k = show("GHOST MODE  (SPACE to vanish, Q to quit)", hud, True)
        if k in (27, ord("q")):
            break
        if k == ord(" ") and room is not None:
            on = not on
        elif k in (ord("1"), ord("2"), ord("3")):
            mode = k - ord("0")
        elif k == ord("b"):
            room, shots, clear, on, fade = None, [], 0, False, 0.0
        elif k == ord("m"):
            show_mask = not show_mask
    src.release()
    rec.close()
    raw.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
