"""GHOST MODE: AI makes you invisible. No green sheet: a segmentation model finds you pixel by pixel.

    python ghost_mode.py                     # webcam
    python ghost_mode.py --record out.mp4    # also save a clean recording for the reel
    python ghost_mode.py --source clip.mov --record out.mp4 --auto 2.5   # phone video, vanish at 2.5s

How to use it live:
    1. Step out of frame for a second so it can see the empty room (or just move around:
       it fills in the room behind you as it sees it).
    2. Step back in and press SPACE to vanish.

Modes (keys 1-3):
    1 GHOST      your whole body disappears
    2 HEADLESS   only your clothes disappear: floating head and hands
    3 PREDATOR   you turn into a see-through shimmer
Keys: SPACE vanish/appear | 1/2/3 mode | B re-learn background | M show the AI's mask | Q/ESC quit
"""
import argparse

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


def soft(m, k=7):
    m = cv2.GaussianBlur(m, (0, 0), k / 3)
    return np.clip(m, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video file instead of the webcam")
    ap.add_argument("--record", help="save the output to this mp4")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--mode", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--auto", type=float, help="vanish automatically at this many seconds (for video files)")
    ap.add_argument("--background", help="an image of the empty room (otherwise it learns it as it goes)")
    args = ap.parse_args()

    src = Source(args.source, args.cam)
    opts = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=model_path("selfie_multiclass_256x256.tflite")),
        running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True, output_category_mask=False)
    seg = vision.ImageSegmenter.create_from_options(opts)
    rec = Recorder(args.record, src.fps)

    bg, seen = None, None           # learned empty-room image, and how sure we are of each pixel
    if args.background:
        bg = cv2.imread(args.background).astype(np.float32)
    mode, on, fade, show_mask, last_ts = args.mode, False, 0.0, False, -1
    rng = np.random.default_rng(0)
    fill, holemask = None, None
    while True:
        frame, ts = src.read()
        if frame is None:
            break
        ts = max(ts, last_ts + 1)
        last_ts = ts
        now = ts / 1000
        h, w = frame.shape[:2]
        u = w / 1280
        f32 = frame.astype(np.float32)
        if bg is not None and bg.shape != f32.shape:
            bg = cv2.resize(bg, (w, h)).astype(np.float32)

        res = seg.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
        conf = [np.squeeze(m.numpy_view()).astype(np.float32) for m in res.confidence_masks]
        conf = [c if c.shape[:2] == (h, w) else cv2.resize(c, (w, h)) for c in conf]
        person = 1.0 - conf[BG]

        # learn the empty room wherever we're confident nobody is standing
        if bg is None:
            bg, seen = f32.copy(), np.zeros((h, w), np.float32)
        if seen is not None:
            free = (person < 0.15).astype(np.float32)
            rate = (0.25 * free)[..., None]
            bg = bg * (1 - rate) + f32 * rate
            seen = np.maximum(seen * 0.999, free)

        if args.auto is not None:
            on = now >= args.auto
        target = 1.0 if on else 0.0
        fade += np.clip(target - fade, -1 / (0.4 * src.fps), 1 / (0.4 * src.fps))   # 0.4s transition

        if mode == 2:
            m = conf[CLOTHES] + conf[OTHER]
        else:
            m = person
        m = soft(cv2.dilate(m, np.ones((9, 9), np.uint8)))      # grow a little so no outline is left
        a = (m * fade)[..., None]

        if mode == 3:
            # predator: the room shows through, bent by a moving ripple, with a faint edge
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            dx = 6 * u * np.sin(yy / (18 * u) + now * 6)
            dy = 6 * u * np.cos(xx / (22 * u) + now * 5)
            warped = cv2.remap(bg.astype(np.uint8), xx + dx, yy + dy, cv2.INTER_LINEAR).astype(np.float32)
            edge = cv2.Laplacian(m, cv2.CV_32F)
            edge = np.clip(np.abs(edge) * 6, 0, 1)[..., None]
            behind = warped * 0.92 + 0.08 * f32 + edge * 120
        else:
            behind = bg
        # spots behind you it has never seen: fill them in from the surroundings (refreshed every 10 frames)
        if seen is not None and (fill is None or src.i % 10 == 0):
            hole = (seen < 0.5).astype(np.uint8)
            if hole.any():
                small = cv2.resize(bg.astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
                hs = cv2.resize(hole, (w // 4, h // 4), interpolation=cv2.INTER_NEAREST)
                fill = cv2.resize(cv2.inpaint(small, hs, 9, cv2.INPAINT_TELEA), (w, h)).astype(np.float32)
                fill = cv2.GaussianBlur(fill, (0, 0), 4)
                holemask = soft(cv2.dilate(hole.astype(np.float32), np.ones((15, 15), np.uint8)), 15)[..., None]
            else:
                fill, holemask = None, None
        if fill is not None and holemask is not None and mode != 3:
            behind = behind * (1 - holemask) + fill * holemask
        out = (f32 * (1 - a) + behind * a)
        if 0.05 < fade < 0.95:       # sparkle on the boundary while you're fading
            ring = np.clip(np.abs(cv2.Laplacian(m, cv2.CV_32F)) * 8, 0, 1) * (1 - abs(fade - 0.5) * 2)
            out += ring[..., None] * np.array(YELLOW, np.float32) * (rng.random((h, w, 1)) > 0.5)
        out = np.clip(out, 0, 255).astype(np.uint8)

        if show_mask:                 # what the AI sees: each body part in its own colour
            over = np.zeros_like(frame, np.float32)
            for cat, col in MASK_COLORS.items():
                over += conf[cat][..., None] * np.array(col, np.float32)
            out = np.clip(out * 0.45 + over * 0.55, 0, 255).astype(np.uint8)
            put_text(out, "HAIR  SKIN  FACE  CLOTHES", (w // 2, h - int(40 * u)), int(26 * u), (255, 255, 255), mono=True)

        rec.write(out)
        hud = out.copy()
        put_text(hud, f"{MODES[mode]}  {'ON' if on else 'OFF'}", (int(20 * u), int(30 * u)), int(22 * u),
                 YELLOW if on else (255, 255, 255), anchor="lt", mono=True)
        k = show("GHOST MODE  (SPACE to vanish, Q to quit)", hud, src.live)
        if k in (27, ord("q")):
            break
        if k == ord(" "):
            on = not on
        elif k in (ord("1"), ord("2"), ord("3")):
            mode = k - ord("0")
        elif k == ord("b"):
            bg, seen, fill, holemask = None, None, None, None
        elif k == ord("m"):
            show_mask = not show_mask
    src.release()
    rec.close()
    seg.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
