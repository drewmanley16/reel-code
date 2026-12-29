"""Shared bits for the three builds: camera/video input, recording, text in Drew's reel style."""
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
YELLOW, WHITE = (160, 247, 247), (255, 255, 255)        # BGR; yellow = #F7F7A0


def model_path(name):
    p = os.path.join(MODELS, name)
    if not os.path.exists(p) and not name.endswith(".pt"):
        raise SystemExit(f"Missing models/{name}. Run: python setup_models.py")
    return p


# ---------------------------------------------------------------- input
def _sdr_copy(path, max_h=1080):
    """iPhone clips are HDR (HLG); OpenCV reads them washed out. Convert to normal colour + shrink 4K."""
    if not shutil.which("ffmpeg"):
        return path
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
                        "-of", "json", path], capture_output=True, text=True)
    try:
        hdr = json.loads(r.stdout)["streams"][0].get("color_transfer") in ("arib-std-b67", "smpte2084")
    except (KeyError, IndexError, json.JSONDecodeError):
        hdr = False
    vf = (["zscale=tin=arib-std-b67:min=bt2020nc:pin=bt2020:rin=tv:t=linear:npl=203,format=gbrpf32le,"
           "zscale=p=bt709,tonemap=hable:desat=0:peak=4,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"] if hdr else [])
    vf.append(f"scale=-2:'min({max_h},ih)'")
    out = os.path.join(tempfile.mkdtemp(), "sdr.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vf", ",".join(vf), "-an", "-c:v", "libx264",
                    "-crf", "16", "-preset", "veryfast", out], check=True)
    return out


class Source:
    """Webcam (live, mirrored) or a video file (processed frame by frame). Gives (frame, timestamp_ms)."""

    def __init__(self, source=None, cam=0, width=1280, height=720):
        self.live = source is None
        if self.live:
            self.cap = cv2.VideoCapture(cam)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if not self.cap.isOpened():
                raise SystemExit("Couldn't open the webcam. On a Mac: System Settings > Privacy & Security > Camera, "
                                 "turn on your terminal app, then run this again.")
            self.fps = 30.0
            self.t0 = time.time()
        else:
            if not os.path.exists(source):
                raise SystemExit(f"Can't find {source}")
            self.cap = cv2.VideoCapture(_sdr_copy(source))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.i = 0

    def read(self):
        ok, f = self.cap.read()
        if not ok:
            return None, None
        ts = int((time.time() - self.t0) * 1000) if self.live else int(self.i * 1000 / self.fps)
        self.i += 1
        return (cv2.flip(f, 1) if self.live else f), ts

    def release(self):
        self.cap.release()


class Recorder:
    """Writes the clean app output (no screen-recording blur) to an mp4."""

    def __init__(self, path, fps):
        self.path, self.fps, self.vw, self.tmp = path, fps, None, None

    def write(self, frame):
        if not self.path:
            return
        if self.vw is None:
            h, w = frame.shape[:2]
            self.tmp = os.path.join(tempfile.mkdtemp(), "rec.avi")
            self.vw = cv2.VideoWriter(self.tmp, cv2.VideoWriter_fourcc(*"MJPG"), self.fps, (w, h))
            self.q = queue.Queue(120)               # saving runs on its own thread, so it can't slow the demo down
            self.thread = threading.Thread(target=self._save, daemon=True)
            self.thread.start()
        self.q.put(frame.copy())

    def _save(self):
        while (f := self.q.get()) is not None:
            self.vw.write(f)

    def close(self):
        if self.vw is None:
            return
        self.q.put(None)
        self.thread.join()
        self.vw.release()
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", self.tmp, "-c:v", "libx264", "-crf", "17",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path], check=True)
        else:
            shutil.move(self.tmp, os.path.splitext(self.path)[0] + ".avi")
        print("saved", self.path)


def show(win, frame, live):
    """Display (live mode only). Returns the key pressed, or -1."""
    if not live:
        return -1
    cv2.imshow(win, frame)
    return cv2.waitKey(1) & 0xFF


# ---------------------------------------------------------------- text
_FONTS = {}


def _font(size, mono=False):
    from PIL import ImageFont
    key = (size, mono)
    if key not in _FONTS:
        tries = ([("/System/Library/Fonts/Menlo.ttc", 1)] if mono else []) + \
                [("/System/Library/Fonts/HelveticaNeue.ttc", 1), ("/System/Library/Fonts/Helvetica.ttc", 1),
                 ("DejaVuSans-Bold.ttf", 0)]
        for p, idx in tries:
            try:
                _FONTS[key] = ImageFont.truetype(p, size, index=idx)
                break
            except OSError:
                continue
        else:
            _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


def put_text(frame, text, pos, size, color=WHITE, anchor="mm", mono=False, bg=None):
    """Text with a soft shadow, no outline (reel style). anchor: PIL anchor, e.g. mm centre, la top-left.
    bg: BGR colour for a filled tag behind the text."""
    from PIL import Image, ImageDraw, ImageFilter
    font = _font(size, mono)
    H, W = frame.shape[:2]
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    bb = probe.textbbox(pos, text, font=font, anchor=anchor)
    pad = size // 2
    x0, y0 = max(int(bb[0]) - pad, 0), max(int(bb[1]) - pad, 0)
    x1, y1 = min(int(bb[2]) + pad, W), min(int(bb[3]) + pad, H)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    layer = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    p = (pos[0] - x0, pos[1] - y0)
    if bg is not None:
        b = d.textbbox(p, text, font=font, anchor=anchor)
        d.rectangle([b[0] - size // 4, b[1] - size // 4, b[2] + size // 4, b[3] + size // 4],
                    fill=(bg[2], bg[1], bg[0], 225))
    else:
        sh = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((p[0], p[1] + max(2, size // 25)), text, font=font, anchor=anchor, fill=(0, 0, 0, 150))
        layer = Image.alpha_composite(layer, sh.filter(ImageFilter.GaussianBlur(max(size // 12, 2))))
        d = ImageDraw.Draw(layer)
    d.text(p, text, font=font, anchor=anchor, fill=(color[2], color[1], color[0], 255))
    a = np.asarray(layer).astype(np.float32)
    al = a[:, :, 3:4] / 255.0
    frame[y0:y1, x0:x1] = (roi * (1 - al) + a[:, :, 2::-1] * al).astype(np.uint8)
