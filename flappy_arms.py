"""FLAPPY ARMS: Flappy Bird, but you have to flap your actual arms.

    python flappy_arms.py                    # webcam
    python flappy_arms.py --record out.mp4   # also save a clean vertical (9:16) recording for the reel
    python flappy_arms.py --source clip.mov --record out.mp4   # run on a phone video instead

How to play: stand back until your head, elbows and wrists are all in the shot. Raise your arms and
push them down to flap. The first flap starts the game. After a crash, flap again to restart.
Keys: SPACE flap (for testing) | E easier/normal | R restart | H hide the skeleton | Q/ESC quit
"""
import argparse
import math
import random

import cv2
import numpy as np

from cvkit import YELLOW, WHITE, Recorder, Source, model_path, put_text, show

W, H, CAM_H = 1080, 1920, 810          # vertical reel: camera on top, game below
GAME_H = H - CAM_H
GROUND = GAME_H - 170                  # the ground sits where Instagram puts its caption
BIRD_X, BIRD_R = 300, 42
GRAVITY, FLAP_V, MAX_FALL = 1500.0, -640.0, 900.0
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]


class FlapDetector:
    """One flap = both arms going down by half a shoulder width. Works at any distance from the camera."""
    DOWN, UP = 0.50, 0.30

    def __init__(self):
        self.armed, self.hi, self.lo = True, None, None

    def update(self, kp, conf):
        """kp: (17, 2) body points, conf: (17,). Returns True on the frame a flap happens."""
        if kp is None or conf[5] < 0.4 or conf[6] < 0.4:
            return False
        width = np.linalg.norm(kp[5] - kp[6])
        wrists = [i for i in (9, 10) if conf[i] > 0.3]
        if width < 15 or not wrists:
            return False
        # how high the wrists are above the shoulders, measured in shoulder widths
        r = float(((kp[5][1] + kp[6][1]) / 2 - np.mean([kp[i][1] for i in wrists])) / width)
        if self.armed:
            self.hi = r if self.hi is None else max(self.hi, r)
            if self.hi - r > self.DOWN:
                self.armed, self.lo = False, r
                return True
        else:
            self.lo = min(self.lo, r)
            if r - self.lo > self.UP:
                self.armed, self.hi = True, r
        return False


class Game:
    def __init__(self, seed=None):
        self.rng, self.best, self.easy = random.Random(seed), 0, False
        self.reset()

    def reset(self):
        self.state, self.y, self.v, self.score, self.pipes = "ready", GROUND * 0.45, 0.0, 0, []
        self.dead_for, self.next_pipe, self.wing = 0.0, 0.8, 0.0

    @property
    def gap(self):
        return 470 if self.easy else 390

    def flap(self):
        if self.state == "dead":
            if self.dead_for < 1.0:
                return
            self.reset()
        self.state, self.v, self.wing = "play", FLAP_V, 0.25

    def step(self, dt):
        self.wing = max(0, self.wing - dt)
        if self.state == "ready":
            return
        self.v = min(self.v + GRAVITY * dt, MAX_FALL)
        self.y = max(self.y + self.v * dt, BIRD_R)
        if self.state == "dead":
            self.dead_for += dt
            self.y = min(self.y, GROUND - BIRD_R)
            return
        self.next_pipe -= dt
        if self.next_pipe <= 0:
            half = self.gap / 2
            self.pipes.append([W + 90.0, self.rng.uniform(half + 70, GROUND - half - 70), self.gap, False])
            self.next_pipe = 2.6 if self.easy else 2.2
        for p in self.pipes:
            p[0] -= 290 * dt
            if not p[3] and p[0] + 75 < BIRD_X:
                p[3] = True
                self.score += 1
                self.best = max(self.best, self.score)
        self.pipes = [p for p in self.pipes if p[0] > -150]
        r = BIRD_R * 0.8                                   # a little forgiving
        hit = any(abs(p[0] - BIRD_X) < 75 + r and abs(self.y - p[1]) > p[2] / 2 - r for p in self.pipes)
        if hit or self.y > GROUND - BIRD_R:
            self.state, self.dead_for, self.v = "dead", 0.0, -300.0

    def draw(self, t):
        img = np.empty((GAME_H, W, 3), np.uint8)
        k = np.linspace(0, 1, GAME_H)[:, None, None]
        img[:] = np.array((214, 150, 78)) * (1 - k) + np.array((236, 214, 170)) * k      # sky, BGR
        for i in range(4):                                  # clouds drift slowly
            cx = int((i * 370 - t * 25) % (W + 400)) - 200
            for dx, r in ((-60, 38), (0, 56), (62, 40)):
                cv2.circle(img, (cx + dx, 170 + (i % 2) * 190), r, (250, 243, 232), -1, cv2.LINE_AA)
        for x, c, gap, _ in self.pipes:
            for y0, y1, lip in ((0, int(c - gap / 2), "b"), (int(c + gap / 2), GROUND, "t")):
                x0 = int(x) - 75
                cv2.rectangle(img, (x0, y0), (x0 + 150, y1), (92, 176, 84), -1)
                cv2.rectangle(img, (x0 + 14, y0), (x0 + 36, y1), (140, 214, 132), -1)
                cv2.rectangle(img, (x0 + 118, y0), (x0 + 150, y1), (70, 146, 64), -1)
                ly = y1 - 48 if lip == "b" else y0
                cv2.rectangle(img, (x0 - 12, ly), (x0 + 162, ly + 48), (78, 160, 72), -1)
                cv2.rectangle(img, (x0 + 4, ly), (x0 + 28, ly + 48), (140, 214, 132), -1)
        cv2.rectangle(img, (0, GROUND), (W, GAME_H), (150, 205, 226), -1)
        cv2.rectangle(img, (0, GROUND), (W, GROUND + 26), (98, 196, 128), -1)
        self._bird(img, t)
        return img

    def _bird(self, img, t):
        y = self.y + (12 * math.sin(t * 4) if self.state == "ready" else 0)
        tilt = float(np.clip(self.v / 14, -25, 60)) if self.state != "ready" else 0
        a = math.radians(tilt)
        at = lambda dx, dy: (int(BIRD_X + dx * math.cos(a) - dy * math.sin(a)), int(y + dx * math.sin(a) + dy * math.cos(a)))
        poly = lambda pts, col: cv2.fillPoly(img, [np.int32([at(*p) for p in pts])], col, cv2.LINE_AA)
        cv2.ellipse(img, at(0, 0), (52, BIRD_R), tilt, 0, 360, (60, 205, 250), -1, cv2.LINE_AA)
        cv2.ellipse(img, at(6, 16), (34, 20), tilt, 0, 360, (190, 236, 252), -1, cv2.LINE_AA)
        poly([(44, -6), (80, 6), (44, 20)], (50, 130, 245))
        cv2.circle(img, at(24, -14), 15, (255, 255, 255), -1, cv2.LINE_AA)
        if self.state == "dead":
            for s in (-1, 1):
                cv2.line(img, at(17, -14 - 7 * s), at(31, -14 + 7 * s), (40, 40, 40), 4, cv2.LINE_AA)
        else:
            cv2.circle(img, at(29, -14), 7, (40, 40, 40), -1, cv2.LINE_AA)
        lift = 34 if self.wing > 0 else -34                 # wing pushes down on a flap, like your arms
        poly([(-34, -4), (8, -4), (-22, lift)], (40, 170, 235))


def crop_cam(frame):
    """Centre crop to the camera panel's shape. Returns the panel plus what's needed to map points onto it."""
    h, w = frame.shape[:2]
    cw, ch = min(w, int(h * W / CAM_H)), min(h, int(w * CAM_H / W))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (W, CAM_H)), x0, y0, W / cw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="video file instead of the webcam")
    ap.add_argument("--record", help="save the clean vertical output to this mp4")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--easy", action="store_true", help="bigger gaps")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--autoplay", action="store_true", help="the game plays itself (for testing)")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pose = YOLO(model_path("yolo11m-pose.pt"))
    src = Source(args.source, args.cam)
    rec = Recorder(args.record, 30.0)
    game, det = Game(args.seed), FlapDetector()
    game.easy = args.easy
    last, written, bones, pulse = None, 0, True, 0.0
    while True:
        frame, ts = src.read()
        if frame is None:
            break
        t = ts / 1000
        dt = min(t - last, 0.1) if last is not None else 0.0
        last = t
        res = pose.predict(frame, imgsz=480, device=device, verbose=False, conf=0.4)[0]
        kp = conf = None
        if res.boxes is not None and len(res.boxes):        # biggest person = the player
            i = int(np.argmax((res.boxes.xywh[:, 2] * res.boxes.xywh[:, 3]).cpu().numpy()))
            kp, conf = res.keypoints.xy[i].cpu().numpy(), res.keypoints.conf[i].cpu().numpy()
        flapped = det.update(kp, conf)
        if args.autoplay:
            ahead = [p for p in game.pipes if p[0] + 120 > BIRD_X]
            flapped = game.state != "play" or (game.v > 0 and game.y > (ahead[0][1] if ahead else GROUND / 2) + 60)
        if flapped:
            game.flap()
            pulse = 1.0
        game.step(dt)
        pulse = max(0.0, pulse - dt * 4)

        cam, x0, y0, s = crop_cam(frame)
        if bones and kp is not None:
            col = tuple(int(a + (b - a) * pulse) for a, b in zip(WHITE, YELLOW))
            pts = [(int((x - x0) * s), int((y - y0) * s)) for x, y in kp]
            for a, b in BONES:
                if conf[a] > 0.4 and conf[b] > 0.4:
                    cv2.line(cam, pts[a], pts[b], col, 6 + int(8 * pulse), cv2.LINE_AA)
            for j in range(5, 13):
                if conf[j] > 0.4:
                    cv2.circle(cam, pts[j], 10 + int(6 * pulse), col, -1, cv2.LINE_AA)
        out = np.vstack([cam, game.draw(t)])
        mid = CAM_H + 120
        if game.state == "ready":
            put_text(out, "Flap your arms to start", (W // 2, mid), 62)
        elif game.state == "play":
            put_text(out, str(game.score), (W // 2, mid), 130)
        else:
            put_text(out, f"Score {game.score}   Best {game.best}", (W // 2, mid), 72)
        while args.record and written <= t * 30:            # keep the recording at real speed
            rec.write(out)
            written += 1
        k = show("FLAPPY ARMS  (Q to quit)", cv2.resize(out, (495, 880), interpolation=cv2.INTER_AREA), src.live)
        if k in (27, ord("q")):
            break
        if k == ord(" "):
            game.flap()
        elif k == ord("e"):
            game.easy = not game.easy
        elif k == ord("r"):
            game.reset()
        elif k == ord("h"):
            bones = not bones
    src.release()
    rec.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
