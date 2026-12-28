# Code from my reels

Everything from [@drewisliving](https://instagram.com/drewisliving) you can build yourself. All of it runs on a normal laptop webcam.

| You commented | Run this |
|---|---|
| **FLAP** | `python flappy_arms.py` |
| **GHOST** | `python ghost_mode.py` |
| **DRAW** | `python air_draw.py` |
| **DETECT** | `python object_detector.py` |
| **FILES** | the 3 blank files in [`claude-3-files`](claude-3-files). Fill them in and put them in your project folder |

## The builds

| Build | What it does | Model |
|---|---|---|
| `air_draw.py` | Draw in the air with your finger, with neon glow. Rough circles, triangles, rectangles and lines snap to perfect ones | MediaPipe Hands (21 points per hand) |
| `ghost_mode.py` | Makes you invisible, no green sheet. Whole body, clothes only (floating head), or a see-through Predator shimmer | MediaPipe selfie multiclass segmentation |
| `flappy_arms.py` | Flappy Bird, but you flap your actual arms. Saves a vertical video: you on top, the game below | YOLO11 pose (17 body points) |
| `object_detector.py` | Everything in view gets outlined, labelled and counted live | YOLO11 segmentation (80 object types) |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py
```
On a Mac, the first run asks for camera access: allow it for your terminal app. `ffmpeg` is needed for `--record` and for iPhone clips (`brew install ffmpeg`).

Quickest way to film one: `./play.sh flappy` (or `flappy-easy`, `draw`, `ghost`). It records to `Desktop/reel-demos`.

Every app works three ways:
- `python air_draw.py`: live on the webcam (mirrored, like a selfie)
- `python air_draw.py --record out.mp4`: live, and also saves a clean video of the output. Better than a screen recording.
- `python air_draw.py --source clip.mov --record out.mp4`: run on a video you filmed on your phone

## Flappy arms
- Stand back until your head, elbows and wrists are in the shot. Raise your arms and push down to flap. The first flap starts it; flap again after a crash.
- Keys: `E` easier gaps, `R` restart, `H` hide the skeleton, `SPACE` flap from the keyboard, `Q` quit and save

How it works: YOLO11 pose finds your shoulders and wrists in every frame. When your wrists drop by half a shoulder width, that's a flap. Measuring in shoulder widths means it works near or far from the camera.

## Air drawing
- **Index finger up:** draw
- **Index + middle up:** pen up. Hover over a colour at the top to switch.
- **Open hand held for 1 second:** clear
- Keys: `S` shape snapping on/off, `C` clear, `H` hide the hand skeleton, `P` save a PNG, `Q` quit

How it works: MediaPipe finds 21 points on your hand. The fingertip is smoothed so the line isn't shaky. Which fingers are up is worked out from joint distances to the wrist. When you lift the pen, the stroke is simplified (`approxPolyDP`): 3 corners becomes a triangle, 4 a rectangle, round and closed a circle.

## Ghost mode
1. Step out of frame for 2 seconds so it learns the empty room.
2. Step back in and press `SPACE`.
- `1` GHOST: your whole body vanishes. `2` HEADLESS: only your clothes vanish. `3` PREDATOR: a see-through shimmer.
- `M` shows what the AI sees (hair, skin, face and clothes in different colours). `B` re-learns the room. `Q` quits.
- For a phone video: `python ghost_mode.py --source clip.mov --record out.mp4 --auto 3` vanishes at 3 seconds.

How it works: a segmentation model labels every pixel as background, hair, skin, face or clothes. Anywhere it's sure nobody is standing, it updates a picture of the empty room. Then it swaps the "you" pixels for that picture. Any spot it has never seen gets filled in from the surroundings, which looks blurry, so step out first. Keep the camera still: it only works with a fixed camera.

## Object detector
- `python object_detector.py --only person cup laptop` shows just those.
- Keys: `M` masks on/off, `B` boxes on/off, `Q` quit.
- `--model yolo11n-seg.pt` is faster; `yolo11m-seg.pt` is more accurate.

How it works: YOLO11-seg finds objects and their exact outline in one pass, and ByteTrack keeps the same ID on each object between frames.
