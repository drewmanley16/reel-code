#!/bin/bash
# One command for every demo: records a clean video to ~/Desktop/reel-demos and opens the folder at the end.
#   ./play.sh flappy | flappy-easy | draw | ghost
cd "$(dirname "$0")" || exit 1
out=~/Desktop/reel-demos; mkdir -p "$out"
f="$out/${1:-flappy}-$(date +%H%M%S).mp4"
case "${1:-flappy}" in
  flappy)      .venv/bin/python flappy_arms.py --record "$f" ;;
  flappy-easy) .venv/bin/python flappy_arms.py --easy --record "$f" ;;
  draw)        .venv/bin/python air_draw.py --record "$f" ;;
  ghost)       .venv/bin/python ghost_mode.py --record "$f" ;;
  *) echo "Use: ./play.sh flappy | flappy-easy | draw | ghost"; exit 1 ;;
esac
[ -f "$f" ] && open -R "$f"
