#!/usr/bin/env bash
# Regenerates the synthetic test videos in this directory. Requires ffmpeg with
# libx264 and libx265. Run from anywhere: ./tests/fixtures/make_fixtures.sh
set -euo pipefail
cd "$(dirname "$0")"

# scenes.mp4: 11 s, 24 fps, 640x360 with letterbox bars (640x272 picture, 44 px bars).
# Five shots from different lavfi sources, with a black shot in the middle so the
# filter has something to reject:
#   0-2 s testsrc | 2-4 s mandelbrot | 4-5 s black | 5-8 s smptebars | 8-11 s testsrc2
ffmpeg -hide_banner -loglevel error -y \
  -f lavfi -i "testsrc=duration=2:size=640x272:rate=24" \
  -f lavfi -i "mandelbrot=size=640x272:rate=24,trim=duration=2" \
  -f lavfi -i "color=c=black:size=640x272:rate=24:duration=1" \
  -f lavfi -i "smptebars=duration=3:size=640x272:rate=24" \
  -f lavfi -i "testsrc2=duration=3:size=640x272:rate=24" \
  -filter_complex "[0:v][1:v][2:v][3:v][4:v]concat=n=5:v=1:a=0,pad=640:360:0:44:black,format=yuv420p[v]" \
  -map "[v]" -c:v libx264 -preset veryslow -crf 30 -g 48 scenes.mp4

# hdr.mkv: 2 s, 10-bit HEVC tagged as HDR10 (BT.2020 primaries, PQ transfer).
ffmpeg -hide_banner -loglevel error -y \
  -f lavfi -i "testsrc2=duration=2:size=480x270:rate=24" \
  -vf "format=yuv420p10le,setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv" \
  -c:v libx265 -preset medium -crf 30 -x265-params log-level=error \
  hdr.mkv

ls -l scenes.mp4 hdr.mkv
