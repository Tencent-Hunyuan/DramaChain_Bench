#!/usr/bin/env bash
# 生成本地演示媒体（测试图 + 带正弦音轨的短视频），供 samples_local.jsonl 使用。需要 ffmpeg。
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p media
ff() { ffmpeg -hide_banner -loglevel error -y "$@"; }
ff -f lavfi -i "testsrc2=size=512x768" -frames:v 1 media/char_front.png
ff -f lavfi -i "smptebars=size=512x768" -frames:v 1 media/char_side.png
ff -f lavfi -i "testsrc2=size=1280x720" -frames:v 1 media/first.png
ff -f lavfi -i "testsrc2=size=1280x720" -ss 2 -frames:v 1 media/last.png
ff -f lavfi -i "testsrc2=size=640x360:rate=1" -vf "tile=2x2" -frames:v 1 media/grid.png
# 不是所有 ffmpeg 构建都带 libx264，缺了就用内置的 mpeg4 编码器
if ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264; then
  vcodec=(-c:v libx264 -pix_fmt yuv420p)
else
  vcodec=(-c:v mpeg4 -q:v 5)
fi
i=0
for src in "testsrc2" "smptebars" "rgbtestsrc"; do
  ff -f lavfi -i "${src}=size=640x360:rate=24" -f lavfi -i "sine=frequency=$((440 + 110 * i)):sample_rate=16000" \
     -t 3 "${vcodec[@]}" -c:a aac -shortest "media/shot${i}.mp4"
  i=$((i + 1))
done
printf "file 'shot0.mp4'\nfile 'shot1.mp4'\nfile 'shot2.mp4'\n" > media/concat.txt
ff -f concat -safe 0 -i media/concat.txt -c copy media/episode.mp4
rm media/concat.txt
echo "demo media written to $(pwd)/media"
