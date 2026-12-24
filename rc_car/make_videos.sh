#!/bin/bash
# Final matched set for the blog: start 330, 93 frames, 15 fps. five1 (first 93 frames) + four1.
set -e
R=${RUNS:-/mnt/cluster_storage/cosmos-offroad/rc/runs}
FF=${FFMPEG:-$(command -v ffmpeg || ls /mnt/cluster_storage/cosmos-offroad/envs/*/venv/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux* | head -1)}
O=${1:?usage: make_videos.sh OUTPUT_FOLDER}; mkdir -p "$O/gif" "$O/places"
X264="-an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart"
PAL="split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
L=(warehouse supermarket factory hospital data_center construction_site parking_garage greenhouse forest_trail)
src(){ case $1 in original) echo $R/five1/input.mp4;; depth) echo $R/five1/depth.mp4;; warehouse|supermarket|factory|greenhouse) echo $R/four1/${1}_60/${1}_60.mp4;; *) echo $R/five1/${1}_60/${1}_60.mp4;; esac; }
gif(){ "$FF" -v error -y -threads 4 -i "$1" -filter_complex "scale=$3:-2:flags=lanczos,$PAL" -loop 0 "$2"; }
pids=(); for p in original depth "${L[@]}"; do ( "$FF" -v error -y -threads 4 -i "$(src $p)" -vf "trim=end_frame=93,setpts=N/15/TB,scale=1280:704" -r 15 $X264 "$O/places/$p.mp4"; gif "$O/places/$p.mp4" "$O/gif/$p.gif" 640 ) & pids+=($!); done
for i in "${pids[@]}"; do wait $i; done
"$FF" -v error -y -i $O/places/original.mp4 -i $O/places/depth.mp4 -filter_complex "[0:v]scale=960:528[a];[1:v]scale=960:528[b];[a][b]hstack" -r 15 $X264 $O/rc_original_and_depth.mp4
I=(); C=""; T=""; k=0; for p in "${L[@]}"; do I+=(-i "$O/places/$p.mp4"); C+="[$k:v]scale=640:352[v$k];"; T+="[v$k]"; k=$((k+1)); done
"$FF" -v error -y "${I[@]}" -filter_complex "$C${T}xstack=inputs=9:layout=0_0|640_0|1280_0|0_352|640_352|1280_352|0_704|640_704|1280_704" -r 15 $X264 $O/rc_nine_places.mp4
gif $O/rc_original_and_depth.mp4 $O/gif/rc_original_and_depth.gif 1000 & gif $O/rc_nine_places.mp4 $O/gif/rc_nine_places.gif 1200 & wait
for f in $O/*.mp4 $O/places/*.mp4; do echo "$(basename $f) $("$FF" -i $f -map 0:v -f null - 2>&1 | grep -oE 'frame= *[0-9]+' | tail -1)"; done
"$FF" -hide_banner -i $R/five1/input.mp4 -i $R/four1/input.mp4 -filter_complex "[0:v]trim=end_frame=93,setpts=N/15/TB[a];[1:v]setpts=N/15/TB[b];[a][b]psnr" -f null - 2>&1 | grep -oE 'average:[^ ]+ min:[^ ]+'
ls -la $O $O/gif
