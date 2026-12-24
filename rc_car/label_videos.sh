#!/bin/bash
# Adds a translucent label (top right) to the blog set. Run after make_videos.sh. places/ stays clean.
set -e
FF=${FFMPEG:-$(command -v ffmpeg || ls /mnt/cluster_storage/cosmos-offroad/envs/*/venv/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux* | head -1)}
O=${1:?usage: label_videos.sh OUTPUT_FOLDER}; T=$(mktemp -d); mkdir -p $O/places_labeled $O/gif
FONT=${FONT:-$(fc-list : file 2>/dev/null style | grep -iE 'arialbd|LiberationSans-Bold\.|DejaVuSans-Bold\.|Poppins-SemiBold|NotoSans-Bold\.' | head -1 | cut -d: -f1)}
[ -n "$FONT" ] || FONT=$(find / -xdev \( -iname 'arialbd.ttf' -o -iname 'LiberationSans-Bold.ttf' -o -iname 'DejaVuSans-Bold.ttf' \) 2>/dev/null | head -1)
echo "font: $FONT"
python - "$FONT" $T <<'E'
import sys
from PIL import Image, ImageDraw, ImageFont
font, out = sys.argv[1:]
N = dict(original="Original", depth="Depth map", warehouse="Warehouse", supermarket="Supermarket", factory="Factory", hospital="Hospital", data_center="Data center",
         construction_site="Construction site", parking_garage="Parking garage", greenhouse="Greenhouse", forest_trail="Forest trail")
for size, tag in ((42, "s"), (62, "g")):              # s = single video, g = tile in a grid (shown smaller)
    f = ImageFont.truetype(font, size); px, py, m = int(size*.6), int(size*.36), int(size*.6); asc, desc = f.getmetrics()
    for k, name in N.items():
        im = Image.new("RGBA", (1280, 704), (0, 0, 0, 0)); d = ImageDraw.Draw(im); w = d.textlength(name, font=f); h = asc + desc
        x1, y0 = 1280 - m, m; x0, y1 = x1 - w - 2*px, y0 + h + 2*py
        d.rounded_rectangle((x0, y0, x1, y1), radius=(y1-y0)/2, fill=(0, 0, 0, 120))
        d.text((x0 + px, y0 + py), name, font=f, fill=(255, 255, 255, 240)); im.save(f"{out}/{k}_{tag}.png")
E
X264="-an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart"
PAL="split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
gif(){ "$FF" -v error -y -threads 4 -i "$1" -filter_complex "scale=$3:-2:flags=lanczos,$PAL" -loop 0 "$2"; }
L=(warehouse supermarket factory hospital data_center construction_site parking_garage greenhouse forest_trail)
pids=(); for p in original depth "${L[@]}"; do ( "$FF" -v error -y -threads 4 -i $O/places/$p.mp4 -i $T/${p}_s.png -filter_complex "[0:v][1:v]overlay" -r 15 $X264 $O/places_labeled/$p.mp4; gif $O/places_labeled/$p.mp4 $O/gif/$p.gif 640 ) & pids+=($!); done
I=(); C=""; V=""; k=0; for p in "${L[@]}"; do I+=(-i $O/places/$p.mp4 -i $T/${p}_g.png); C+="[$((2*k)):v][$((2*k+1)):v]overlay,scale=640:352[v$k];"; V+="[v$k]"; k=$((k+1)); done
( "$FF" -v error -y "${I[@]}" -filter_complex "$C${V}xstack=inputs=9:layout=0_0|640_0|1280_0|0_352|640_352|1280_352|0_704|640_704|1280_704" -r 15 $X264 $O/rc_nine_places.mp4; gif $O/rc_nine_places.mp4 $O/gif/rc_nine_places.gif 1200 ) & pids+=($!)
( "$FF" -v error -y -i $O/places/original.mp4 -i $T/original_s.png -i $O/places/depth.mp4 -i $T/depth_s.png -filter_complex "[0:v][1:v]overlay,scale=960:528[a];[2:v][3:v]overlay,scale=960:528[b];[a][b]hstack" -r 15 $X264 $O/rc_original_and_depth.mp4; gif $O/rc_original_and_depth.mp4 $O/gif/rc_original_and_depth.gif 1000 ) & pids+=($!)
for i in "${pids[@]}"; do wait $i; done; rm -r "$T"
for f in $O/*.mp4 $O/places_labeled/*.mp4; do echo "$(basename $f) $("$FF" -i $f -map 0:v -f null - 2>&1 | grep -oE 'frame= *[0-9]+' | tail -1)"; done
