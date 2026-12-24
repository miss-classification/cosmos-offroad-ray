"""rc.mp4 (320x180, 30 fps) -> input.mp4 (1280x720, 15 fps, every second frame). The model was trained on 720p at 16 fps."""
import sys, av
from PIL import Image
src, dst = sys.argv[1:3]
out = av.open(dst, "w"); s = out.add_stream("libx264", rate=15); s.width, s.height, s.pix_fmt = 1280, 720, "yuv420p"; s.options = {"crf": "10", "preset": "medium"}
n = 0
for i, f in enumerate(av.open(src).decode(video=0)):
    if i % 2 == 0:
        n += 1
        for p in s.encode(av.VideoFrame.from_image(f.to_image().resize((1280, 720), Image.LANCZOS))): out.mux(p)
for p in s.encode(): out.mux(p)
out.close(); print(n, "frames,", round(n / 15, 1), "s")
