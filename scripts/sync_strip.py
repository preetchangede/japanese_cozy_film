import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from io_util import *
from PIL import Image, ImageDraw, ImageFont
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
src, frames, box, out, cols = sys.argv[1], eval(sys.argv[2]), eval(sys.argv[3]), sys.argv[4], int(sys.argv[5])
x0, y0, x1, y1 = box
want = set(frames); tiles = {}
for i, fr in enumerate(decode_frames(src)):
    if i in want:
        im = Image.fromarray(to_u8(fr[y0:y1, x0:x1])); d = ImageDraw.Draw(im); d.rectangle([0,0,46,18], fill=(0,0,0)); d.text((3,2), f"f{i}", font=font, fill=(255,255,0)); tiles[i] = np.asarray(im)
    if i > max(frames): break
ts = [tiles[f] for f in frames]
while len(ts) % cols: ts.append(np.zeros_like(ts[0]))
rows = [np.concatenate(ts[r:r+cols], 1) for r in range(0, len(ts), cols)]
Image.fromarray(np.concatenate(rows, 0)).save(out)
