"""Before/after storyboard strip of representative frames."""
import sys, os
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
from io_util import *
import importlib, grade
from PIL import Image, ImageDraw, ImageFont
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
PICK = [("01", "096"), ("02", "084"), ("03", "084"), ("04", "072"), ("05", "084"), ("06", "096"), ("07", "191"), ("08", "096")]
def tile(img, label):
    im = Image.fromarray(to_u8(cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)))
    d = ImageDraw.Draw(im); d.text((6, 4), label, font=font, fill=(255, 255, 255))
    return np.asarray(im)
def strip(fn, out):
    rows = []
    for k, n in PICK:
        src = load_image(f"/home/user/work/frames/full/{k}_{n}.png")
        rows.append((tile(src, k + " src"), tile(fn(src, k), k + " graded")))
    a = np.concatenate([np.concatenate([r[0] for r in rows[:4]], 1), np.concatenate([r[1] for r in rows[:4]], 1),
                        np.concatenate([r[0] for r in rows[4:]], 1), np.concatenate([r[1] for r in rows[4:]], 1)], 0)
    Image.fromarray(a).save(out)
if __name__ == "__main__":
    strip(lambda im, k: grade.grade(im, k), sys.argv[1] if len(sys.argv) > 1 else "/home/user/work/frames/storyboard.png")
