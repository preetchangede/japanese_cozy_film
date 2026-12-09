import numpy as np, cv2, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from io_util import save_png
from PIL import Image, ImageDraw, ImageFont
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
crops = {"04_face": ("04", 2380, 330, 640, 420), "04_hands": ("04", 1560, 1560, 640, 420), "08_sandals": ("08", 1300, 1150, 640, 420), "05_ferns": ("05", 2700, 1550, 640, 420), "04_shoji": ("04", 3300, 300, 520, 420)}
for cname, (k, x, y, w, h) in crops.items():
    tiles = []
    for m in ["lanczos", "animevideov3", "generalv3"]:
        a = np.load(f"/home/user/work/frames/up/{k}_{m}.npy").astype(np.float32)[y:y+h, x:x+w]
        im = Image.fromarray((np.clip(a,0,1)*255+0.5).astype(np.uint8)); d = ImageDraw.Draw(im); d.rectangle([0,0,200,30], fill=(0,0,0)); d.text((6,3), m, font=font, fill=(255,255,255))
        tiles.append(np.asarray(im))
    Image.fromarray(np.concatenate(tiles, 1)).save(f"/home/user/work/frames/up/cmp_{cname}.png")
print("ok")
