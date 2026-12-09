import numpy as np, cv2, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from PIL import Image, ImageDraw, ImageFont
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
def hybrid(L, E, k):
    E_low = cv2.resize(cv2.resize(E, (1280, 720), interpolation=cv2.INTER_AREA), (3840, 2160), interpolation=cv2.INTER_LANCZOS4)
    return np.clip(L + k * (E - E_low), 0, 1)
crops = {"04_face": ("04", 2380, 330, 640, 420), "04_hands": ("04", 1560, 1560, 640, 420), "08_sandals": ("08", 1300, 1150, 640, 420), "05_ferns": ("05", 2700, 1550, 640, 420)}
cache = {}
for cname, (k, x, y, w, h) in crops.items():
    if k not in cache:
        L = np.load(f"frames/up/{k}_lanczos.npy").astype(np.float32); E = np.load(f"frames/up/{k}_animevideov3.npy").astype(np.float32)
        cache[k] = (L, hybrid(L, E, 0.8))
    L, Hy = cache[k]
    tiles = []
    for lab, a in [("lanczos", L), ("hybrid k=0.8", Hy)]:
        im = Image.fromarray((np.clip(a[y:y+h, x:x+w],0,1)*255+0.5).astype(np.uint8)); d = ImageDraw.Draw(im); d.rectangle([0,0,200,30], fill=(0,0,0)); d.text((6,3), lab, font=font, fill=(255,255,255)); tiles.append(np.asarray(im))
    Image.fromarray(np.concatenate(tiles, 1)).save(f"frames/up/hyb_{cname}.png")
