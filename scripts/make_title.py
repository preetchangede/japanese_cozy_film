"""End title mask: 'A Place for You', tracked Cormorant Garamond, rendered at 2x and
area-downsampled for clean antialiasing. White-on-black 8-bit mask (colour is
applied in render_gpu.py)."""
import sys
from PIL import Image, ImageDraw, ImageFont
FONT_DIR = "/home/user/work/fonts"


def render(text, font, size, tracking_em, out, W=3840, H=2160, ss=2, y_frac=0.475):
    ft = ImageFont.truetype(f"{FONT_DIR}/{font}", size * ss)
    adv = [ft.getlength(c) for c in text]
    track = tracking_em * size * ss
    total = sum(adv) + track * (len(text) - 1)
    im = Image.new("L", (W * ss, H * ss), 0)
    d = ImageDraw.Draw(im)
    asc, desc = ft.getmetrics()
    # vertically centre on the x-height band, not the full ascender box
    bbox = ft.getbbox("x")
    xh_mid = (bbox[1] + bbox[3]) / 2
    x = (W * ss - total) / 2
    y = H * ss * y_frac - xh_mid
    for c, a in zip(text, adv):
        d.text((x, y), c, font=ft, fill=255)
        x += a + track
    im = im.resize((W, H), Image.BOX)
    im.save(out)


if __name__ == "__main__":
    render("A Place for You", "CormorantGaramond-Light.woff", 150, 0.045, "/home/user/work/title/title_light.png")
    render("A Place for You", "CormorantGaramond-Regular.woff", 138, 0.045, "/home/user/work/title/title_regular.png")
