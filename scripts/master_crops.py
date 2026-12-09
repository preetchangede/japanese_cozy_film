import subprocess, numpy as np, cv2, sys
M = "/content/apfy/out/master_prores_hq.mov"
CROPS = {108: [(860, 120, 900, 520, "sky")], 1164: [(980, 560, 520, 470, "man"), (2700, 330, 520, 470, "woman")],
         1500: [(1700, 930, 460, 160, "title")], 636: [(1450, 1450, 760, 470, "cups")]}
out = []
for f, cs in CROPS.items():
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", M, "-vf", f"select=eq(n\\,{f}),zscale=m=709:min=709:rin=limited:r=full,format=rgb48le",
                          "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True).stdout
    im = np.frombuffer(raw, "<u2").reshape(2160, 3840, 3)
    for x, y, w, h, lab in cs:
        c = (im[y:y + h, x:x + w] / 257.0)
        if lab == "title":
            c = np.clip(c * 1.0, 0, 255)
        c = c.astype(np.uint8)[..., ::-1].copy()
        cv2.imwrite(f"/content/apfy/crop_{f}_{lab}.png", c)
        if lab == "sky":   # banding probe: exaggerated contrast of the sky gradient
            hp = c.astype(np.float32) - cv2.GaussianBlur(c.astype(np.float32), (0, 0), 25)
            cv2.imwrite(f"/content/apfy/crop_{f}_sky_x8.png", np.clip(128 + hp * 8, 0, 255).astype(np.uint8))
print("ok")
