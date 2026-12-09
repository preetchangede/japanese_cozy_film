"""Assemble 1:1 4K crop comparisons (lanczos | animevideov3 | anime6b) from study PNGs."""
import cv2, numpy as np, sys
R = "/content/apfy/study"
CROPS = {  # key: [(x, y, w, h), ...] in 3840x2160 pixels
    "04": [(2460, 240, 480, 420), (1500, 1500, 660, 420), (3480, 0, 360, 900)],
    "07": [(1020, 540, 380, 420), (2760, 330, 380, 420), (1980, 1680, 480, 330)],
    "05": [(0, 1200, 480, 480), (2880, 780, 380, 720)],
    "08": [(1740, 1440, 900, 540), (0, 780, 420, 420), (2640, 0, 720, 600)],
}
for key, crops in CROPS.items():
    ims = [cv2.imread(f"{R}/{key}_{t}.png", cv2.IMREAD_UNCHANGED) for t in ("lanczos", "animevideov3_filt", "anime6b_filt")]
    for ci, (x, y, w, h) in enumerate(crops):
        row = [cv2.putText((im[y:y+h, x:x+w] / 257).astype(np.uint8).copy(), lab, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
               for im, lab in zip(ims, ("lanczos", "animev3", "anime6b"))]
        sheet = np.concatenate([np.concatenate([r, np.full((h, 6, 3), 255, np.uint8)], 1) for r in row], 1)
        cv2.imwrite(f"{R}/sheet_{key}_{ci}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
print("ok")
