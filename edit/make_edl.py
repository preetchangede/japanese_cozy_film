import json
FPS = 24
HEAD = 12                     # 0.5 s black head
shots = [("01", "Morning Hills", 192), ("02", "The Open Door", 168), ("03", "Water Rings", 168),
         ("04", "A Second Cup", 192), ("05", "Someone Is Coming", 168), ("06", "Making Room", 168),
         ("07", "Tea Between Us", 192), ("08", "At the Threshold", 192)]
levels = {"01": -24.0, "02": -20.0, "03": -22.0, "04": -23.0, "05": -22.0, "06": -23.0, "07": -23.0, "08": -26.0}
comp = {"04": dict(over_db=7.0, ratio=4.0), "05": dict(over_db=6.0, ratio=5.0), "06": dict(over_db=7.0, ratio=4.0),
        "07": dict(over_db=7.0, ratio=5.0)}
tl = HEAD; S = []
for i, (k, name, n) in enumerate(shots):
    S.append(dict(idx=i, key=k, name=name, src_in=0, frames=n, tl_in=tl, level=levels[k], comp=comp.get(k, dict(over_db=10.0, ratio=3.0))))
    tl += n
pic_end = tl                  # 1452
title_in = pic_end + 12       # black beat
title = dict(tl_in=title_in, fade_in=24, hold=60, fade_out=24)
total = title_in + 24 + 60 + 24 + 12
t = lambda f: round(f / FPS, 4)
s = [x["tl_in"] / FPS for x in S] + [pic_end / FPS]
edl = dict(version=1, fps=FPS, width=3840, height=2160, head_black=HEAD, total_frames=total,
           picture_frames=pic_end - HEAD, shots=S, title=title,
           video_fade_in=dict(start=HEAD, frames=36), video_fade_out=dict(end=pic_end, frames=48),
           audio_fade_in=1.0, audio_fade_out=2.5, target_lufs=-18.0,
           # water-bed automation (time s, LUFS); -70 = silent
           bed_near=[(0, -70), (s[1] - 1.6, -70), (s[1] - 0.05, -25), (s[1] + 0.25, -29), (s[1] + 1.2, -70), (total / FPS, -70)],
           bed_far=[(0, -70), (s[1] - 0.6, -70), (s[1] + 0.3, -32), (s[2] - 0.3, -32), (s[2] + 0.3, -30), (s[3] - 0.3, -30),
                    (s[3] + 0.3, -31), (s[4] - 0.3, -31), (s[4] + 0.3, -35), (s[5] - 0.3, -35), (s[5] + 0.3, -31),
                    (s[7] - 0.3, -31), (s[7] + 0.4, -28), (s[8], -28), (total / FPS - 2.0, -31), (total / FPS, -70)],
           chimes=[(s[1] + 1.4, -24.0), (title_in / FPS + 0.3, -31.0)])
json.dump(edl, open("/home/user/work/edit/edl.json", "w"), indent=1)
print("total", total, "frames =", total / FPS, "s | picture", pic_end - HEAD, "frames | shot starts (s):", [round(x, 3) for x in s])
