import sys, os, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
from io_util import *
import stabilize
def hf(x):
    g = luma(x); return np.abs(4*g[1:-1,1:-1]-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]).mean()*1000
for name in ['01_Morning Hills','08_At the Threshold','07_Tea Between Us','03_Water Rings']:
    fr = list(decode_frames(f'src/{name}.mp4', count=72))
    t=time.time(); st = stabilize.stabilize_clip(fr); dt=time.time()-t
    for lab, seq in [('orig', fr), ('stab', st)]:
        d = [np.abs(luma(seq[i])-luma(seq[i-1])).mean()*1000 for i in range(1, len(seq))]
        print(f"{name[:20]:20s} {lab} diffs f29-35: {' '.join(f'{v:.1f}' for v in d[28:35])}  max {max(d):.1f} | HF f20 {hf(seq[20]):.1f} f31 {hf(seq[31]):.1f} f34 {hf(seq[34]):.1f}")
    print(f"   {dt/len(fr):.2f}s/frame")
    if name.startswith('07'):
        save_png(np.concatenate([fr[40], st[40]], 1), 'frames/stab_07_f40.png')
