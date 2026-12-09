"""Per-shot short-term (3 s) loudness profile of a mix, BS.1770 K-weighting @48k."""
import sys, numpy as np, soundfile as sf
from scipy import signal
x, sr = sf.read(sys.argv[1]); assert sr == 48000
x = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], x, axis=0)
x = signal.lfilter([1.0, -2.0, 1.0], [1, -1.99004745483398, 0.99007225036621], x, axis=0)
ms = (x ** 2).sum(1)
def lk(a, b):
    a, b = max(0, int(a * sr)), int(b * sr); return -0.691 + 10 * np.log10(ms[a:b].mean() + 1e-12)
shots = [(0.5, '01'), (8.5, '02'), (15.5, '03'), (22.5, '04'), (30.5, '05'), (37.5, '06'), (44.5, '07'), (52.5, '08'), (60.5, 'title'), (66, '')]
for (a, k), (b, _) in zip(shots[:-1], shots[1:]):
    S = [lk(t - 1.5, t + 1.5) for t in np.arange(a + 0.5, b - 0.2, 0.25)]
    M = [lk(t - 0.2, t + 0.2) for t in np.arange(a, b, 0.1)]
    print(f"{k:5s} whole {lk(a, b):6.1f}  S min {min(S):6.1f} med {np.median(S):6.1f} max {max(S):6.1f}  M max {max(M):6.1f}")
