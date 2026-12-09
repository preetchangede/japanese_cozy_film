"""Sound design and mix for 'A Place for You'.

Water-and-foley mix (no music), per the post-production handoff:
  * each shot keeps its own generated sync audio, trimmed to picture,
    with its foley transients (cup, cushion, tray, footsteps) tamed by a
    fast compressor keyed above the steady water bed
  * a continuous, seamless water bed built granularly from the waterfall
    in 'The Open Door', filtered for camera distance, glues the cuts and
    pre-laps the falls under the end of the opening landscape (J-cut)
  * a restrained fuurin (wind-bell) chime - the chime that hangs beside the
    teahouse door - rings as the screen opens, and once more, faintly,
    under the closing title
  * short equal-power crossfades at every cut; gentle HPF; loudness
    normalised to -18 LUFS integrated, true peak <= -1.5 dBTP
"""
import sys, os, json, subprocess
import numpy as np
import soundfile as sf
from scipy import signal

SR = 48000
FPS = 24
W = "/home/user/work"
EDL = json.load(open(f"{W}/edit/edl.json"))

rng = np.random.default_rng(20261209)


def db(x):
    return 10 ** (x / 20)


def load(k):
    name = [f for f in os.listdir(f"{W}/audio") if f.startswith(k + "_")][0]
    x, sr = sf.read(f"{W}/audio/{name}", dtype="float32", always_2d=True)
    assert sr == SR
    return x


def hpf(x, fc, order=2):
    sos = signal.butter(order, fc, "highpass", fs=SR, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)


def lpf(x, fc, order=2):
    sos = signal.butter(order, fc, "lowpass", fs=SR, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)


def shelf(x, fc, gain_db, kind="high"):
    """first-order-ish shelf via parallel filtered path"""
    part = (hpf if kind == "high" else lpf)(x, fc, 1)
    return (x + (db(gain_db) - 1) * part).astype(np.float32)


def compress_transients(x, over_db=8.0, ratio=4.0, attack_ms=1.5, release_ms=140.0):
    """Fast compressor whose threshold sits `over_db` above the clip's median
    (bed) level: steady ambience passes untouched, foley peaks are tamed."""
    mono = np.sqrt((x ** 2).mean(1))
    win = int(0.005 * SR)
    env = np.sqrt(np.convolve(mono ** 2, np.ones(win) / win, "same") + 1e-12)
    lev = 20 * np.log10(env)
    thr = np.median(lev) + over_db
    gr = np.where(lev > thr, (lev - thr) * (1 - 1 / ratio), 0.0)
    # attack/release smoothing of gain reduction
    a_a = np.exp(-1 / (attack_ms * 1e-3 * SR)); a_r = np.exp(-1 / (release_ms * 1e-3 * SR))
    sm = np.zeros_like(gr); g = 0.0
    for i, v in enumerate(gr):
        c = a_a if v > g else a_r
        g = c * g + (1 - c) * v
        sm[i] = g
    return (x * db(-sm)[:, None]).astype(np.float32), float(sm.max())


def tame_birds(x, over_db=6.0, ratio=3.0, lo=3000, hi=9000):
    """Split-band transient tamer for birdsong: the 3-9 kHz band (zero-phase,
    complementary split) is compressed above its own median level, so chirp
    peaks drop while the steady 'air' of the ambience is untouched."""
    sos = signal.butter(4, [lo, hi], "bandpass", fs=SR, output="sos")
    hb = signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)
    hb_c, gr = compress_transients(hb, over_db=over_db, ratio=ratio, attack_ms=3.0, release_ms=120.0)
    return (x - hb + hb_c).astype(np.float32), gr


BIRDS = {"01": (5.0, 4.0), "08": (5.0, 4.0)}   # (over_db, ratio); others get (8, 3)


def loudness(x):
    """integrated LUFS (BS.1770 via ffmpeg)"""
    p = f"{W}/audio/_tmp_meas.wav"
    sf.write(p, x, SR, subtype="FLOAT")
    out = subprocess.run(["ffmpeg", "-nostats", "-i", p, "-af", "loudnorm=print_format=json", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    j = json.loads(out[out.rfind("{"):])
    return float(j["input_i"]), float(j["input_tp"])


# ---------------------------------------------------------------- water bed
def granular_bed(src, seconds, grain=1.2, exclude=()):
    """Seamless constant-power granular texture from a noisy source."""
    n = int(seconds * SR); g = int(grain * SR); hop = g // 2
    win = np.sin(np.pi * (np.arange(g) + 0.5) / g).astype(np.float32)  # sqrt-Hann: constant power at 50%
    valid = []
    for s in range(0, len(src) - g, int(0.05 * SR)):
        t0, t1 = s / SR, (s + g) / SR
        if not any(t1 > a and t0 < b for a, b in exclude):
            valid.append(s)
    out = np.zeros((n + g, 2), np.float32)
    for pos in range(0, n, hop):
        for ch in range(2):  # independent grains per channel -> wide, decorrelated
            s = valid[rng.integers(len(valid))]
            out[pos:pos + g, ch] += src[s:s + g, ch] * win
    return out[:n]


# ---------------------------------------------------------------- fuurin
def fuurin(strikes=((0.0, 1.0), (0.31, 0.55), (0.86, 0.32), (1.62, 0.16)), f0=1568.0, dur=5.0):
    """Small iron wind-bell: inharmonic partials, each a slightly detuned
    pair (slow shimmer), exponential decays; soft clapper tick on strike."""
    n = int(dur * SR); t = np.arange(n) / SR
    ratios = [1.0, 2.31, 2.83, 4.07, 5.52, 7.11]
    amps = [1.0, 0.42, 0.30, 0.17, 0.09, 0.05]
    t60 = [3.6, 2.0, 1.6, 1.0, 0.7, 0.45]
    out = np.zeros((n, 2), np.float32)
    for ts, a in strikes:
        k = int(ts * SR); tt = t[: n - k]
        tone = np.zeros_like(tt)
        for r, am, T in zip(ratios, amps, t60):
            f = f0 * r * (1 + rng.normal(0, 0.0015))
            dec = np.exp(-6.91 * tt / T)
            tone += am * dec * (np.sin(2 * np.pi * f * tt + rng.uniform(0, 6.28)) +
                                0.8 * np.sin(2 * np.pi * (f + 0.9 + 0.4 * r) * tt + rng.uniform(0, 6.28)))
        click = rng.normal(0, 1, len(tt)) * np.exp(-tt / 0.0025)
        click = signal.sosfilt(signal.butter(2, [2500, 7000], "bandpass", fs=SR, output="sos"), click)
        s = (tone * 0.5 + 0.35 * click) * a
        attack = np.minimum(1, tt / 0.0015)
        s = s * attack
        out[k:, 0] += s * 0.92; out[k:, 1] += s * 1.0
    # small airy room: exponentially decaying stereo noise IR
    ir_n = int(1.3 * SR); ti = np.arange(ir_n) / SR
    ir = rng.normal(0, 1, (ir_n, 2)) * np.exp(-6.91 * ti / 1.3)[:, None]
    ir = lpf(ir.astype(np.float32), 6000)
    ir /= np.sqrt((ir ** 2).sum(0))
    wet = np.stack([signal.fftconvolve(out[:, c], ir[:, c])[:n] for c in range(2)], 1)
    y = out + 0.45 * wet
    y = hpf(y, 400)
    return (y / np.abs(y).max()).astype(np.float32)


def tp_limit(x, ceiling_db=-1.6, look_ms=4.0, release_ms=90.0, os_=4):
    """Look-ahead true-peak limiter: 4x oversampled peak detection, gain
    computed as a running minimum over the look-ahead window then smoothed
    (release), so gain reduction is already in place before each peak."""
    up = signal.resample_poly(x, os_, 1, axis=0)
    pk = np.abs(up).max(1).reshape(-1, os_).max(1)[: len(x)]
    need = np.minimum(1.0, db(ceiling_db) / np.maximum(pk, 1e-9))
    L = int(look_ms * 1e-3 * SR)
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(need, size=2 * L + 1, mode="nearest")
    a_r = np.exp(-1 / (release_ms * 1e-3 * SR))
    sm = np.empty_like(g); v = 1.0
    for i, t in enumerate(g):
        v = t if t < v else a_r * v + (1 - a_r) * t
        sm[i] = v
    # symmetric smoothing (edge-padded) turns the attack into a ramp; since
    # every value in the window is <= the gain each peak needs, the average
    # is too, so the ceiling still holds
    k = np.hanning(2 * L + 1); k /= k.sum()
    sm = np.convolve(np.pad(sm, (L, L), mode="edge"), k, "valid")
    return (x * sm[:, None]).astype(np.float32), float(-20 * np.log10(sm.min()))


def place(bus, x, t, gain=1.0):
    i = int(round(t * SR))
    j = min(len(bus), i + len(x))
    if j > i:
        bus[i:j] += x[: j - i] * gain


def fade_env(n, fin, fout):
    e = np.ones(n, np.float32)
    if fin > 0:
        a = np.arange(fin) / fin; e[:fin] = np.sin(a * np.pi / 2) ** 2
    if fout > 0:
        a = np.arange(fout) / fout; e[n - fout:] = np.cos(a * np.pi / 2) ** 2
    return e


def main():
    total = EDL["total_frames"] / FPS
    N = int(round(total * SR))
    sync = np.zeros((N, 2), np.float32)
    bed = np.zeros((N, 2), np.float32)
    fx = np.zeros((N, 2), np.float32)
    report = {}

    # ---------------- sync tracks
    XF = int(0.125 * SR)  # half-length of cut crossfade (0.25 s total)
    for sh in EDL["shots"]:
        k = sh["key"]
        x = load(k)
        x = hpf(x, 45)
        x, grmax = compress_transients(x, **sh.get("comp", {}))
        x, bird_gr = tame_birds(x, *BIRDS.get(k, (8.0, 3.0)))
        src_in = sh["src_in"] / FPS; dur = sh["frames"] / FPS
        a = int(round(src_in * SR)); b = int(round((src_in + dur) * SR))
        # handles for the cut crossfades: real material where it exists,
        # reflected (time-reversed continuation) otherwise.  The first shot
        # gets a longer head handle so its ambience fades in under the head
        # black and leads the picture.
        pre_n = int(round(EDL["head_black"] / FPS * SR)) if sh["idx"] == 0 else XF
        pre = x[a:a + pre_n][::-1] if a < pre_n else x[a - pre_n:a]
        post_avail = x[b:b + XF]
        p = len(post_avail)
        post = post_avail if p >= XF else np.concatenate([post_avail, x[b + p - (XF - p):b + p][::-1]])
        seg = np.concatenate([pre, x[a:b], post])
        last = sh["idx"] == len(EDL["shots"]) - 1
        # the last shot's sound recedes with the picture fade to black
        fout_n = int(round(EDL["video_fade_out"]["frames"] / FPS * SR)) + XF if last else 2 * XF
        env = fade_env(len(seg), 2 * XF if sh["idx"] > 0 else pre_n, fout_n)
        seg = seg * env[:, None]
        # per-shot level: measure the shot's own loudness and set to target
        li, _ = loudness(x[a:b])
        g = db(sh["level"] - li)
        place(sync, seg, sh["tl_in"] / FPS - pre_n / SR, g)
        report[k] = dict(measured_lufs=round(li, 1), gain_db=round(sh["level"] - li, 1), transient_gr_db=round(grmax, 1), bird_gr_db=round(bird_gr, 1))

    # ---------------- continuous water bed
    falls = load("02")
    raw_bed = granular_bed(hpf(falls, 60), total + 2, exclude=[(3.2, 4.4)])
    near = raw_bed
    far = shelf(lpf(raw_bed, 2400, 2), 300, -3, "low")
    bed_li, _ = loudness(far)
    # automation: list of (time_s, level_LUFS, which) points, linear interpolated in dB
    def automate(points):
        ts = np.array([p[0] for p in points]); ls = np.array([p[1] for p in points])
        t = np.arange(N) / SR
        return db(np.interp(t, ts, ls))
    far_auto = automate(EDL["bed_far"]) * db(-bed_li)
    near_li, _ = loudness(near)
    near_auto = automate(EDL["bed_near"]) * db(-near_li)
    bed = far[:N] * far_auto[:, None] + near[:N] * near_auto[:, None]

    # ---------------- fuurin
    ch = fuurin()
    for t, lvl in EDL["chimes"]:
        place(fx, ch, t, db(lvl))

    mix = sync + bed + fx
    # master fade in/out
    fin = int(EDL["audio_fade_in"] * SR); fout = int(EDL["audio_fade_out"] * SR)
    mix *= fade_env(N, fin, fout)[:, None]
    mix = hpf(mix, 30)

    li, tp = loudness(mix)
    target = EDL["target_lufs"]
    mix *= db(target - li)
    li2, tp2 = loudness(mix)
    lim_gr = 0.0
    for _ in range(3):
        if tp2 <= -1.5:
            break
        mix, lim_gr = tp_limit(mix, ceiling_db=-1.7)
        li2, tp2 = loudness(mix)
    report["limiter_max_gr_db"] = round(lim_gr, 2)
    out = f"{W}/audio/mix_v{EDL.get('version', 1)}.wav"
    sf.write(out, mix, SR, subtype="PCM_24")
    sf.write(f"{W}/audio/stem_sync.wav", sync * db(target - li), SR, subtype="PCM_24")
    sf.write(f"{W}/audio/stem_bed.wav", bed * db(target - li), SR, subtype="PCM_24")
    sf.write(f"{W}/audio/stem_fx.wav", fx * db(target - li), SR, subtype="PCM_24")
    report["master"] = dict(lufs=round(li2, 2), true_peak=round(tp2, 2), file=out)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
