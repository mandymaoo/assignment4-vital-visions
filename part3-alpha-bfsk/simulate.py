"""Make a synthetic phone video of transmitter.html (60 Hz screen, camera exposure, noise, exposure drift) to test decode.py.

    python simulate.py sim.mp4 FPS SECONDS F0 F1 TSYM DALPHA SCREEN_FRACTION NOISE
    python simulate.py sim.mp4 240 20 20 30 0.1 0.1 0.35 6
"""
import sys, numpy as np, cv2
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode import build_packet

def alpha_at(t, words, f0, f1, tsym, dalpha, idle):
    pk = [(w, build_packet(w)) for w in words]
    durs = [idle + len(b) * tsym for _, b in pk]
    tc = t % sum(durs); i = 0
    while tc >= durs[i]:
        tc -= durs[i]; i += 1
    if tc < idle: return 0.0
    k = int((tc - idle) // tsym); tau = tc - idle - k * tsym
    f = f1 if pk[i][1][k] else f0
    return dalpha if (f * tau + 0.25) % 1 < 0.5 else 0.0

def make(path, fps, seconds, words, f0, f1, tsym, dalpha, idle=1.0, screen_frac=0.6, noise=2.0, seed=0, t_off=0.37):
    rng = np.random.default_rng(seed)
    W, H = 320, 180
    yy, xx = np.mgrid[0:H, 0:W]
    pic = 120 + 60 * np.sin(xx / 25.0) * np.cos(yy / 30.0) + 40 * (yy / H)      # static picture
    sw, sh = int(W * screen_frac), int(H * screen_frac)
    x0, y0 = (W - sw) // 2, (H - sh) // 2
    on_screen = np.zeros((H, W), bool); on_screen[y0:y0 + sh, x0:x0 + sw] = True
    room = 60 + 0 * xx
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H), isColor=False)
    exp = 0.5 / fps
    for n in range(int(seconds * fps)):
        t = n / fps + t_off
        # camera integrates the 60 Hz display over the exposure time
        sub = np.linspace(t, t + exp, 6)
        a = np.mean([alpha_at(np.floor(s * 60) / 60, words, f0, f1, tsym, dalpha, idle) for s in sub])
        gain = 1 + 0.05 * np.sin(2 * np.pi * 0.2 * t)                                  # auto-exposure drift
        img = np.where(on_screen, pic * (1 - a), room) * gain + rng.normal(0, noise, (H, W))
        out.write(np.clip(img, 0, 255).astype(np.uint8))
    out.release()

if __name__ == "__main__":
    words = ["HELLO", "CMU", "HEINZ", "VITAL"]
    make(*sys.argv[1:2], fps=float(sys.argv[2]), seconds=float(sys.argv[3]), words=words,
         f0=float(sys.argv[4]), f1=float(sys.argv[5]), tsym=float(sys.argv[6]), dalpha=float(sys.argv[7]),
         screen_frac=float(sys.argv[8]), noise=float(sys.argv[9]))
