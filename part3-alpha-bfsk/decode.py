"""
Alpha-channel BFSK receiver (offline decoder for a phone video of transmitter.html).

Example:
    python decode.py IMG_1234.MOV --f0 20 --f1 30 --tsym 0.1 --expect "HELLO|CMU|HEINZ|VITAL" \
                     --dalpha 0.1 --distance 40 --csv results.csv

Steps
  1. Per frame: brightness of the screen region (auto-detected from the pixels that flicker
     at f0/f1, or --roi x,y,w,h).
  2. High-pass filter to remove DC, ambient-light drift and auto-exposure changes.
  3. Sliding-window tone energies E0(t), E1(t) at f0 and f1 (one bit long), i.e. an FFT bin
     evaluated at every start time. d(t) = (E1 - E0) / (E1 + E0).
  4. Packet sync: correlate d(t) at bit spacing with the Barker-7 preamble 1110010.
  5. Each bit = sign of d at its slot -> length byte -> payload bytes -> text.
  6. Compare with --expect: bit error rate and data rate, optionally appended to a CSV.
"""
import argparse, csv, os, sys
import numpy as np
import cv2
from scipy.signal import butter, sosfiltfilt, find_peaks

PREAMBLE = np.array([1, 1, 1, 0, 0, 1, 0])
DS_W, DS_H = 96, 54            # frames are downsampled to this size for ROI detection


# ---------------------------------------------------------------- packet format
def bytes_to_bits(bs):
    return [(b >> i) & 1 for b in bs for i in range(7, -1, -1)]


def build_packet(word):
    payload = word.encode("utf-8")[:255]
    return list(PREAMBLE) + bytes_to_bits([len(payload)]) + bytes_to_bits(payload)


def bits_to_text(bits):
    by = bytes(int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits) - 7, 8))
    return by.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- video -> brightness signal
def read_video(path, fps_override=None, max_seconds=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS)
    small = []
    full_shape = None
    while True:
        ok, f = cap.read()
        if not ok or (max_seconds and len(small) >= max_seconds * fps):
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        full_shape = g.shape
        small.append(cv2.resize(g, (DS_W, DS_H), interpolation=cv2.INTER_AREA).astype(np.float32))
    cap.release()
    return np.stack(small), fps, full_shape


def highpass(x, fs, fc):
    sos = butter(3, fc / (fs / 2), btype="highpass", output="sos")
    return sosfiltfilt(sos, x, axis=0)


def screen_signal(frames, fs, f0, f1, roi=None, full_shape=None):
    """Average brightness of the pixels that carry the data."""
    if roi is not None:
        x, y, w, h = roi
        sx, sy = DS_W / full_shape[1], DS_H / full_shape[0]
        mask = np.zeros((DS_H, DS_W), bool)
        mask[int(y * sy):int((y + h) * sy) + 1, int(x * sx):int((x + w) * sx) + 1] = True
    else:
        # band energy around f0..f1 per pixel; the screen is where the alpha flicker is strongest
        lo, hi = 0.7 * min(f0, f1), min(1.3 * max(f0, f1), 0.45 * fs)
        sos = butter(3, [lo / (fs / 2), hi / (fs / 2)], btype="bandpass", output="sos")
        energy = (sosfiltfilt(sos, frames, axis=0) ** 2).mean(0)
        energy /= frames.mean(0) + 1.0                       # favour relative (alpha) changes
        mask = (energy >= np.quantile(energy, 0.85)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n > 1:                                            # keep the largest blob = the screen
            mask = lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = mask.astype(bool)
        if mask.sum() < 4:
            mask = energy >= np.quantile(energy, 0.85)
    return frames[:, mask].mean(1), mask


# ---------------------------------------------------------------- BFSK demodulation
def tone_energy(x, fs, f, win):
    """|sum_{m<win} x[n+m] e^{-j 2 pi f m / fs}| for every start index n (sliding single-bin DFT)."""
    n = np.arange(len(x))
    z = x * np.exp(-2j * np.pi * f * n / fs)
    cs = np.concatenate([[0], np.cumsum(z)])
    return np.abs(cs[win:] - cs[:-win])                  # length len(x) - win + 1


def demodulate(sig, fs, f0, f1, tsym):
    x = highpass(sig - sig.mean(), fs, max(0.5, 0.4 * min(f0, f1)))
    margin = int(round(0.1 * tsym * fs))                  # ignore the edges of each bit
    win = max(2, int(round(tsym * fs)) - 2 * margin)
    e0, e1 = tone_energy(x, fs, f0, win), tone_energy(x, fs, f1, win)
    d = (e1 - e0) / (e1 + e0 + 1e-12)
    return x, d, e0 + e1, margin


def find_packets(d, energy, fs, tsym, margin, idle):
    """Start indices (in samples) of every packet, via preamble correlation."""
    step = tsym * fs
    pre = 2 * PREAMBLE - 1
    span = int(round((len(PREAMBLE) - 1) * step))
    n_cand = len(d) - span
    if n_cand <= 0:
        return [], np.array([])
    idx = (np.arange(len(PREAMBLE)) * step).round().astype(int)
    score = np.array([np.dot(pre, d[s + idx]) for s in range(n_cand)]) / len(PREAMBLE)
    thr = max(0.2, 0.6 * score.max())                    # relative threshold: works for weak links too
    peaks, _ = find_peaks(score, height=thr, distance=max(1, int(len(PREAMBLE) * step)))
    # the gap before a real packet carries no tone: reject preamble look-alikes inside a payload
    win = max(2, int(round(step)) - 2 * margin)
    lo_off = int(0.9 * idle * fs)                        # energy windows that lie entirely inside the idle gap
    keep = []
    for p in peaks:
        b0 = p - margin - lo_off
        b1 = p - margin - win
        if b0 < 0 or b1 <= b0:
            continue                                     # packet began before the recording: cannot verify its gap
        before = energy[b0:b1]
        during = energy[p: p + span]
        if np.percentile(before, 90) < 0.5 * during.mean():
            keep.append(p)
    return [p - margin for p in keep], score      # p is the window start = bit start + margin


def read_bits(d, start, n, fs, tsym, margin):
    out = []
    for k in range(n):
        i = int(round(start + margin + k * tsym * fs))
        if i >= len(d):
            return None
        out.append(1 if d[i] > 0 else 0)
    return out


def decode(sig, fs, args, expected_words):
    x, d, energy, margin = demodulate(sig, fs, args.f0, args.f1, args.tsym)
    starts, score = find_packets(d, energy, fs, args.tsym, margin, args.idle)
    results = []
    for s in starts:
        hdr = read_bits(d, s, len(PREAMBLE) + 8, fs, args.tsym, margin)
        if hdr is None:
            continue
        n_bytes = int("".join(map(str, hdr[len(PREAMBLE):])), 2)
        exp = None
        if expected_words:
            # the transmitter cycles through the words; pick the one this packet matches best
            # prefer words whose length matches the received length byte; skip packets cut off by the video end
            cands = [(w, build_packet(w)) for w in expected_words if len(w.encode("utf-8")) == n_bytes] \
                or [(w, build_packet(w)) for w in expected_words]
            scored = []
            for w, pk in cands:
                got = read_bits(d, s, len(pk), fs, args.tsym, margin)
                if got is None:
                    scored = []          # this packet runs past the end of the video
                    break
                scored.append((sum(a != b for a, b in zip(got, pk)), w, pk, got))
            if not scored:
                continue
            errs, w, pk, got = min(scored)
            exp = w
            payload_bits_tx = pk[len(PREAMBLE):]               # length byte + payload are data bits
            payload_bits_rx = got[len(PREAMBLE):]
            text = bits_to_text(payload_bits_rx[8:])
        else:
            got = read_bits(d, s, len(PREAMBLE) + 8 + 8 * n_bytes, fs, args.tsym, margin)
            if got is None:
                continue
            payload_bits_tx = payload_bits_rx = got[len(PREAMBLE):]
            text = bits_to_text(payload_bits_rx[8:])
        n_err = sum(a != b for a, b in zip(payload_bits_rx, payload_bits_tx))
        n_tot = len(PREAMBLE) + len(payload_bits_tx)
        dvals = [abs(d[int(round(s + margin + k * args.tsym * fs))]) for k in range(n_tot)]
        results.append(dict(t=s / fs, text=text, expected=exp, bits=len(payload_bits_tx), errors=n_err,
                            margin=float(np.mean(dvals)), span=(s, s + n_tot * args.tsym * fs)))
    return results, dict(x=x, d=d, score=score, starts=starts, margin=margin)


# ---------------------------------------------------------------- report
def plot(sig, fs, dbg, results, mask, out_png, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(sig)) / fs
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(t, dbg["x"], lw=0.6)
    ax[0].set_ylabel("brightness\n(high-passed)")
    ax[0].set_title(f"{os.path.basename(args.video)}  |  f0={args.f0} Hz, f1={args.f1} Hz, "
                    f"bit={args.tsym}s, Δα={args.dalpha}, distance={args.distance} cm")
    td = np.arange(len(dbg["d"])) / fs
    ax[1].plot(td, dbg["d"], lw=0.7)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylabel("d = (E1-E0)/(E1+E0)\n>0 → bit 1")
    ax[2].plot(np.arange(len(dbg["score"])) / fs, dbg["score"], lw=0.7, color="tab:purple")
    ax[2].set_ylabel("preamble\ncorrelation")
    for r in results:
        for a in ax:
            a.axvline(r["t"], color="tab:red", lw=0.8, alpha=0.6)
        ax[1].text(r["t"], 1.02, f'"{r["text"]}" ({r["errors"]} err)', fontsize=8, color="tab:red",
                   transform=ax[1].get_xaxis_transform())
    ax[2].set_xlabel("time (s)")
    ins = fig.add_axes([0.86, 0.72, 0.12, 0.12])
    ins.imshow(mask, cmap="gray"); ins.set_xticks([]); ins.set_yticks([]); ins.set_title("ROI", fontsize=7)
    fig.subplots_adjust(left=0.08, right=0.84, top=0.95, bottom=0.07, hspace=0.12)
    plt.savefig(out_png, dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--f0", type=float, default=20)
    ap.add_argument("--f1", type=float, default=30)
    ap.add_argument("--tsym", type=float, default=0.1, help="bit duration in seconds")
    ap.add_argument("--idle", type=float, default=1.0, help="gap between packets (s), informational")
    ap.add_argument("--expect", default=None, help='transmitted words, e.g. "HELLO|CMU" (needed for BER)')
    ap.add_argument("--fps", type=float, default=None, help="override the video frame rate (e.g. 240 for slo-mo)")
    ap.add_argument("--roi", default=None, help="screen region x,y,w,h in pixels (default: automatic)")
    ap.add_argument("--dalpha", type=float, default=None, help="Δα used (for the CSV/plots)")
    ap.add_argument("--distance", type=float, default=None, help="distance in cm (for the CSV/plots)")
    ap.add_argument("--csv", default=None, help="append a result row to this CSV")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--skip-edges", type=float, default=1.0,
                    help="seconds dropped at the start and end (slo-mo speed ramps); 0 to keep everything")
    args = ap.parse_args()

    cache = args.video + f".frames_{DS_W}x{DS_H}.npz"
    if os.path.exists(cache) and not args.max_seconds:      # reuse the downsampled frames of an earlier run
        z = np.load(cache)
        frames, fs, full_shape = z["frames"], float(args.fps or z["fs"]), tuple(z["shape"])
    else:
        frames, fs, full_shape = read_video(args.video, args.fps, args.max_seconds)
        try:
            np.savez_compressed(cache, frames=frames.astype(np.float16), fs=fs, shape=np.array(full_shape))
        except OSError:
            pass
        frames = frames.astype(np.float32)
    frames = frames.astype(np.float32)
    if max(args.f0, args.f1) >= fs / 2:
        print(f"WARNING: f1={max(args.f0, args.f1)} Hz is above the Nyquist limit of a {fs:.0f} fps video "
              f"({fs / 2:.0f} Hz). Record in slo-mo or use a lower-frequency preset.")
    roi = tuple(map(int, args.roi.split(","))) if args.roi else None
    # iPhone slo-mo clips ramp from normal speed into slow motion at the start and back at the end:
    # those frames are not evenly spaced in real time, so drop them
    e = int(args.skip_edges * fs)
    if e > 0 and len(frames) > 4 * e:
        frames = frames[e:-e]
    sig, mask = screen_signal(frames, fs, args.f0, args.f1, roi, full_shape)
    words = [w.strip() for w in args.expect.split("|")] if args.expect else None
    results, dbg = decode(sig, fs, args, words)

    print(f"\n{args.video}: {len(frames)} frames at {fs:.2f} fps ({len(frames) / fs:.1f} s)")
    print(f"Packets decoded: {len(results)}")
    for r in results:
        tag = f'  expected "{r["expected"]}"' if r["expected"] else ""
        print(f'  t={r["t"]:6.2f}s  received "{r["text"]}"{tag}  bit errors {r["errors"]}/{r["bits"]}')
    x = dbg["x"]
    busy = np.zeros(len(x), bool)
    for r in results:
        a, b = map(int, r["span"]); busy[max(a, 0):min(b, len(x))] = True
    quiet = np.zeros(len(x), bool)
    gap_n = int(0.8 * args.idle * fs)
    for r in results:                                   # the idle gap right before each packet
        a = int(r["span"][0]); quiet[max(0, a - gap_n):max(0, a - int(0.1 * args.idle * fs))] = True
    edge = int(0.3 * fs)                                # filter transients at the ends of the clip
    quiet[:edge] = False; quiet[-edge:] = False
    if busy.any() and quiet.sum() > 10:
        q = x[quiet]
        noise_var = (1.4826 * np.median(np.abs(q - np.median(q)))) ** 2   # robust (MAD) noise estimate
        snr_db = 10 * np.log10(x[busy].var() / noise_var)
    else:
        snr_db = float("nan")
    margin = float(np.mean([r["margin"] for r in results])) if results else float("nan")
    # modulation depth = peak-to-peak / max brightness inside each bit (independent of the exposure setting)
    w = max(2, int(args.tsym * fs))
    depths = [(sig[i:i + w].max() - sig[i:i + w].min()) / max(sig[i:i + w].max(), 1e-6)
              for i in range(0, len(sig) - w, w) if busy[i:i + w].all()]
    depth = float(np.median(depths)) if depths else float("nan")
    print(f"Modulation depth (p2p / max)         = {depth:.3f}  (ideal ≈ Δα)")
    print(f"\nSignal amplitude (std while sending) = {x[busy].std() if busy.any() else float('nan'):.3f} grey levels")
    print(f"SNR (sending vs idle gap)            = {snr_db:.1f} dB")
    print(f"Mean decision margin |d| at bit slots = {margin:.3f}  (1 = perfect, 0 = undecidable)")
    tot_bits = sum(r["bits"] for r in results)
    tot_err = sum(r["errors"] for r in results)
    row = None
    if tot_bits and words:
        ber = tot_err / tot_bits
        raw_rate = 1 / args.tsym
        data_rate = (tot_bits - tot_err) / (tot_bits * args.tsym)   # correct bits per second of data airtime
        print(f"\nBit error rate = 1 - {tot_bits - tot_err}/{tot_bits} = {ber:.4f}")
        print(f"Raw bit rate   = {raw_rate:.2f} bps   Data rate (correct bits/s) = {data_rate:.2f} bps")
        row = dict(video=os.path.basename(args.video), distance_cm=args.distance, delta_alpha=args.dalpha,
                   f0=args.f0, f1=args.f1, tsym=args.tsym, fps=round(fs, 2), packets=len(results),
                   bits=tot_bits, bit_errors=tot_err, ber=round(ber, 5), raw_bps=round(raw_rate, 3),
                   data_rate_bps=round(data_rate, 3), snr_db=round(snr_db, 2), margin=round(margin, 4),
                   amplitude=round(float(x[busy].std()), 4), mod_depth=round(depth, 4))
    elif words:
        print("\nNo packet found -> BER = 1 (nothing received), data rate = 0 bps")
        row = dict(video=os.path.basename(args.video), distance_cm=args.distance, delta_alpha=args.dalpha,
                   f0=args.f0, f1=args.f1, tsym=args.tsym, fps=round(fs, 2), packets=0, bits=0,
                   bit_errors=0, ber=1.0, raw_bps=round(1 / args.tsym, 3), data_rate_bps=0.0,
                   snr_db=float("nan"), margin=float("nan"), amplitude=float("nan"), mod_depth=float("nan"))

    if args.csv and row:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"Appended to {args.csv}")

    out_png = os.path.splitext(args.video)[0] + "_decode.png"
    plot(sig, fs, dbg, results, mask, out_png, args)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
