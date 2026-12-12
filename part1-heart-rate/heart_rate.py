"""
Assignment 4 - Part 1: Smartphone-based heart rate monitoring (PPG from camera video)

Usage:
    python heart_rate.py finger_video.mp4
    python heart_rate.py flash_on.mp4 no_flash.mp4 light_press.mp4 hard_press.mp4   # bonus comparison

Outputs (per video, saved next to this script):
    <name>_fft.png        FFT magnitude with the estimated heart rate (Hz) marked
    <name>_peaks.png      Filtered time-domain signal with detected heartbeats, title = HR in bpm
"""
import sys
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

HR_MIN_BPM, HR_MAX_BPM = 60, 100   # search band given in the assignment
HIGHPASS_HZ = 0.5                  # removes slow drift (breathing, finger movement, auto-exposure)
LOWPASS_HZ = 4.0                   # optional smoothing; 4 Hz = 240 bpm, well above any heart rate
TRIM_SECONDS = 5.0                 # drop the first 5 s: auto-exposure settling + finger still moving into place
PEAK_DISTANCE_FACTOR = 0.8         # MinPeakDistance = 0.8 x estimated beat period (allows HR variability)


def extract_signal(video_path):
    """Step 1: loop through frames, convert to grayscale, take the mean pixel value per frame."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open {video_path}")
    fs = cap.get(cv2.CAP_PROP_FPS) or 30.0
    values = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)   # equivalent of rgb2gray in MATLAB
        values.append(gray.mean())
    cap.release()
    return np.asarray(values, dtype=float), fs


def preprocess(raw, fs):
    """Step 2: trim, subtract DC, high-pass (and light low-pass) filter."""
    x = raw[int(TRIM_SECONDS * fs):]
    x = x - x.mean()                                        # remove DC
    b, a = butter(2, HIGHPASS_HZ / (fs / 2), btype="highpass")
    x = filtfilt(b, a, x)
    b, a = butter(2, LOWPASS_HZ / (fs / 2), btype="lowpass")
    x = filtfilt(b, a, x)
    # Blood absorbs light, so each heartbeat makes the frame DARKER.
    # Invert so that heartbeats appear as upward peaks.
    return -x


def estimate_hr_fft(x, fs):
    """Step 3: FFT, restrict to 60-100 bpm bins, pick the bin with maximum amplitude."""
    n = len(x)
    nfft = max(n, 8192)                                     # zero-pad for finer frequency resolution
    spectrum = np.abs(np.fft.rfft(x * np.hanning(n), nfft))
    freqs = np.fft.rfftfreq(nfft, d=1 / fs)
    band = (freqs >= HR_MIN_BPM / 60) & (freqs <= HR_MAX_BPM / 60)
    hr_hz = freqs[band][np.argmax(spectrum[band])]
    return freqs, spectrum, hr_hz


def detect_peaks(x, fs, hr_hz):
    """Step 4: peak finding with a minimum distance derived from the FFT heart-rate estimate.

    Beat period in samples = fs / hr_hz. e.g. at fs = 30 Hz and HR = 1.57 Hz (~94 bpm):
    30 / 1.57 ~= 19 samples between beats. We use 0.8 x that (~15 samples) so a slightly
    faster beat is not skipped.
    """
    period_samples = fs / hr_hz
    min_dist = max(1, int(PEAK_DISTANCE_FACTOR * period_samples))
    peaks, _ = find_peaks(x, distance=min_dist, prominence=0.1 * np.std(x))
    if len(peaks) > 2:
        intervals = np.diff(peaks)
        med = np.median(intervals)
        # drop intervals that come from a missed beat (~2x) or a motion spike (~0.5x)
        good = intervals[(intervals > 0.5 * med) & (intervals < 1.5 * med)]
        hr_bpm = 60 * fs / good.mean()                 # mean beat-to-beat interval
    else:
        hr_bpm = float("nan")
    return peaks, hr_bpm, period_samples, min_dist


def plot_fft(freqs, spectrum, hr_hz, title, out_path):
    m = (freqs >= 0.5) & (freqs <= 3.0)
    plt.figure(figsize=(8, 4))
    plt.plot(freqs[m], spectrum[m])
    plt.axvspan(HR_MIN_BPM / 60, HR_MAX_BPM / 60, color="orange", alpha=0.12, label="60-100 bpm band")
    peak_amp = spectrum[np.argmin(np.abs(freqs - hr_hz))]
    plt.plot(hr_hz, peak_amp, "ro")
    plt.annotate(f"HR = {hr_hz:.3f} Hz\n({hr_hz * 60:.1f} bpm)", (hr_hz, peak_amp),
                 textcoords="offset points", xytext=(12, -30))
    plt.ylim(top=peak_amp * 1.15)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")
    plt.title(f"FFT of filtered signal - {title}")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_peaks(x, fs, peaks, hr_bpm, title, out_path):
    t = np.arange(len(x)) / fs
    plt.figure(figsize=(10, 4))
    plt.plot(t, x, linewidth=1)
    plt.plot(t[peaks], x[peaks], "o", mfc="none", color="tab:red")
    plt.axhline(0, color="k", linewidth=0.5)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(f"HR: {hr_bpm:.0f} bpm  ({len(peaks)} beats detected) - {title}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def process(video_path, out_dir="."):
    name = os.path.splitext(os.path.basename(video_path))[0]
    raw, fs = extract_signal(video_path)
    x = preprocess(raw, fs)
    freqs, spectrum, hr_hz = estimate_hr_fft(x, fs)
    peaks, hr_bpm, period, min_dist = detect_peaks(x, fs, hr_hz)

    plot_fft(freqs, spectrum, hr_hz, name, os.path.join(out_dir, f"{name}_fft.png"))
    plot_peaks(x, fs, peaks, hr_bpm, name, os.path.join(out_dir, f"{name}_peaks.png"))

    print(f"[{name}] frames={len(raw)}, fs={fs:.2f} Hz, duration={len(raw) / fs:.1f} s")
    print(f"  FFT estimate : {hr_hz:.3f} Hz = {hr_hz * 60:.1f} bpm")
    print(f"  Beat period  : {period:.1f} samples -> MinPeakDistance = {min_dist} samples")
    print(f"  Peak-based HR: {hr_bpm:.1f} bpm ({len(peaks)} peaks)")
    print(f"  Signal std (pulse strength): {np.std(x):.3f}")
    return dict(name=name, raw=raw, x=x, fs=fs, hr_hz=hr_hz, hr_bpm=hr_bpm)


def compare(results, out_path="comparison.png"):
    """Bonus: stack the filtered signals of several recordings (flash vs no flash, light vs hard press)."""
    fig, axes = plt.subplots(len(results), 1, figsize=(10, 2.4 * len(results)), sharex=True)
    for ax, r in zip(np.atleast_1d(axes), results):
        t = np.arange(len(r["x"])) / r["fs"]
        ax.plot(t, r["x"], linewidth=1)
        ax.set_title(f"{r['name']}  |  HR {r['hr_bpm']:.0f} bpm  |  std {np.std(r['x']):.2f}  |  "
                     f"mean brightness {r['raw'].mean():.0f}", fontsize=9)
        ax.set_ylabel("Amp.")
    np.atleast_1d(axes)[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python heart_rate.py video1.mp4 [video2.mp4 ...]")
    results = [process(p) for p in sys.argv[1:]]
    if len(results) > 1:
        compare(results)
        print("Saved comparison.png")
