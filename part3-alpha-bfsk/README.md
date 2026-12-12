# Assignment 4 — Part 3: Screen-camera communication using the alpha channel

A HiLight-style link ([Li et al., MobiSys '15](https://www.cs.columbia.edu/~xia/publication/mobisys15-hilight/mobisys15-hilight.pdf)):
a static picture is shown on the screen, and a fully black **communication layer** sits on top of it.
Data is sent by changing that layer's translucency (alpha) over time with **BFSK**.
A phone records the screen, and the recording is decoded by FFT-style tone detection.

| File | What it does |
|---|---|
| `transmitter.html` | Transmitter. Open it in Chrome or Safari on a laptop, then go full screen. It shows the picture plus a black `<div>` whose CSS `opacity` (alpha) carries the bits, so the browser blends it on the GPU, as in the paper. |
| `decode.py` | Receiver. Decodes a phone video: finds the screen region, demodulates the bits, decodes the words, and computes BER and data rate. It can append a row to `results.csv`. |
| `plot_results.py` | Builds the report figures and a markdown table from `results.csv`. |
| `simulate.py` | Makes synthetic recordings to test the decoder without a phone. |

## Modulation and packet format

- **Bit 0:** alpha switches between 0 and Δα as a square wave at **f0**.
- **Bit 1:** the same square wave at **f1**.
- Each bit lasts `Tsym` seconds.
- Packet layout: `[gap: α = 0 for 1 s] [preamble 1110010 (Barker-7)] [length byte] [payload bytes, UTF-8, MSB first]`.
- The transmitter loops through the words (`HELLO|CMU|...`), one word per packet.

The receiver works in these steps:

1. Locate the screen as the pixels whose brightness flickers in the f0–f1 band, and average them in each frame. A manual `--roi x,y,w,h` overrides this.
2. High-pass filter the signal. This removes DC, ambient light and auto-exposure drift, much like the paper ignoring frequencies below 15 Hz.
3. Compute sliding single-bin DFTs one bit long to get the tone energies E0(t) and E1(t), then d(t) = (E1 − E0)/(E1 + E0).
4. Find packet starts by correlating d(t) with the preamble, and confirm each one by checking that the gap just before it has no tone.
5. Decide each bit from the sign of d at its slot, then rebuild the length byte, the payload and the text.

**Metrics** (as defined in the assignment):

- `BER = 1 − correct bits / transmitted bits`, counted over the length byte and payload bits.
- `Data rate = correct bits per second of data airtime = (1 − BER) / Tsym`.

## Limits set by the hardware

- The 60 Hz screen can only show alpha changes up to **30 Hz**.
- The camera must sample faster than 2 × f1 (Nyquist).
  - A normal 30 fps video therefore only allows f1 < 15 Hz.
  - That is why the paper's 20/30 Hz scheme needs **slo-mo (240 fps)**. The paper used a 120 fps iPhone 5s.

| Preset | f0 / f1 | Bit time | Raw rate | Camera |
|---|---|---|---|---|
| A | 5 / 10 Hz | 0.4 s | 2.5 bps | 30 fps video |
| B | 10 / 15 Hz | 0.2 s | 5 bps | 60 fps video |
| C (paper) | 20 / 30 Hz | 0.1 s | 10 bps | 240 fps slo-mo |
| D | 15 / 30 Hz | 1/15 s | 15 bps | 240 fps slo-mo (fastest orthogonal pair on a 60 Hz screen) |

## How to run the experiments

1. **Set up.** Open `transmitter.html` on the laptop, set the screen to full brightness and turn off night shift and true tone. Pick a preset, set Δα, then click *Start*.
2. **Record.** On the iPhone, choose **Slo-Mo (240 fps)** and frame the laptop screen.
   - Long-press to lock AE/AF, then drag the exposure down a little so the screen is not clipped to white.
   - Keep the phone on a stand or a stack of books. Record about 25 s, which is at least 3 packets.
3. **Transfer.** AirDrop the videos to the Mac.
4. **Decode:**
   ```bash
   pip install opencv-python numpy scipy matplotlib pandas tabulate
   python decode.py d40_a01.MOV --f0 20 --f1 30 --tsym 0.1 --expect "HELLO|CMU|HEINZ|VITAL" \
          --dalpha 0.1 --distance 40 --csv results.csv
   ```
   - If the reported fps is not 240 (some exports re-time slo-mo to 30 fps), add `--fps 240`.
   - Every run also saves `*_decode.png`, which shows the signal, d(t), the detected packets and the ROI.
5. **Run the grid:** 2 Δα values (0.1 and 0.5) × 4 distances (20, 40, 80, 120 cm) = 8 videos.
6. **Rate sweep.** At 40 cm, record presets A → B → C → D with Δα = 0.1 and note when the flicker becomes visible to your eyes.
7. **Plot:**
   ```bash
   python plot_results.py results.csv
   ```
   This produces `ber_vs_dalpha.png`, `datarate_vs_dalpha.png`, `rate_sweep.png` and `results_table.md`.

## Points for the explanation section

- **Larger Δα gives a lower BER.** The received tone amplitude is roughly Δα × screen brightness. With Δα = 0.5 the swing is 5 times larger, so SNR is much higher. The trade-off is that the flicker becomes obvious to the eye, which is why HiLight uses 1–8 %.
- **Greater distance gives a higher BER.** The screen covers fewer pixels, so less averaging is possible and per-frame noise rises. Light also falls off with distance, and more ambient light from the surroundings mixes in. Small Δα fails first (paper: stable within 1 m, then dropping).
- **A higher bit rate gives a higher BER.** A shorter bit holds fewer tone cycles, so the f0 and f1 bins overlap more. The ceiling is set by the 60 Hz display (30 Hz maximum tone) and by the camera frame rate (Nyquist). Low-frequency flicker below about 50 Hz is visible, so the faster you push this link, the closer you get to the frequencies the eye cannot see, but a 60 Hz screen cannot get there.
- **Other effects:** rolling shutter, auto-exposure changes, hand shake, and screen pixels saturating on the camera sensor.

## Recorded results

Recorded on an iPhone at 120 fps slo-mo, so every decode used `--fps 120`. Results are in `results/`:

- `results.csv` and `results_table.md`: one row per clip.
- Figures: BER and data rate vs Δα, link quality vs distance, and the bit-rate sweep.

Summary:

- At 10 bit/s, the BER was 0 at 20, 40, 80 and 120 cm for both Δα = 0.1 and 0.5.
- In the 40 cm sweep at Δα = 0.1, the BER was 0 at 2.5, 5 and 10 bit/s and 5.5% at 15 bit/s.
