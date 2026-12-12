"""
Make the report figures and table from results.csv (rows appended by decode.py --csv).

    python plot_results.py results.csv

Outputs: ber_vs_dalpha.png, datarate_vs_dalpha.png, rate_sweep.png (if several bit rates were tested),
and results_table.md (paste into the report).
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "results.csv")
df = df.dropna(subset=["distance_cm", "delta_alpha"])

# ---- main experiment: the most common bit rate, BER / data rate vs delta alpha for each distance
main_rate = df["raw_bps"].mode()[0]
m = df[df["raw_bps"] == main_rate].groupby(["distance_cm", "delta_alpha"], as_index=False).agg(
    bits=("bits", "sum"), bit_errors=("bit_errors", "sum"), data_rate_bps=("data_rate_bps", "mean"),
    packets=("packets", "sum"))
m["ber"] = (m["bit_errors"] / m["bits"]).where(m["bits"] > 0, 1.0)

for col, ylabel, fname in [("ber", "Bit error rate", "ber_vs_dalpha.png"),
                           ("data_rate_bps", "Data rate (correct bits/s)", "datarate_vs_dalpha.png")]:
    plt.figure(figsize=(6, 4.2))
    markers = ["o", "s", "^", "D", "v", "P"]
    for j, (dist, g) in enumerate(m.groupby("distance_cm")):
        g = g.sort_values("delta_alpha")
        plt.plot(g["delta_alpha"], g[col], marker=markers[j % 6], ms=11 - 2 * j, lw=2.5 - 0.4 * j,
                 label=f"{dist:g} cm")
    if m[col].nunique() == 1:
        plt.text(0.5, 0.55, f"all {len(m)} conditions: {col.replace('_bps', '')} = {m[col].iloc[0]:g}"
                 + (" (no bit errors)" if col == "ber" else " bps"),
                 transform=plt.gca().transAxes, ha="center", fontsize=10, color="dimgray")
    plt.xlabel("Δα (alpha difference)")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} vs Δα  (raw bit rate {main_rate:g} bps)")
    if col == "ber":
        plt.ylim(-0.02, max(0.55, m[col].max() + 0.05))
    else:
        plt.ylim(0, main_rate * 1.1)
    plt.xticks(sorted(m["delta_alpha"].unique()))
    plt.legend(title="distance")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print("saved", fname)

# ---- link quality: SNR and decision margin vs distance (shows trends even when BER is 0)
if {"snr_db", "margin"} <= set(df.columns):
    q = df[df["raw_bps"] == main_rate].groupby(["delta_alpha", "distance_cm"], as_index=False)[
        ["snr_db", "margin", "mod_depth"]].mean()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for da, g in q.groupby("delta_alpha"):
        g = g.sort_values("distance_cm")
        ax[0].plot(g["distance_cm"], g["mod_depth"], "o-", label=f"Δα={da:g}")
        ax[1].plot(g["distance_cm"], g["snr_db"], "o-", label=f"Δα={da:g}")
        ax[2].plot(g["distance_cm"], g["margin"], "o-", label=f"Δα={da:g}")
    ax[0].set(xlabel="distance (cm)", ylabel="peak-to-peak / max brightness", title="Received modulation depth")
    ax[1].set(xlabel="distance (cm)", ylabel="dB", title="SNR (sending vs idle gap)")
    ax[2].set(xlabel="distance (cm)", ylabel="mean |d| at bit slots", title="Decision margin (1 = perfect)")
    ax[2].set_ylim(0, 1)
    for a in ax:
        a.set_xticks(sorted(q["distance_cm"].unique())); a.legend(); a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("link_quality_vs_distance.png", dpi=150)
    plt.close()
    print("saved link_quality_vs_distance.png")

# ---- data-rate sweep (only if more than one raw bit rate was tested)
if df["raw_bps"].nunique() > 1:
    # use the distance at which several bit rates were tested (e.g. 40 cm)
    sweep_dist = df.groupby("distance_cm")["raw_bps"].nunique().idxmax()
    sw = df[df["distance_cm"] == sweep_dist]
    s = sw.groupby(["delta_alpha", "raw_bps"], as_index=False).agg(
        bits=("bits", "sum"), bit_errors=("bit_errors", "sum"), data_rate_bps=("data_rate_bps", "mean"))
    s["ber"] = (s["bit_errors"] / s["bits"]).where(s["bits"] > 0, 1.0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for da, g in s.groupby("delta_alpha"):
        g = g.sort_values("raw_bps")
        ax[0].plot(g["raw_bps"], g["ber"], "o-", label=f"Δα={da:g}")
        ax[1].plot(g["raw_bps"], g["data_rate_bps"], "o-", label=f"Δα={da:g}")
    ax[1].plot(s["raw_bps"].sort_values(), s["raw_bps"].sort_values(), "k--", lw=0.8, label="ideal")
    ax[0].set(xlabel="raw bit rate (bits/s)", ylabel="Bit error rate", title=f"BER vs bit rate ({sweep_dist:g} cm)")
    ax[0].set_ylim(-0.005, max(0.1, s["ber"].max() * 1.3))
    ax[1].set(xlabel="raw bit rate (bits/s)", ylabel="Data rate (correct bits/s)", title=f"Data rate vs bit rate ({sweep_dist:g} cm)")
    for _, r in s.iterrows():
        ax[0].annotate(f"{r['ber']:.3f}", (r["raw_bps"], r["ber"]), textcoords="offset points", xytext=(4, 6), fontsize=8)
        ax[1].annotate(f"{r['data_rate_bps']:.2f}", (r["raw_bps"], r["data_rate_bps"]), textcoords="offset points", xytext=(4, -12), fontsize=8)
    for a in ax:
        a.legend(); a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("rate_sweep.png", dpi=150)
    plt.close()
    print("saved rate_sweep.png")

# ---- table for the report
cols = ["video", "distance_cm", "delta_alpha", "f0", "f1", "tsym", "raw_bps", "packets", "bits",
        "bit_errors", "ber", "data_rate_bps"] + [c for c in ("mod_depth", "snr_db", "margin") if c in df.columns]
with open("results_table.md", "w") as f:
    f.write(df[cols].sort_values(["raw_bps", "distance_cm", "delta_alpha"]).to_markdown(index=False))
print("saved results_table.md")
