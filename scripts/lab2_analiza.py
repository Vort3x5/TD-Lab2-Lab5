#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Sprawozdanie_Lab2"
FIG = OUT / "figury"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 10})

FREQS = np.array([125, 250, 500, 1000, 2000, 4000, 6000, 8000])
HL_R = np.array([20, 20, 20, 10, 5, 10, 10, 5], dtype=float)
HL_L = np.array([20, 20, 20, 10, 10, 10, 10, 10], dtype=float)

COLUMNS = ["REFERENCE (ambix)", "KOTWICA (mono, low - pass filtered)", "hodirac", "IEM", "cropac", "sparta"]
NAMES = ["AMBIX (ref.)", "Kotwica", "Ho-DirAC", "IEM", "CroPaC", "SPARTA"]

ASPECTS = {
    "mushra": ("mushra.csv", "Ocena ogólna MUSHRA", "ocena [0–100]"),
    "tc": ("tc.csv", "Tone color (ciemniej – jaśniej)", "ocena [0–100], 50 = jak referencja"),
    "ext": ("ext.csv", "Externalization (wewnątrz – na zewnątrz głowy)", "ocena [0–100], 50 = jak referencja"),
}


def load(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return [(r["TRIAL"], np.array([float(r[c]) for c in COLUMNS])) for r in csv.DictReader(f, delimiter=";")]


def reliable(key, scores):
    ref, anchor = scores[0], scores[1]
    if key == "mushra":
        return anchor <= 10 and ref >= 90
    return 40 <= ref <= 60


def audiogram():
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(FREQS, HL_R, "x-", color="#c1121f", ms=10, mew=2, label="ucho prawe (X)", zorder=3)
    ax.plot(FREQS, HL_L, "o--", color="#1d3557", ms=9, mfc="none", mew=1.6, label="ucho lewe (O)", zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(FREQS)
    ax.set_xticklabels([str(f) for f in FREQS])
    ax.minorticks_off()
    ax.set_xlim(100, 10000)
    ax.set_ylim(60, -10)
    ax.axhspan(-10, 20, color="#d8f3dc", alpha=0.6, zorder=0)
    ax.text(110, 18, "zakres normy (≤ 20 dB HL)", fontsize=8, color="#2d6a4f")
    ax.set_xlabel("Częstotliwość [Hz]")
    ax.set_ylabel("Próg słyszenia [dB HL]")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "audiogram.png", dpi=150)
    plt.close(fig)


def bars(key, title, ylabel, mean, std, n):
    colors = ["#2a6f97", "#9d0208", "#6a994e", "#bc6c25", "#6d597a", "#457b9d"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(NAMES))
    ax.bar(x, mean, yerr=std, capsize=4, color=colors, edgecolor="k", lw=0.5)
    for xi, m in zip(x, mean):
        ax.text(xi, 2, f"{m:.0f}", ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(NAMES)
    ax.set_ylim(0, 105)
    if key != "mushra":
        ax.axhline(50, color="gray", ls="--", lw=0.8)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} (n = {n})", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"{key}_bars.png", dpi=150)
    plt.close(fig)


def main():
    # Nie kasuj audiogram_oryginal.jpg ani innych niegenerowanych plików.
    for name in ("audiogram.png", "mushra_bars.png", "tc_bars.png", "ext_bars.png"):
        p = FIG / name
        if p.exists():
            p.unlink()
    audiogram()
    summary = {}
    for key, (fname, title, ylabel) in ASPECTS.items():
        rows = load(ROOT / fname)
        kept = [(t, s) for t, s in rows if reliable(key, s)]
        arr = np.array([s for _, s in kept])
        mean, std = arr.mean(axis=0), arr.std(axis=0, ddof=1)
        bars(key, title, ylabel, mean, std, len(kept))
        summary[key] = dict(
            kept=[t for t, _ in kept],
            rejected=[t for t, s in rows if not reliable(key, s)],
            mean=dict(zip(NAMES, np.round(mean, 1).tolist())),
            std=dict(zip(NAMES, np.round(std, 1).tolist())),
        )
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
