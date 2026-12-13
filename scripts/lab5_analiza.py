#!/usr/bin/env python3
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/lab5wyniki/TD Lab 5 zdalne")
OUT = ROOT / "Sprawozdanie_Lab5"
FIG = OUT / "figury"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

SPEAKER_FILES = {
    100: (50, 80, "MLS"),
    200: (50, 80, "LogChirp"),
    300: (50, 70, "MLS"),
    400: (50, 70, "LogChirp"),
    500: (100, 80, "MLS"),
    600: (100, 80, "LogChirp"),
    700: (100, 70, "MLS"),
    800: (100, 70, "LogChirp"),
    900: (150, 80, "MLS"),
    1000: (150, 80, "LogChirp"),
    1100: (150, 70, "MLS"),
    1200: (150, 70, "LogChirp"),
}
RT_FILES = {1300: 60, 1400: 70, 1500: 80, 1600: 90}
BANDS = np.array([125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)

CAT = {
    "GDS": dict(Fs=87.85, Re=3.0, Qms=3.97, Qes=0.894, Qts=0.730, Mms=8.78, Cms=0.374, BL=4.03, Vas=8.65, Sd=0.0129),
    "GDN": dict(Fs=25.39, Re=6.6, Qms=1.36, Qes=0.545, Qts=0.389, Mms=52.85, Cms=0.744, BL=10.11, Vas=92.6, Sd=0.0299),
}


def read_mls(path: Path):
    data = path.read_bytes()
    n, fs = struct.unpack_from("<I", data, 808)[0], struct.unpack_from("<I", data, 816)[0]
    off = 956
    pre = np.frombuffer(data, dtype="<f4", count=n, offset=off)
    return fs, pre.astype(np.float64)


def read_sini(path: Path):
    data = path.read_bytes()
    num = struct.unpack_from("<I", data, 956)[0]
    rec = np.frombuffer(data, dtype="<f4", count=5 * num, offset=960).reshape(num, 5).astype(np.float64)
    return rec[:, 0], rec[:, 1] + 1j * rec[:, 2]


def spl(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12) / 20e-6)


def smooth_oct(f, db, frac=6):
    lf = np.log2(np.maximum(f, 1e-9))
    half = 0.5 / frac
    p = 10 ** (db / 10)
    out = np.empty_like(db)
    for i, v in enumerate(lf):
        m = np.abs(lf - v) <= half
        out[i] = 10 * np.log10(p[m].mean())
    return out


def gated_fr(ir, fs, t_start, t_end, nfft=65536):
    a, b = int(round(t_start * fs)), int(round(t_end * fs))
    w = np.zeros_like(ir)
    w[a:b] = 1.0
    taper = max(4, int(0.0003 * fs))
    w[b - taper : b] *= np.hanning(2 * taper)[taper:]
    w[a : a + taper // 2] *= np.hanning(taper)[: taper // 2]
    fr = np.fft.rfft(ir * w, nfft)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    return f, spl(fr)


def floor_reflection_delay(dist_m, height_m=1.0, c=343.0):
    return (np.hypot(dist_m, 2 * height_m) - dist_m) / c


def octave_sos(fc, fs):
    return butter(3, [fc / np.sqrt(2), fc * np.sqrt(2)], btype="band", fs=fs, output="sos")


def onset_index(x):
    e = x**2
    return int(np.argmax(e >= e.max() * 10 ** (-20 / 10)))


def lundeby(e, fs):
    blk = max(1, int(0.01 * fs))
    nb = len(e) // blk
    eb = e[: nb * blk].reshape(nb, blk).mean(axis=1)
    tb = (np.arange(nb) + 0.5) * blk / fs
    ref = eb.max()
    ldb = 10 * np.log10(np.maximum(eb, 1e-30) / ref)
    noise = 10 * np.log10(e[int(0.9 * len(e)) :].mean() / ref)
    cross = tb[-1]
    i0 = int(np.argmax(ldb))
    for _ in range(5):
        m = np.arange(nb)
        sel = (m > i0) & (ldb <= -5) & (ldb >= noise + 10) & (tb < cross)
        if sel.sum() < 3:
            break
        k, c = np.polyfit(tb[sel], ldb[sel], 1)
        if k >= 0:
            break
        new = (noise - c) / k
        tail = e[int(min(new * 1.2, len(e) / fs * 0.95) * fs) :]
        if len(tail) > blk:
            noise = 10 * np.log10(tail.mean() / ref)
        if abs(new - cross) < 0.005:
            cross = new
            break
        cross = new
    return min(cross, len(e) / fs), noise


def schroeder(e, n_end):
    x = e[:n_end]
    edc = np.cumsum(x[::-1])[::-1]
    return 10 * np.log10(np.maximum(edc, 1e-30) / edc[0])


def decay_time(t, edc, lo, hi):
    m = (edc <= lo) & (edc >= hi)
    if m.sum() < 10:
        return np.nan
    k, _ = np.polyfit(t[m], edc[m], 1)
    return -60.0 / k if k < 0 else np.nan


STI_ALPHA = np.array([0.085, 0.127, 0.230, 0.233, 0.309, 0.224, 0.173])
STI_BETA = np.array([0.085, 0.078, 0.065, 0.011, 0.047, 0.095])
STI_FM = np.array([0.63, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.15, 4.0, 5.0, 6.3, 8.0, 10.0, 12.5])


def mti_band(e, fs):
    t = np.arange(len(e)) / fs
    m = np.abs(np.exp(-2j * np.pi * np.outer(STI_FM, t)) @ e) / e.sum()
    m = np.clip(m, 1e-6, 1 - 1e-6)
    snr = np.clip(10 * np.log10(m / (1 - m)), -15, 15)
    return float(((snr + 15) / 30).mean())


def room_analysis(ir, fs):
    res = []
    for fc in BANDS:
        x = sosfilt(octave_sos(fc, fs), ir)
        on = onset_index(x)
        e = x[on:] ** 2
        cross, noise = lundeby(e, fs)
        n_end = int(cross * fs)
        edc = schroeder(e, n_end)
        t = np.arange(n_end) / fs
        t20 = decay_time(t, edc, -5, -25) if noise <= -35 else np.nan
        t30 = decay_time(t, edc, -5, -35) if noise <= -45 else np.nan
        e_use = e[:n_end]
        n50, n80 = int(0.05 * fs), int(0.08 * fs)
        c50 = 10 * np.log10(e_use[:n50].sum() / e_use[n50:].sum())
        c80 = 10 * np.log10(e_use[:n80].sum() / e_use[n80:].sum())
        res.append(dict(fc=fc, noise=noise, t20=t20, t30=t30, c50=c50, c80=c80, mti=mti_band(e_use, fs), t=t, edc=edc))
    mti = np.array([r["mti"] for r in res])
    sti = float(np.sum(STI_ALPHA * mti) - np.sum(STI_BETA * np.sqrt(mti[:-1] * mti[1:])))
    return res, sti


def z_model(p, f):
    re, le, res, fs0, qms = p
    w = 2 * np.pi * f
    return re + 1j * w * le * 1e-3 + res / (1 + 1j * qms * (f / fs0 - fs0 / f))


def fit_ts(f, z):
    mag = np.abs(z)
    band = (f > 10) & (f < 400)
    i = np.where(band)[0][np.argmax(mag[band])]
    fs0, zmax = f[i], mag[i]
    re0 = mag[f < 1000].min() * 0.95
    p0 = [re0, 0.3, zmax - re0, fs0, 3.0]
    sel = (f >= fs0 / 4) & (f <= fs0 * 5)
    r = least_squares(
        lambda p: np.concatenate([(z_model(p, f[sel]) - z[sel]).real, (z_model(p, f[sel]) - z[sel]).imag]),
        p0,
        bounds=([0.5, 0, 0.1, 5, 0.2], [20, 10, 100, 500, 30]),
    )
    re, le, res, fs_fit, qms = r.x
    qes = qms * re / res
    qts = qms * qes / (qms + qes)
    rms = float(np.sqrt(np.mean(np.abs(z_model(r.x, f[sel]) - z[sel]) ** 2)))
    return dict(Re=re, Le=le, Res=res, Fs=fs_fit, Zmax=re + res, Qms=qms, Qes=qes, Qts=qts, fit_rms=rms, f_peak=fs0, z_peak=zmax)


def delta_mass(fs_free, fs_mass, dm_g, re, qes, sd):
    mms = dm_g / ((fs_free / fs_mass) ** 2 - 1)
    cms = 1 / ((2 * np.pi * fs_free) ** 2 * mms * 1e-3)
    bl = np.sqrt(2 * np.pi * fs_free * mms * 1e-3 * re / qes)
    vas = 1.18 * 343.0**2 * sd**2 * cms * 1e3
    return dict(Mms=mms, Cms=cms * 1e3, BL=bl, Vas=vas)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def main():
    for old in FIG.glob("*.png"):
        old.unlink()
    summary = {}

    def direct_peak(ir, fs, tmax=0.02):
        """Szczyt fali bezpośredniej: tylko w pierwszych tmax sekund."""
        n = min(len(ir), int(tmax * fs))
        return int(np.argmax(np.abs(ir[:n])))

    def local_peaks_after(ir, fs, pk, t_end, min_gap_ms=0.4, n_peaks=3):
        """Lokalne maksima |h| po fali bezpośredniej, do t_end (np. chwilę po Δt podłogi)."""
        gap = max(1, int(min_gap_ms * 1e-3 * fs))
        a = pk + gap
        b = min(len(ir), int(t_end * fs))
        if b <= a + 2:
            return []
        env = np.abs(ir[a:b])
        # proste maksima lokalne
        idx = []
        for i in range(1, len(env) - 1):
            if env[i] >= env[i - 1] and env[i] > env[i + 1] and env[i] > 0.08 * env.max():
                if not idx or i - idx[-1] >= gap:
                    idx.append(i)
                elif env[i] > env[idx[-1]]:
                    idx[-1] = i
        idx = sorted(idx, key=lambda i: -env[i])[:n_peaks]
        return [a + i for i in sorted(idx)]

    meas = {}
    for num, (dist, lvl, meth) in SPEAKER_FILES.items():
        fs, ir = read_mls(DATA / f"TDLab5 {num}.mls")
        pk = direct_peak(ir, fs)
        t_ref = pk / fs + floor_reflection_delay(dist / 100)
        peaks = local_peaks_after(ir, fs, pk, t_ref + 0.004)
        meas[num] = dict(
            dist=dist, lvl=lvl, meth=meth, fs=fs, ir=ir, pk=pk,
            t_pk=pk / fs, t_ref=t_ref,
            peaks_ms=[p / fs * 1e3 for p in peaks],
        )
    summary["jbl_times"] = {
        n: dict(
            t_pk=round(m["t_pk"] * 1e3, 2),
            t_ref=round(m["t_ref"] * 1e3, 2),
            peaks_ms=[round(x, 2) for x in m["peaks_ms"]],
        )
        for n, m in meas.items()
    }

    def gate_for(m):
        return m["t_pk"] - 0.001, m["t_ref"]

    fig, axs = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True)
    for ax, num in zip(axs, (100, 500, 900)):
        m = meas[num]
        t = np.arange(len(m["ir"])) / m["fs"] * 1e3
        sel = t < 15
        ax.plot(t[sel], m["ir"][sel], lw=0.8, color="#1d3557")
        a, b = gate_for(m)
        ax.axvspan(a * 1e3, b * 1e3, color="#90be6d", alpha=0.3, label=f"okno {1e3 * (b - a):.1f} ms".replace(".", ","))
        ax.axvline(m["t_ref"] * 1e3, color="#e63946", ls="--", lw=1, label=f"Δt podłogi ({m['t_ref'] * 1e3:.1f} ms)")
        for j, tpk in enumerate(m["peaks_ms"]):
            ax.axvline(tpk, color="#457b9d", ls=":", lw=0.9, alpha=0.9, label="lokalne |h| max" if j == 0 else None)
        ax.set_ylabel("h(t) [Pa]")
        ax.set_title(f"{m['dist']} cm (plik {num})", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
    axs[-1].set_xlabel("Czas [ms]")
    save(fig, "jbl_ir.png")

    gated = {}
    for num, m in meas.items():
        a, b = gate_for(m)
        f, db = gated_fr(m["ir"], m["fs"], a, b)
        gated[num] = (f, db, 1 / (b - a))
    fband = lambda f: (f >= 100) & (f <= 20000)

    f, db, flo = gated[500]
    sm = smooth_oct(f, db, 6)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    sel = fband(f)
    ax.semilogx(f[sel], sm[sel], color="#1d3557", lw=1.5, label="pomiar MLS, 100 cm, 80 dB SPL (okno na falę bezpośrednią)")
    ref_sel = (f >= 1000) & (f <= 2000)
    ref = sm[ref_sel].mean()
    ax.fill_between(
        [60, 20000], ref - 2, ref + 2, color="#a8dadc", alpha=0.35,
        label="pasmo ±2 dB wokół śr. 1–2 kHz (orientacyjnie, nie test katalogu)",
    )
    ax.axvspan(100, flo, color="0.85", alpha=0.6, label=f"poniżej ~{flo:.0f} Hz okno za krótkie")
    ax.axvline(2600, color="#e63946", ls=":", lw=1, label="podział 2,6 kHz (katalog)")
    ax.set_xlim(100, 20000)
    ax.set_ylim(ref - 20, ref + 12)
    ax.set_xlabel("Częstotliwość [Hz]")
    ax.set_ylabel("Poziom [dB SPL]")
    ax.legend(fontsize=8, loc="lower left")
    save(fig, "jbl_charakterystyka.png")
    valid = (f >= max(flo, 300)) & (f <= 16000)
    summary["jbl_flat"] = dict(f_low=round(flo), ref=round(ref, 1), min=round(sm[valid].min() - ref, 1), max=round(sm[valid].max() - ref, 1),
                               f_min=round(float(f[valid][np.argmin(sm[valid])])), f_max=round(float(f[valid][np.argmax(sm[valid])])))

    fig, axs = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    colors = {50: "#1d3557", 100: "#e76f51", 150: "#2a9d8f"}
    for num in (100, 500, 900):
        m = meas[num]
        full = np.fft.rfft(m["ir"], 65536)
        ff = np.fft.rfftfreq(65536, 1 / m["fs"])
        s = fband(ff)
        axs[0].semilogx(ff[s], smooth_oct(ff, spl(full), 6)[s], color=colors[m["dist"]], lw=1.2, label=f"{m['dist']} cm")
        f, db, flo = gated[num]
        s = (f >= flo) & (f <= 20000)
        axs[1].semilogx(f[s], smooth_oct(f, db, 6)[s], color=colors[m["dist"]], lw=1.2, label=f"{m['dist']} cm (okno {1e3 / flo:.1f} ms)".replace(".", ","))
    axs[0].set_title("Bez okna (cała odpowiedź impulsowa)", fontsize=9)
    axs[1].set_title("Z oknem obejmującym tylko falę bezpośrednią", fontsize=9)
    for ax in axs:
        ax.set_ylabel("Poziom [dB SPL]")
        ax.legend(fontsize=8)
        ax.set_xlim(100, 20000)
        ax.set_ylim(60, 95)
    axs[1].set_xlabel("Częstotliwość [Hz]")
    save(fig, "jbl_odleglosc.png")

    hf = {}
    for num in (100, 500, 900):
        f, db, _ = gated[num]
        sm = smooth_oct(f, db, 3)
        mid = sm[(f >= 1000) & (f <= 2000)].mean()
        hf[meas[num]["dist"]] = round(float(sm[(f >= 8000) & (f <= 16000)].mean() - mid), 1)
    summary["jbl_hf_tilt"] = hf

    fig, axs = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    diffs = {}
    for ax, (a, b, lvl) in zip(axs, ((500, 600, 80), (700, 800, 70))):
        fa, da, flo = gated[a]
        fb, dbb, _ = gated[b]
        s = (fa >= flo) & (fa <= 20000)
        sa, sb = smooth_oct(fa, da, 6), smooth_oct(fb, dbb, 6)
        ax.semilogx(fa[s], sa[s], color="#1d3557", lw=1.2, label="MLS")
        ax.semilogx(fb[s], sb[s], color="#e76f51", lw=1.2, label="LogChirp")
        ax.semilogx(fb[s], sb[s] - 3, color="#e76f51", lw=0.8, ls="--", label="LogChirp − 3 dB")
        ax.set_title(f"100 cm, {lvl} dB SPL", fontsize=9)
        ax.set_ylabel("Poziom [dB SPL]")
        ax.legend(fontsize=8)
        ax.set_xlim(200, 20000)
        band = (fa >= 500) & (fa <= 10000)
        d = sb[band] - sa[band]
        diffs[lvl] = dict(mean=round(float(d.mean()), 2), spread=round(float(np.std(d - d.mean())), 2))
    axs[1].set_xlabel("Częstotliwość [Hz]")
    save(fig, "jbl_mls_vs_chirp.png")
    summary["mls_vs_chirp"] = diffs

    lvl_diff = {}
    for a, b in ((100, 300), (500, 700), (900, 1100), (200, 400), (600, 800), (1000, 1200)):
        fa, da, flo = gated[a]
        fb, dbb, _ = gated[b]
        band = (fa >= 500) & (fa <= 10000)
        lvl_diff[f"{a}-{b}"] = round(float((smooth_oct(fa, da, 6) - smooth_oct(fb, dbb, 6))[band].mean()), 2)
    summary["level_diff_80_70"] = lvl_diff

    m = meas[500]
    a, b = gate_for(m)
    variants = [
        (f"okno {1e3 * (b - a):.1f} ms (do odbicia od podłogi)".replace(".", ","), a, b, "#1d3557", 1.6),
        ("okno 11 ms (z odbiciem od podłogi)", a, m["t_pk"] + 0.010, "#e76f51", 1.1),
        ("okno 1,5 ms (za krótkie)", a, m["t_pk"] + 0.0005, "#2a9d8f", 1.1),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for lab, t0, t1, c, lw in variants:
        f, db = gated_fr(m["ir"], m["fs"], t0, t1)
        s = fband(f)
        ax.semilogx(f[s], smooth_oct(f, db, 12)[s], color=c, lw=lw, label=lab)
    ax.set_xlim(100, 20000)
    ax.set_ylim(55, 92)
    ax.set_xlabel("Częstotliwość [Hz]")
    ax.set_ylabel("Poziom [dB SPL]")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "jbl_okno.png")

    rt = {}
    for num, lvl in RT_FILES.items():
        fs, ir = read_mls(DATA / f"TDLab5 {num}.mls")
        bands, sti = room_analysis(ir, fs)
        rt[num] = dict(level=lvl, bands=bands, sti=sti)
    summary["rt"] = {
        n: dict(
            level=v["level"],
            sti=round(v["sti"], 3),
            bands=[dict(fc=int(b["fc"]), noise=round(b["noise"], 1), t20=None if np.isnan(b["t20"]) else round(b["t20"], 3),
                        t30=None if np.isnan(b["t30"]) else round(b["t30"], 3), c50=round(b["c50"], 2), c80=round(b["c80"], 2)) for b in v["bands"]],
        )
        for n, v in rt.items()
    }

    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(BANDS))
    wd = 0.2
    for k, (num, c) in enumerate(zip(RT_FILES, ("#adb5bd", "#8ecae6", "#219ebc", "#023047"))):
        vals = [b["t20"] for b in rt[num]["bands"]]
        ax.bar(x + (k - 1.5) * wd, vals, wd, color=c, edgecolor="k", lw=0.4, label=f"{RT_FILES[num]} dB (plik {num})")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(b)) for b in BANDS])
    ax.set_xlabel("Pasmo oktawowe [Hz]")
    ax.set_ylabel("T20 [s]")
    ax.legend(fontsize=8)
    save(fig, "rt_t20_pasma.png")

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, num in zip(axs, (1300, 1600)):
        for b, c in zip(rt[num]["bands"], plt.cm.viridis(np.linspace(0, 0.9, len(BANDS)))):
            if b["fc"] in (250, 1000, 4000):
                ax.plot(b["t"], b["edc"], color=c, lw=1.2, label=f"{int(b['fc'])} Hz")
        ax.set_xlim(0, 1.2)
        ax.set_ylim(-60, 2)
        ax.axhspan(-25, -5, color="#ffd166", alpha=0.25)
        ax.set_title(f"{rt[num]['level']} dB SPL (plik {num})", fontsize=9)
        ax.set_xlabel("Czas [s]")
        ax.legend(fontsize=8)
    axs[0].set_ylabel("Krzywa zaniku Schroedera [dB]")
    save(fig, "rt_edc.png")

    sini = {n: read_sini(DATA / f"TDLab5 {n}.Sini") for n in (100, 200, 300, 400)}
    fits = {n: fit_ts(*sini[n]) for n in sini}
    summary["ts_fits"] = {n: {k: round(float(v), 4) for k, v in d.items()} for n, d in fits.items()}
    ts = {}
    for key, free, mass, dm in (("GDS", 100, 200, 12.5), ("GDN", 300, 400, 25.0)):
        p = fits[free]
        dmr = delta_mass(p["Fs"], fits[mass]["Fs"], dm, p["Re"], p["Qes"], CAT[key]["Sd"])
        ts[key] = dict(Fs=p["Fs"], Fs_mass=fits[mass]["Fs"], shift=1 - fits[mass]["Fs"] / p["Fs"], Re=p["Re"], Le=p["Le"], Zmax=p["Zmax"],
                       Qms=p["Qms"], Qes=p["Qes"], Qts=p["Qts"], **dmr)
    summary["ts"] = {k: {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in ts.items()}

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, (key, free, mass, name) in zip(axs, (("GDS", 100, 200, "STX GDS-17-80-4 (pliki 100 i 200)"), ("GDN", 300, 400, "STX GDN-25-100-8 (pliki 300 i 400)"))):
        for n, c, lab in ((free, "#1d3557", "bez masy"), (mass, "#e76f51", "z masą")):
            f, z = sini[n]
            ax.semilogx(f, np.abs(z), color=c, lw=1.4, label=f"{lab}, Fs = {fits[n]['Fs']:.1f} Hz".replace(".", ","))
            fm = np.geomspace(fits[n]["Fs"] / 4, fits[n]["Fs"] * 5, 300)
            ax.semilogx(fm, np.abs(z_model([fits[n][k] for k in ("Re", "Le", "Res", "Fs", "Qms")], fm)), color=c, lw=0.8, ls="--")
        ax.set_xlim(10, 2000)
        zf, zz = sini[free]
        ax.set_ylim(0, 1.15 * np.abs(zz[zf < 2000]).max())
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Częstotliwość [Hz]")
        ax.set_ylabel("|Z| [Ω]")
        ax.legend(fontsize=8)
    save(fig, "z_impedancja.png")

    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
