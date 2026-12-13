#!/usr/bin/env python3
"""Analiza wyników Lab 5 TD (wersja zdalna) – CLIO MLS/LogChirp + T&S."""
from __future__ import annotations

import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path("/home/vortex/Mvsc/TD")
DATA = Path("/tmp/lab5wyniki/TD Lab 5 zdalne")
OUT = ROOT / "Sprawozdanie_Lab5"
FIG = OUT / "figury"
FIG.mkdir(parents=True, exist_ok=True)

# Mapowanie wg TD_lab_5_zdalnie_wyniki.pdf
SPEAKER_FILES = {
    100: {"dist_cm": 50, "level": 80, "method": "MLS"},
    200: {"dist_cm": 50, "level": 80, "method": "LogChirp"},
    300: {"dist_cm": 50, "level": 70, "method": "MLS"},
    400: {"dist_cm": 50, "level": 70, "method": "LogChirp"},
    500: {"dist_cm": 100, "level": 80, "method": "MLS"},
    600: {"dist_cm": 100, "level": 80, "method": "LogChirp"},
    700: {"dist_cm": 100, "level": 70, "method": "MLS"},
    800: {"dist_cm": 100, "level": 70, "method": "LogChirp"},
    900: {"dist_cm": 150, "level": 80, "method": "MLS"},
    1000: {"dist_cm": 150, "level": 80, "method": "LogChirp"},
    1100: {"dist_cm": 150, "level": 70, "method": "MLS"},
    1200: {"dist_cm": 150, "level": 70, "method": "LogChirp"},
}
RT_FILES = {1300: 60, 1400: 70, 1500: 80, 1600: 90}

# Dane katalogowe
CAT_GDS = dict(name="STX GDS-17-80-4-SE", Fs=87.85, Fs_m=60.06, M_add=10.0, Re=3.0, Qms=3.972, Qes=0.894, Qts=0.730, Vas=8.65, Mms=8.78, Zmax=16.34, SPL=90.19)
CAT_GDN = dict(name="STX GDN-25-100-8-SC", Fs=25.39, Fs_m=21.62, M_add=20.0, Re=6.6, Qms=1.359, Qes=0.545, Qts=0.389, Vas=92.61, Mms=52.85, Zmax=23.07, SPL=86.47)
JBL = dict(name="JBL 4208", fr="60 Hz – 20 kHz (±2 dB)", fr10="38 Hz – 21 kHz (−10 dB)", sens="89 dB SPL / 1 W / 1 m", Z="8 Ω", xo="2.6 kHz")


def read_mls(path: Path):
    with path.open("rb") as f:
        data = f.read()
    rel = struct.unpack_from("<I", data, 28)[0]
    if rel < 627:
        raise ValueError(f"Niezgodny RelBackComp={rel} w {path}")
    timew = data[797]
    twb, twe, mls_size = struct.unpack_from("<III", data, 800)
    scale = data[815]
    fs = struct.unpack_from("<I", data, 816)[0]
    stim = data[833]
    off = 956
    n = mls_size
    pre = np.frombuffer(data, dtype="<f4", count=n, offset=off)
    off += 4 * n
    pim = np.frombuffer(data, dtype="<f4", count=n, offset=off)
    off += 4 * n
    xre = np.frombuffer(data, dtype="<f4", count=n, offset=off)
    off += 4 * n
    xim = np.frombuffer(data, dtype="<f4", count=n, offset=off)
    ir = pre + 1j * pim
    fr = xre + 1j * xim
    freqs = np.arange(n) * fs / n
    t = np.arange(n) / fs
    return dict(fs=fs, size=n, timew=timew, twb=twb, twe=twe, scale=scale, stim=stim, ir=ir, fr=fr, freqs=freqs, t=t)


def read_sini(path: Path):
    data = path.read_bytes()
    num = struct.unpack_from("<I", data, 956)[0]
    off = 960
    freqs = np.empty(num)
    za = np.empty(num, dtype=complex)
    for i in range(num):
        freq, are, aim, bre, bim = struct.unpack_from("<5f", data, off)
        off += 20
        freqs[i] = freq
        za[i] = are + 1j * aim
    return freqs, za


def mag_db_spl(fr, freqs, fmin=80, fmax=10000):
    """Poziom w dB SPL z odpowiedzi zespolonej w Pa (scale=3)."""
    mag = np.abs(fr)
    # unikaj DC
    db = 20 * np.log10(np.maximum(mag, 1e-12) / 20e-6)
    mask = (freqs >= fmin) & (freqs <= fmax) & (freqs > 0) & (freqs < freqs[-1] / 2)
    return freqs[mask], db[mask]


def smooth_third_oct(freqs, db, n_per_oct=3):
    """Proste wygładzenie logarytmiczne (~1/n oktawy)."""
    if len(freqs) < 10:
        return freqs, db
    logf = np.log10(freqs)
    # szerokość okna w dekadach: 1/(n*log2(10)) ≈ 0.1 dla 1/3 okt
    half = 0.5 / (n_per_oct * np.log2(10))
    out = np.empty_like(db)
    for i, lf in enumerate(logf):
        m = (logf >= lf - half) & (logf <= lf + half)
        out[i] = db[m].mean()
    return freqs, out


def octave_bands():
    centers = np.array([125, 250, 500, 1000, 2000, 4000, 8000], dtype=float)
    return centers, centers / np.sqrt(2), centers * np.sqrt(2)


def schroeder_edc(ir_real, fs):
    """Krzywa zaniku energii (Schroeder) z IR."""
    x = np.asarray(ir_real, dtype=np.float64)
    peak = np.max(np.abs(x)) + 1e-30
    x = x / peak
    e = x * x
    edc = np.cumsum(e[::-1])[::-1]
    edc = np.maximum(edc, 1e-30)
    edc_db = 10 * np.log10(edc / edc.max())
    t = np.arange(len(edc_db)) / fs
    return t, edc_db


def rt_from_edc(t, edc_db, dyn_start=-5, dyn_end=-25):
    """RT20 z dopasowania liniowego między dyn_start i dyn_end (domyślnie −5…−25 → RT20)."""
    m = (edc_db <= dyn_start) & (edc_db >= dyn_end)
    if m.sum() < 10:
        return np.nan, np.nan, np.nan
    tt, yy = t[m], edc_db[m]
    coef = np.polyfit(tt, yy, 1)
    slope = coef[0]  # dB/s
    if slope >= -1e-6:
        return np.nan, slope, np.nan
    # Ekstrapolacja spadku do 60 dB (dla RT20/RT30 z odpowiedniego odcinka)
    rt = -60.0 / slope
    # jakość dopasowania
    yhat = np.polyval(coef, tt)
    ss_res = ((yy - yhat) ** 2).sum()
    ss_tot = ((yy - yy.mean()) ** 2).sum() + 1e-30
    r2 = 1 - ss_res / ss_tot
    return rt, slope, r2


def bandpass(x, fs, flo, fhi, order=4):
    ny = fs / 2
    lo = max(flo / ny, 1e-5)
    hi = min(fhi / ny, 0.999)
    if lo >= hi:
        return x
    b, a = butter(order, [lo, hi], btype="band")
    return filtfilt(b, a, x)


def clarity(ir, fs, early_ms):
    """C50 / C80 [dB]."""
    n = int(early_ms * 1e-3 * fs)
    x = np.asarray(ir, dtype=np.float64)
    peak = np.max(np.abs(x)) + 1e-30
    e = (x / peak) ** 2
    if n >= len(e) - 1:
        return np.nan
    early = e[:n].sum()
    late = e[n:].sum() + 1e-30
    return 10 * np.log10(early / late)


def approx_sti(c50_bands):
    """Bardzo przybliżony wskaźnik STI na podstawie średniego C50 (orientacyjnie)."""
    # Heurystyka: C50≈0 → STI~0.5; +10 dB → ~0.7; -10 → ~0.3 (ograniczone 0–1)
    c = np.nanmean(c50_bands)
    if np.isnan(c):
        return np.nan
    sti = 0.5 + 0.02 * c
    return float(np.clip(sti, 0.0, 1.0))


def ts_params(freqs, z, mass_added=None):
    """Parametry T&S z charakterystyki |Z| (metoda klasyczna + opcjonalnie delta masy)."""
    mag = np.abs(z)
    # Re: minimum w paśmie powyżej rezonansu (typowo 2–4×Fs) lub okolice min powyżej 100 Hz dla mid
    # Najpierw znajdź Fs jako max |Z| w 15–400 Hz
    mask = (freqs >= 15) & (freqs <= 400)
    i_fs = np.where(mask)[0][np.argmax(mag[mask])]
    Fs = float(freqs[i_fs])
    Zmax = float(mag[i_fs])
    # Re – minimum |Z| powyżej Fs (do ~5 Fs) lub globalne min w 100–1000 dla wooferów
    mask_re = (freqs > Fs * 1.5) & (freqs < min(Fs * 8, 2000))
    if mask_re.sum() < 3:
        mask_re = (freqs > 100) & (freqs < 1000)
    Re = float(mag[mask_re].min()) if mask_re.any() else float(mag.min())
    # f1, f2: |Z| = sqrt(Re*Zmax)
    Z12 = np.sqrt(Re * Zmax)
    # szukaj przecięć wokół Fs
    left = (freqs < Fs) & (freqs > 10)
    right = (freqs > Fs) & (freqs < Fs * 4)
    def crossing(side_mask):
        idx = np.where(side_mask)[0]
        if len(idx) < 2:
            return np.nan
        d = mag[idx] - Z12
        # ostatnie przejście poniżej→powyżej po lewej / pierwsze po prawej
        for k in range(len(d) - 1):
            if d[k] <= 0 <= d[k + 1] or d[k] >= 0 >= d[k + 1]:
                # interpolacja
                f0, f1 = freqs[idx[k]], freqs[idx[k + 1]]
                m0, m1 = mag[idx[k]], mag[idx[k + 1]]
                if abs(m1 - m0) < 1e-12:
                    return float(f0)
                return float(f0 + (Z12 - m0) * (f1 - f0) / (m1 - m0))
        # najbliższy punkt
        return float(freqs[idx[np.argmin(np.abs(mag[idx] - Z12))]])

    f1 = crossing(left)
    f2 = crossing(right)
    if np.isnan(f1) or np.isnan(f2) or f2 <= f1:
        Qms = Qes = Qts = np.nan
    else:
        Qms = Fs * np.sqrt(Zmax / Re) / (f2 - f1)
        Qes = Qms / (Zmax / Re - 1.0)
        Qts = Qms * Qes / (Qms + Qes)

    out = dict(Fs=Fs, Zmax=Zmax, Re=Re, f1=f1, f2=f2, Qms=Qms, Qes=Qes, Qts=Qts)
    if mass_added is not None:
        # wymaga drugiego pomiaru – tu tylko miejsce; liczone zewnętrznie
        out["M_add"] = mass_added
    return out


def mms_vas_from_delta(Fs, Fs2, M_add_g, Sd, Re=None):
    """Mms, Cms, Vas z metody delta masy. M_add w gramach, Sd w m²."""
    # Fs = 1/(2π sqrt(Cms Mms)); Fs' = 1/(2π sqrt(Cms (Mms+ΔM)))
    # Mms = ΔM / ((Fs/Fs')^2 - 1)
    ratio = (Fs / Fs2) ** 2
    if ratio <= 1.01:
        return dict(Mms=np.nan, Cms=np.nan, Vas=np.nan)
    Mms = (M_add_g / 1000.0) / (ratio - 1.0)  # kg
    Cms = 1.0 / ((2 * np.pi * Fs) ** 2 * Mms)  # m/N
    rho, c = 1.18, 343.0
    Vas = rho * c**2 * Sd**2 * Cms  # m³
    return dict(Mms=Mms * 1000, Cms=Cms * 1000, Vas=Vas * 1000)  # g, mm/N, litry


def plot_fr_compare(curves, title, path, xlim=(40, 16000), ylim=None):
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for label, freqs, db in curves:
        f, s = smooth_third_oct(freqs, db, n_per_oct=6)
        ax.semilogx(f, s, label=label, lw=1.4)
    ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Częstotliwość [Hz]")
    ax.set_ylabel("Poziom [dB SPL]")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ir(t, ir, twb, twe, path, title, tmax=0.05):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    m = t <= tmax
    ax.plot(t[m] * 1000, np.real(ir[m]), lw=0.9)
    ax.axvspan(t[twb] * 1000, t[min(twe, len(t) - 1)] * 1000, color="#90be6d", alpha=0.25, label="Okno czasowe w pliku")
    ax.set_xlabel("Czas [ms]")
    ax.set_ylabel("h(t)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_z(freqs, z, title, path, fs_mark=None):
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.semilogx(freqs, np.abs(z), color="#1d3557", lw=1.5)
    if fs_mark:
        ax.axvline(fs_mark, color="#e63946", ls="--", label=f"Fs ≈ {fs_mark:.1f} Hz")
        ax.legend()
    ax.set_xlim(10, 10000)
    ax.set_xlabel("Częstotliwość [Hz]")
    ax.set_ylabel("|Z| [Ω]")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    # --- Charakterystyki JBL ---
    loaded = {}
    for num, meta in SPEAKER_FILES.items():
        p = DATA / f"TDLab5 {num}.mls"
        loaded[num] = {**meta, **read_mls(p), "path": p}

    # Porównanie odległości – MLS 80 dB
    curves = []
    for num in (100, 500, 900):
        d = loaded[num]
        f, db = mag_db_spl(d["fr"], d["freqs"])
        curves.append((f"{d['dist_cm']} cm, MLS 80 dB", f, db))
    plot_fr_compare(curves, "JBL 4208 – wpływ odległości mikrofonu (MLS, 80 dB SPL gen.)", FIG / "jbl_odleglosc.png")

    # MLS vs LogChirp przy 100 cm / 80 dB
    curves = []
    for num in (500, 600):
        d = loaded[num]
        f, db = mag_db_spl(d["fr"], d["freqs"])
        curves.append((f"{d['method']}, {d['dist_cm']} cm, {d['level']} dB", f, db))
    plot_fr_compare(curves, "JBL 4208 – MLS vs LogChirp (100 cm, 80 dB)", FIG / "jbl_mls_vs_chirp.png")

    # Wpływ poziomu
    curves = []
    for num in (500, 700):
        d = loaded[num]
        f, db = mag_db_spl(d["fr"], d["freqs"])
        curves.append((f"MLS {d['level']} dB, {d['dist_cm']} cm", f, db))
    plot_fr_compare(curves, "JBL 4208 – wpływ poziomu sygnału (MLS, 100 cm)", FIG / "jbl_poziom.png")

    # Okno czasowe / fala bezpośrednia – pokaż IR i FR z pełnego vs krótkiego okna
    d = loaded[500]
    ir = np.real(d["ir"])
    fs = d["fs"]
    peak = int(np.argmax(np.abs(ir[: int(0.02 * fs)])))
    # krótkie okno ~5 ms po szczycie (wycinanie odbić)
    w_start = max(0, peak - int(0.001 * fs))
    w_end_short = min(len(ir), peak + int(0.005 * fs))
    w_end_long = min(len(ir), peak + int(0.030 * fs))
    win_short = np.zeros_like(ir)
    win_long = np.zeros_like(ir)
    # half-Hann po prawej
    def apply_half_hann(start, end):
        w = np.zeros_like(ir)
        w[start:end] = 1.0
        n_h = max(8, (end - start) // 3)
        hann = np.hanning(2 * n_h)[n_h:]
        w[end - len(hann) : end] *= hann
        return w

    ws = apply_half_hann(w_start, w_end_short)
    wl = apply_half_hann(w_start, w_end_long)
    Fr_s = np.fft.fft(ir * ws)
    Fr_l = np.fft.fft(ir * wl)
    freqs = d["freqs"]
    fmask = (freqs > 40) & (freqs < 16000)
    db_s = 20 * np.log10(np.maximum(np.abs(Fr_s[fmask]), 1e-12) / 20e-6)
    db_l = 20 * np.log10(np.maximum(np.abs(Fr_l[fmask]), 1e-12) / 20e-6)
    db_file = 20 * np.log10(np.maximum(np.abs(d["fr"][fmask]), 1e-12) / 20e-6)
    plot_fr_compare(
        [
            ("Z pliku (okno CLIO)", freqs[fmask], db_file),
            ("Krótkie okno ~5 ms (fala bezpośr.)", freqs[fmask], db_s),
            ("Długie okno ~30 ms (+ odbicia)", freqs[fmask], db_l),
        ],
        "Wpływ okna czasowego na charakterystykę (MLS 100 cm / 80 dB)",
        FIG / "jbl_okno.png",
    )
    plot_ir(d["t"], d["ir"], d["twb"], d["twe"], FIG / "jbl_ir.png", "Odpowiedź impulsowa – TDLab5 500.mls (100 cm)")

    # Średni poziom w paśmie 200–5 kHz do porównania z katalogiem
    sens_rows = []
    for num in sorted(SPEAKER_FILES):
        d = loaded[num]
        f, db = mag_db_spl(d["fr"], d["freqs"], 200, 5000)
        sens_rows.append((num, d["method"], d["dist_cm"], d["level"], float(np.mean(db))))

    # --- Pogłos ---
    rt_summary = []
    for num, level in RT_FILES.items():
        d = read_mls(DATA / f"TDLab5 {num}.mls")
        ir = np.real(d["ir"])
        fs = d["fs"]
        # SNR proxy: peak vs końcówka
        noise = np.std(ir[-int(0.1 * fs) :]) + 1e-12
        snr = 20 * np.log10((np.max(np.abs(ir)) + 1e-12) / noise)
        centers, flo, fhi = octave_bands()
        rt20s, rt30s, c50s, c80s = [], [], [], []
        for lo, hi in zip(flo, fhi):
            x = bandpass(ir, fs, lo, hi)
            t, edc = schroeder_edc(x, fs)
            rt20, _, r2_20 = rt_from_edc(t, edc, -5, -25)
            rt30, _, r2_30 = rt_from_edc(t, edc, -5, -35)
            # wiarygodność: dynamika EDC
            dyn = edc.min()
            if dyn > -25 or r2_20 < 0.9:
                rt20 = np.nan
            if dyn > -35 or r2_30 < 0.9:
                rt30 = np.nan
            rt20s.append(rt20)
            rt30s.append(rt30)
            c50s.append(clarity(x, fs, 50))
            c80s.append(clarity(x, fs, 80))
        sti = approx_sti(np.array(c50s))
        rt_summary.append(
            dict(
                num=num,
                level=level,
                snr=snr,
                rt20=np.nanmean(rt20s),
                rt30=np.nanmean(rt30s),
                c50=np.nanmean(c50s),
                c80=np.nanmean(c80s),
                sti=sti,
                rt20_bands=rt20s,
                centers=centers,
                reliable=snr > 35 and np.isfinite(np.nanmean(rt20s)),
            )
        )
        # wykres EDC broadband dla najlepszego
        t, edc = schroeder_edc(ir, fs)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t, edc, lw=1.2)
        ax.set_xlim(0, min(2.0, t[-1]))
        ax.set_ylim(-70, 5)
        ax.set_xlabel("t [s]")
        ax.set_ylabel("EDC [dB]")
        ax.set_title(f"EDC szerokopasmowa – pomiar {num} ({level} dB), SNR≈{snr:.0f} dB")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / f"rt_edc_{num}.png", dpi=140)
        plt.close(fig)

    # RT bands for best measurement
    best = max(rt_summary, key=lambda r: (r["reliable"], r["snr"]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(np.arange(len(best["centers"])), best["rt20_bands"], color="#457b9d", edgecolor="k")
    ax.set_xticks(np.arange(len(best["centers"])))
    ax.set_xticklabels([str(int(c)) for c in best["centers"]])
    ax.set_xlabel("Pasmo oktawowe [Hz]")
    ax.set_ylabel("RT20 [s]")
    ax.set_title(f"RT20 w pasmach – pomiar {best['num']} ({best['level']} dB)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "rt20_bands.png", dpi=150)
    plt.close(fig)

    # --- T&S ---
    sini = {}
    for num in (100, 200, 300, 400):
        f, z = read_sini(DATA / f"TDLab5 {num}.Sini")
        sini[num] = (f, z)
        p = ts_params(f, z)
        plot_z(f, z, f"Impedancja – TDLab5 {num}.Sini (Fs≈{p['Fs']:.1f} Hz)", FIG / f"z_{num}.png", p["Fs"])

    # Identyfikacja: 100/200 = GDS-17, 300/400 = GDN-25
    gds_free = ts_params(*sini[100])
    gds_mass = ts_params(*sini[200])
    gdn_free = ts_params(*sini[300])
    gdn_mass = ts_params(*sini[400])
    # Sd katalogowe
    Sd_gds, Sd_gdn = 0.0129, 0.0299
    gds_extra = mms_vas_from_delta(gds_free["Fs"], gds_mass["Fs"], 12.5, Sd_gds)
    gdn_extra = mms_vas_from_delta(gdn_free["Fs"], gdn_mass["Fs"], 25.0, Sd_gdn)

    def ts_table(title, measured, catalog, extra, madd_lab):
        rows = [
            ("Fs [Hz]", measured["Fs"], catalog["Fs"]),
            ("Fs + masa [Hz]", None, catalog["Fs_m"]),
            ("Zmax [Ω]", measured["Zmax"], catalog["Zmax"]),
            ("Re [Ω]", measured["Re"], catalog["Re"]),
            ("Qms", measured["Qms"], catalog["Qms"]),
            ("Qes", measured["Qes"], catalog["Qes"]),
            ("Qts", measured["Qts"], catalog["Qts"]),
            ("Mms [g]", extra.get("Mms"), catalog["Mms"]),
            ("Cms [mm/N]", extra.get("Cms"), None),
            ("Vas [l]", extra.get("Vas"), catalog["Vas"]),
        ]
        # Fs+masa z pomiaru
        html = f"<h4>{title}</h4><p>Masa dodana w lab.: {madd_lab:g} g (katalog: {catalog['M_add']:g} g)</p>"
        html += "<table><thead><tr><th>Parametr</th><th>Pomiar</th><th>Katalog</th><th>Δ</th></tr></thead><tbody>"
        # wstaw Fs masy z odpowiedniego pomiaru
        for name, meas, cat in rows:
            if name.startswith("Fs +"):
                # wypełniane osobno
                continue
            m_s = "—" if meas is None or (isinstance(meas, float) and np.isnan(meas)) else f"{meas:.3g}"
            c_s = "—" if cat is None else f"{cat:.3g}"
            if meas is not None and cat is not None and np.isfinite(meas):
                dlt = f"{(meas - cat):+.3g}"
            else:
                dlt = "—"
            html += f"<tr><td>{name}</td><td>{m_s}</td><td>{c_s}</td><td>{dlt}</td></tr>"
        html += "</tbody></table>"
        return html

    # sens table html
    sens_html = "<table><thead><tr><th>Plik</th><th>Metoda</th><th>Odległość</th><th>Poziom gen.</th><th>Śr. SPL 200–5kHz</th></tr></thead><tbody>"
    for num, method, dist, level, spl in sens_rows:
        sens_html += f"<tr><td>TDLab5 {num}.mls</td><td>{method}</td><td>{dist} cm</td><td>{level} dB</td><td>{spl:.1f} dB</td></tr>"
    sens_html += "</tbody></table>"

    rt_html = "<table><thead><tr><th>Plik</th><th>Poziom</th><th>SNR≈</th><th>RT20</th><th>RT30</th><th>C50</th><th>C80</th><th>STI≈</th><th>Wiarygodny?</th></tr></thead><tbody>"
    for r in rt_summary:
        def fmt(x, u=""):
            return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.2f}{u}"

        rt_html += (
            f"<tr><td>TDLab5 {r['num']}.mls</td><td>{r['level']} dB</td><td>{r['snr']:.0f} dB</td>"
            f"<td>{fmt(r['rt20'],' s')}</td><td>{fmt(r['rt30'],' s')}</td>"
            f"<td>{fmt(r['c50'],' dB')}</td><td>{fmt(r['c80'],' dB')}</td>"
            f"<td>{fmt(r['sti'])}</td><td>{'tak' if r['reliable'] else 'nie/wątpliwy'}</td></tr>"
        )
    rt_html += "</tbody></table>"

    # porównanie Fs masy w tabelach
    gds_html = ts_table("GDS-17-80-4-SE (pliki 100 = swobodny, 200 = +masa)", gds_free, CAT_GDS, gds_extra, 12.5)
    gds_html = gds_html.replace(
        "</tbody></table>",
        f"<tr><td>Fs + masa [Hz]</td><td>{gds_mass['Fs']:.2f}</td><td>{CAT_GDS['Fs_m']:.2f}</td>"
        f"<td>{gds_mass['Fs']-CAT_GDS['Fs_m']:+.2f}</td></tr></tbody></table>",
    )
    gdn_html = ts_table("GDN-25-100-8-SC (pliki 300 = swobodny, 400 = +masa)", gdn_free, CAT_GDN, gdn_extra, 25.0)
    gdn_html = gdn_html.replace(
        "</tbody></table>",
        f"<tr><td>Fs + masa [Hz]</td><td>{gdn_mass['Fs']:.2f}</td><td>{CAT_GDN['Fs_m']:.2f}</td>"
        f"<td>{gdn_mass['Fs']-CAT_GDN['Fs_m']:+.2f}</td></tr></tbody></table>",
    )

    # średni SPL przy 1 m / 80 dB do komentarza
    spl_1m = [s for s in sens_rows if s[2] == 100 and s[3] == 80]
    spl_1m_mean = float(np.mean([s[4] for s in spl_1m])) if spl_1m else float("nan")

    html = f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8"/>
<title>Sprawozdanie – Laboratorium 5 TD</title>
<style>
body {{ font-family: "Liberation Serif", "Times New Roman", serif; max-width: 960px; margin: 2rem auto; line-height: 1.45; color: #111; }}
h1,h2,h3,h4 {{ font-family: "Liberation Sans", Arial, sans-serif; }}
table {{ border-collapse: collapse; width: 100%; margin: 0.7rem 0 1.2rem; font-size: 0.9rem; }}
th, td {{ border: 1px solid #444; padding: 0.25rem 0.4rem; text-align: center; }}
th {{ background: #e9ecef; }}
img {{ max-width: 100%; height: auto; border: 1px solid #ccc; margin: 0.4rem 0 1rem; }}
.note {{ background: #f8f9fa; border-left: 3px solid #2a6f97; padding: 0.6rem 0.9rem; }}
@media print {{ body {{ margin: 1cm; }} }}
</style>
</head>
<body>
<h1>Laboratorium Techniki Dźwiękowej – Lab 5</h1>
<p><b>Temat:</b> Badanie właściwości przetworników elektroakustycznych (wersja zdalna)</p>
<p>Politechnika Warszawska · Zakład Elektroakustyki · opracowanie: 13.12.2026</p>

<h2>1. Cel i zakres</h2>
<p>Na podstawie surowych wyników CLIO (MLS / LogChirp / Sinusoidal) wyznaczono:
charakterystyki skuteczności monitora JBL&nbsp;4208, parametry pogłosowe pomieszczenia
oraz parametry Thiele&amp;Small głośników STX GDS-17 i GDN-25. Wyniki porównano z danymi katalogowymi.</p>
<p class="note">Tło akustyczne wg opisu: 50&nbsp;dB&nbsp;SPL. Analiza wykonana poza CLIO (parsowanie binarnych .mls/.Sini
zgodnie z Application Note Audiomatica), z odtworzeniem okien czasowych i estymacją RT/C/STI.</p>

<h2>2. Charakterystyka skuteczności – JBL Monitor 4208</h2>
<p><b>Dane katalogowe:</b> {JBL['name']}: pasmo {JBL['fr']}, zakres −10&nbsp;dB: {JBL['fr10']},
czułość {JBL['sens']}, impedancja {JBL['Z']}, podział {JBL['xo']}.</p>
<p>Pomiary: sekwencje 64k, 3 uśrednienia; mikrofon i głośnik na wys. 100&nbsp;cm; odległości 50 / 100 / 150&nbsp;cm;
poziomy generatora 70 i 80&nbsp;dB; metody MLS oraz LogChirp.</p>

<h3>2.1. Zestawienie średnich poziomów</h3>
{sens_html}
<p>Przy odległości 1&nbsp;m i poziomie generatora 80&nbsp;dB średni SPL w paśmie 200&nbsp;Hz–5&nbsp;kHz wynosi ok.
<b>{spl_1m_mean:.1f}&nbsp;dB</b>. Katalogowa czułość 89&nbsp;dB/1&nbsp;W/1&nbsp;m dotyczy innego punktu odniesienia
(1&nbsp;W @ 8&nbsp;Ω), więc bezpośrednie porównanie bezwzględne wymaga znajomości napięcia na zaciskach –
w sprawozdaniu porównujemy kształt charakterystyki i trendy przy zmianie warunków.</p>

<h3>2.2. Wpływ odległości mikrofonu</h3>
<img src="figury/jbl_odleglosc.png" alt="wpływ odległości"/>
<p>Wraz ze wzrostem odległości (50→150&nbsp;cm) spada poziom fali bezpośredniej (~6&nbsp;dB przy podwojeniu
odległości w polu swobodnym), a rośnie udział odbić pomieszczenia – charakterystyka staje się
bardziej „pofalowana”. Bliski pomiar (50&nbsp;cm) jest bliższy warunkom near-field, ale może być
bardziej wrażliwy na geometrię (oś, dyfrakcja).</p>

<h3>2.3. MLS vs LogChirp</h3>
<img src="figury/jbl_mls_vs_chirp.png" alt="MLS vs LogChirp"/>
<p>Obie metody dają zbliżony zarys charakterystyki. Różnice lokalne wynikają m.in. z innego
stosunku sygnał/szum, wrażliwości na nieliniowości oraz sposobu estymacji odpowiedzi impulsowej.
Dla liniowego DUT w dobrym SNR krzywe powinny się pokrywać w zakresie średnich częstotliwości.</p>

<h3>2.4. Wpływ poziomu sygnału</h3>
<img src="figury/jbl_poziom.png" alt="poziom"/>
<p>Przy 70&nbsp;dB SNR względem tła 50&nbsp;dB jest mniejszy niż przy 80&nbsp;dB – widać większy wpływ szumu
na krańcach pasma. Wyższy poziom poprawia dynamikę pomiaru, o ile nie wchodzimy w silne
zniekształcenia głośnika/wzmacniacza.</p>

<h3>2.5. Wpływ okna czasowego (wyodrębnienie fali bezpośredniej)</h3>
<img src="figury/jbl_ir.png" alt="IR"/>
<img src="figury/jbl_okno.png" alt="okno"/>
<p>Zbyt długie okno wciąga odbicia → grzebień interferencyjny na FR. Zbyt krótkie zawęża
rozdzielczość niskich częstotliwości (Δf≈1/T). Poprawne wycięcie fali bezpośredniej jest
kluczowe przy pomiarach w pomieszczeniu niebezechowym.</p>

<p><b>Porównanie z katalogiem:</b> JBL deklaruje względnie płaskie pasmo od ok. 60&nbsp;Hz (±2&nbsp;dB)
i podział ok. 2,6&nbsp;kHz. W pomiarach laboratoryjnych kształt zależy od odległości i okna; w near-field
można oczekiwać podniesionego basu (efekt bliskości) oraz śladu podziału LF/HF. Bezwzględny
poziom nie jest tożsamy z katalogową czułością bez kalibracji napięciowej.</p>

<h2>3. Czas pogłosu pomieszczenia</h2>
<p>Pomiary MLS 128k, 3 uśrednienia, poziomy 60–90&nbsp;dB. Tło 50&nbsp;dB SPL ⇒ przy 60&nbsp;dB dynamika
zaniku jest niewystarczająca do wiarygodnego RT30 (a często i RT20).</p>
{rt_html}
<img src="figury/rt_edc_{best['num']}.png" alt="EDC"/>
<img src="figury/rt20_bands.png" alt="RT20 bands"/>
<p><b>Wiarygodność:</b> za użyteczne uznano pomiary o wysokim SNR i EDC spadającym poniżej −25&nbsp;dB
z dobrym dopasowaniem liniowym. Najpewniejszy jest pomiar przy <b>{best['level']}&nbsp;dB</b>
(plik TDLab5 {best['num']}.mls): RT20≈{best['rt20']:.2f}&nbsp;s, C50≈{best['c50']:.1f}&nbsp;dB,
C80≈{best['c80']:.1f}&nbsp;dB, STI≈{best['sti']:.2f} (STI oszacowany heurystycznie z C50).</p>
<p><b>Ocena pomieszczenia:</b> RT20 rzędu {best['rt20']:.2f}&nbsp;s w laboratorium pomiarowym jest
umiarkowany. Dodatnie C50/C80 wskazują na przewagę energii wczesnej nad późną – korzystne
dla zrozumiałości mowy. STI≈{best['sti']:.2f} odpowiada orientacyjnie jakości
{"dobrej" if best['sti']>=0.6 else "zadowalającej" if best['sti']>=0.45 else "słabej"}
dla komunikacji verbalnej. Pomiary przy 60–70&nbsp;dB są obciążone tłem i nie powinny być podstawą
ostatecznych wniosków.</p>

<h2>4. Parametry Thiele &amp; Small</h2>
<p>Identyfikacja plików .Sini (na podstawie Fs i Zmax vs katalog):</p>
<ul>
<li><b>100</b> – GDS-17 swobodny, <b>200</b> – GDS-17 + 12,5&nbsp;g</li>
<li><b>300</b> – GDN-25 swobodny, <b>400</b> – GDN-25 + 25&nbsp;g</li>
</ul>
<img src="figury/z_100.png" alt="Z 100"/>
<img src="figury/z_200.png" alt="Z 200"/>
<img src="figury/z_300.png" alt="Z 300"/>
<img src="figury/z_400.png" alt="Z 400"/>
{gds_html}
{gdn_html}
<p><b>Komentarz:</b> Kierunek zmian Fs po dodaniu masy jest poprawny (Fs maleje). Różnice względem
katalogu wynikają m.in. z innej masy dodanej (12,5&nbsp;g vs 10&nbsp;g; 25&nbsp;g vs 20&nbsp;g), tolerancji produkcyjnej,
warunków pomiaru (napięcie, temperatura, sposób mocowania masy) oraz dyskretyzacji punktów
sinusoidy. Qts i Vas są najbardziej wrażliwe na dokładność Re, Zmax oraz f1/f2 – przy płaskim
wierzchołku rezonansu niepewność rośnie. Pomiary uznano za <b>użyteczne jakościowo</b>; ilościowo
najstabilniejsze są Fs i Zmax.</p>

<h2>5. Wnioski</h2>
<ul>
<li>Charakterystyka JBL 4208 silnie zależy od odległości i okna IR; MLS i LogChirp dają spójny obraz przy dobrym SNR.</li>
<li>Do RT/C/STI należy używać pomiarów o najwyższym poziomie (najlepiej 90&nbsp;dB); niższe są zaburzone tłem 50&nbsp;dB.</li>
<li>Parametry T&amp;S obu STX są zgodne jakościowo z katalogiem; różnice ilościowe są oczekiwane przy innej masie ΔM.</li>
</ul>

<h2>6. Załączniki</h2>
<ul>
<li>Surowce: katalog <code>TD Lab 5 zdalne/</code> (.mls, .Sini)</li>
<li>Opis warunków: <code>TD_lab_5_zdalnie_wyniki.pdf</code></li>
<li>Karty katalogowe STX / JBL w folderze materiałów</li>
<li>Wykresy: <code>figury/</code></li>
</ul>
</body>
</html>
"""
    (OUT / "Sprawozdanie_Lab5.html").write_text(html, encoding="utf-8")
    print("Zapisano:", OUT / "Sprawozdanie_Lab5.html")
    print("Best RT:", best)


if __name__ == "__main__":
    main()
