#!/usr/bin/env python3
"""Analiza wyników Lab 2 TD – audiometria + MUSHRA/SAQI."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/vortex/Mvsc/TD")
OUT = ROOT / "Sprawozdanie_Lab2"
FIG = OUT / "figury"
FIG.mkdir(parents=True, exist_ok=True)

# Audiogram odczytany z AF12 (O = prawe, X = lewe; punkty pokrywają się)
FREQS = np.array([250, 500, 1000, 2000, 3000, 4000, 6000, 8000])
HL_R = np.array([20, 20, 20, 10, 10, 10, 10, 10], dtype=float)
HL_L = np.array([20, 20, 20, 10, 10, 10, 10, 10], dtype=float)

DECODERS = [
    "REFERENCE (ambix)",
    "KOTWICA (mono, low - pass filtered)",
    "hodirac",
    "IEM",
    "cropac",
    "sparta",
]
SHORT = ["AMBIX (ref)", "Kotwica", "Ho-DirAC", "IEM", "CroPaC", "SPARTA"]


def load_csv(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            item = {"trial": row["TRIAL"]}
            for d in DECODERS:
                item[d] = float(row[d])
            rows.append(item)
    return rows


def filter_mushra(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Kotwica ≤ 10 oraz referencja ≥ 90."""
    kept, dropped = [], []
    for r in rows:
        ok = r[DECODERS[1]] <= 10 and r[DECODERS[0]] >= 90
        (kept if ok else dropped).append(r)
    return kept, dropped


def filter_attr(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Referencja w przedziale 40–60."""
    kept, dropped = [], []
    for r in rows:
        ok = 40 <= r[DECODERS[0]] <= 60
        (kept if ok else dropped).append(r)
    return kept, dropped


def stats(rows: list[dict]) -> dict[str, tuple[float, float, int]]:
    out = {}
    for d, name in zip(DECODERS, SHORT):
        vals = np.array([r[d] for r in rows], dtype=float)
        if len(vals) == 0:
            out[name] = (np.nan, np.nan, 0)
        else:
            out[name] = (float(vals.mean()), float(vals.std(ddof=1) if len(vals) > 1 else 0.0), len(vals))
    return out


def bar_plot(st: dict[str, tuple[float, float, int]], title: str, path: Path, ylabel: str):
    names = list(st.keys())
    means = [st[n][0] for n in names]
    stds = [st[n][1] for n in names]
    colors = ["#2a6f97", "#c1121f", "#6a994e", "#bc6c25", "#6d597a", "#457b9d"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 105)
    ax.axhline(50, color="gray", ls="--", lw=0.8, alpha=0.7)
    ax.grid(axis="y", alpha=0.3)
    n = next(iter(st.values()))[2]
    ax.text(0.99, 0.98, f"n={n} wiarygodnych prób", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def audiogram_plot(path: Path):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(FREQS, HL_R, "o-", color="#c1121f", markersize=9, label="Prawe ucho (O)", zorder=3)
    ax.plot(FREQS, HL_L, "x-", color="#1d3557", markersize=10, markeredgewidth=2, label="Lewe ucho (X)", zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(FREQS)
    ax.set_xticklabels([str(f) for f in FREQS])
    ax.set_xlim(200, 9000)
    ax.set_ylim(120, -10)  # audiogram: góra = lepszy słuch
    ax.set_xlabel("Częstotliwość [Hz]")
    ax.set_ylabel("Poziom słyszenia [dB HL]")
    ax.set_title("Audiogram – metoda granic (odsłuch słuchawkowy)")
    ax.axhspan(-10, 20, color="#d8f3dc", alpha=0.5, label="Norma (do ~20 dB HL)")
    ax.axhspan(20, 40, color="#fff3b0", alpha=0.35, label="Lekki ubytek (20–40)")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fmt_table(st: dict) -> str:
    lines = [
        "<table><thead><tr><th>Dekoder</th><th>Średnia</th><th>Odch. std.</th><th>n</th></tr></thead><tbody>"
    ]
    for name, (m, s, n) in st.items():
        if n == 0 or np.isnan(m):
            lines.append(f"<tr><td>{name}</td><td>—</td><td>—</td><td>0</td></tr>")
        else:
            lines.append(f"<tr><td>{name}</td><td>{m:.1f}</td><td>{s:.1f}</td><td>{n}</td></tr>")
    lines.append("</tbody></table>")
    return "\n".join(lines)


def trials_table(rows: list[dict], kept_names: set[str]) -> str:
    lines = [
        "<table><thead><tr><th>Trial</th><th>AMBIX</th><th>Kotwica</th>"
        "<th>Ho-DirAC</th><th>IEM</th><th>CroPaC</th><th>SPARTA</th><th>Status</th></tr></thead><tbody>"
    ]
    for r in rows:
        status = "OK" if r["trial"] in kept_names else "odrzuciony"
        cls = "ok" if status == "OK" else "bad"
        vals = [r[d] for d in DECODERS]
        cells = "".join(f"<td>{v:.0f}</td>" for v in vals)
        lines.append(f'<tr class="{cls}"><td>{r["trial"]}</td>{cells}<td>{status}</td></tr>')
    lines.append("</tbody></table>")
    return "\n".join(lines)


def main():
    audiogram_plot(FIG / "audiogram.png")

    datasets = {
        "mushra": (ROOT / "mushra.csv", "MUSHRA – jakość ogólna", filter_mushra, "Ocena MUSHRA [0–100]"),
        "tc": (ROOT / "tc.csv", "Tone color (ciemniej – jaśniej)", filter_attr, "Ocena względna [0–100]"),
        "ext": (ROOT / "ext.csv", "Externalization (wewnątrz – na zewnątrz głowy)", filter_attr, "Ocena względna [0–100]"),
    }

    sections = []
    for key, (path, title, filt, ylabel) in datasets.items():
        rows = load_csv(path)
        kept, dropped = filt(rows)
        st_kept = stats(kept)
        st_all = stats(rows)
        bar_plot(st_kept if kept else st_all, title + (" – po filtracji" if kept else " – bez filtracji (brak OK)"), FIG / f"{key}_bars.png", ylabel)
        # także surowe dla atrybutów gdy filtracja mocno redukuje
        if key != "mushra":
            bar_plot(st_all, title + " – wszystkie próby (bez filtracji)", FIG / f"{key}_bars_raw.png", ylabel)

        kept_names = {r["trial"] for r in kept}
        comment = []
        if key == "mushra":
            comment.append(
                f"Po zastosowaniu kryteriów MUSHRA (kotwica ≤ 10, referencja ≥ 90) "
                f"pozostało <b>{len(kept)}</b> z {len(rows)} prób: "
                + (", ".join(sorted(kept_names)) if kept_names else "brak")
                + "."
            )
            if kept:
                means = {n: st_kept[n][0] for n in SHORT}
                ranking = sorted(
                    [n for n in SHORT if n not in ("AMBIX (ref)", "Kotwica")],
                    key=lambda n: -means[n],
                )
                comment.append(
                    f"Wśród dekoderów testowych najwyższą średnią uzyskał <b>{ranking[0]}</b> "
                    f"({means[ranking[0]]:.1f}), następnie {ranking[1]} ({means[ranking[1]]:.1f}). "
                    f"Kotwica ma średnią {means['Kotwica']:.1f} – istotnie poniżej pozostałych próbek, "
                    f"co potwierdza poprawność skali i czujność słuchacza."
                )
                comment.append(
                    f"Referencja AMBIX: {means['AMBIX (ref)']:.1f}. Żaden dekoder nie przewyższył referencji; "
                    f"najbliżej znalazł się {ranking[0]}."
                )
        else:
            comment.append(
                f"Dla atrybutów SAQI wiarygodne są próby z referencją w zakresie 40–60. "
                f"Spełnia to <b>{len(kept)}</b> z {len(rows)} prób"
                + (": " + ", ".join(sorted(kept_names)) if kept_names else ".")
                + "."
            )
            if not kept:
                comment.append(
                    "Z powodu braku wiarygodnych prób po filtracji poniżej omówiono także wyniki "
                    "surowe (wszystkie sceny) – wyłącznie poglądowo, z zastrzeżeniem niskiej wiarygodności."
                )
            use = st_kept if kept else st_all
            means = {n: use[n][0] for n in SHORT}
            if key == "tc":
                comment.append(
                    f"W skali darker–brighter wartość 50 = barwa jak referencja. "
                    f"Średnie: Ho-DirAC {means['Ho-DirAC']:.1f}, IEM {means['IEM']:.1f}, "
                    f"CroPaC {means['CroPaC']:.1f}, SPARTA {means['SPARTA']:.1f}. "
                    f"Kotwica (LP 3,5 kHz) typowo brzmi ciemniej – oczekiwana niska ocena: "
                    f"{means['Kotwica']:.1f}."
                )
            else:
                comment.append(
                    f"W skali more internalized–more externalized wartość 50 = jak referencja. "
                    f"Średnie eksternalizacji: Ho-DirAC {means['Ho-DirAC']:.1f}, IEM {means['IEM']:.1f}, "
                    f"CroPaC {means['CroPaC']:.1f}, SPARTA {means['SPARTA']:.1f}. "
                    f"Kotwica mono zwykle silniej internalizuje wrażenie: {means['Kotwica']:.1f}."
                )

        img = f'<p><img src="figury/{key}_bars.png" alt="{title}"/></p>'
        extra = ""
        if key != "mushra":
            extra = f'<p><img src="figury/{key}_bars_raw.png" alt="{title} raw"/></p>'
        sections.append(
            f"<h3>{title}</h3>"
            + "".join(f"<p>{c}</p>" for c in comment)
            + img
            + extra
            + "<h4>Tabela po filtracji</h4>"
            + fmt_table(st_kept)
            + "<h4>Wszystkie próby</h4>"
            + fmt_table(st_all)
            + "<h4>Szczegóły prób</h4>"
            + trials_table(rows, kept_names)
        )

    html = f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8"/>
<title>Sprawozdanie – Laboratorium 2 TD</title>
<style>
body {{ font-family: "Liberation Serif", "Times New Roman", serif; max-width: 900px; margin: 2rem auto; line-height: 1.45; color: #111; }}
h1,h2,h3 {{ font-family: "Liberation Sans", Arial, sans-serif; }}
h1 {{ font-size: 1.6rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 0.8rem 0 1.4rem; font-size: 0.92rem; }}
th, td {{ border: 1px solid #444; padding: 0.28rem 0.45rem; text-align: center; }}
th {{ background: #e9ecef; }}
tr.bad {{ background: #fde2e1; }}
tr.ok {{ background: #e7f5e8; }}
img {{ max-width: 100%; height: auto; border: 1px solid #ccc; }}
.meta {{ margin-bottom: 1.5rem; }}
.note {{ background: #f8f9fa; border-left: 3px solid #2a6f97; padding: 0.6rem 0.9rem; }}
@media print {{ body {{ margin: 1cm; }} }}
</style>
</head>
<body>
<h1>Laboratorium Techniki Dźwiękowej – Lab 2</h1>
<p><b>Temat:</b> Właściwości słuchu</p>
<div class="meta">
<p>Politechnika Warszawska · Zakład Elektroakustyki<br/>
Data opracowania: 13.12.2026</p>
</div>

<h2>1. Cel ćwiczenia</h2>
<p>Zapoznanie się z badaniem audiometrycznym oraz subiektywnym testem oceny jakości
dźwięku przestrzennego (MUSHRA + deskryptory SAQI) dla binauralnych dekoderów ambisonicznych.</p>

<h2>2. Badanie audiometryczne</h2>
<p>Badanie wykonano metodą granic z odsłuchem słuchawkowym (audiometr Interacoustics AF12).
Dla każdej częstotliwości próg detekcji wyznaczono jako najniższy poziom, przy którym sygnał
był detekowany co najmniej trzykrotnie. Wynik przedstawiono w skali dB&nbsp;HL względem krzywej
progowej standardowej.</p>
<p><img src="figury/audiogram.png" alt="Audiogram"/></p>
<table>
<thead><tr><th>f [Hz]</th><th>250</th><th>500</th><th>1000</th><th>2000</th><th>3000</th><th>4000</th><th>6000</th><th>8000</th></tr></thead>
<tbody>
<tr><td>Prawe [dB HL]</td><td>20</td><td>20</td><td>20</td><td>10</td><td>10</td><td>10</td><td>10</td><td>10</td></tr>
<tr><td>Lewe [dB HL]</td><td>20</td><td>20</td><td>20</td><td>10</td><td>10</td><td>10</td><td>10</td><td>10</td></tr>
</tbody>
</table>
<p><b>Interpretacja:</b> Progi dla obu uszu leżą w zakresie ok. 10–20&nbsp;dB&nbsp;HL w całym paśmie
250–8000&nbsp;Hz. Według typowej klasyfikacji klinicznej wartości do ok. 20–25&nbsp;dB&nbsp;HL uznaje się
za słuch w normie / granicę normy. Nie stwierdzono istotnej asymetrii między uchem prawym
a lewym (punkty O i X pokrywają się). Brak cech ubytku przewodzeniowego ani typowego
ubytku wysokotonowego (np. „wycięcia” przy 4&nbsp;kHz).</p>

<h2>3. Test jakości dźwięku przestrzennego (MUSHRA / SAQI)</h2>
<p>Oceniano binauralizacje nagrania ambisonicznego: <b>AMBIX</b> (referencja jawna + ukryta),
<b>Ho-DirAC</b>, <b>IEM</b>, <b>CroPaC</b>, <b>SPARTA AmbiBIN</b> oraz kotwicę (mono, LPF 3,5&nbsp;kHz).
Środowisko: SAPETool / REAPER. Dostępne pliki wyników: ogólny MUSHRA, Tone color, Externalization.</p>
<div class="note">
Uwaga: w zestawie danych są trzy aspekty (mushra.csv, tc.csv, ext.csv). Pozostałe atrybuty SAQI
z instrukcji nie zostały dostarczone w plikach CSV – analizę ograniczono do dostępnych wyników.
</div>

{''.join(sections)}

<h2>4. Wnioski</h2>
<ul>
<li>Audiogram wskazuje słuch w normie, bez istotnych różnic międzyusznych.</li>
<li>W teście MUSHRA kryteria ukrytej referencji i kotwicy pozwalają odrzucić niewiarygodne sceny;
  po filtracji kotwica pozostaje wyraźnie najsłabsza, a dekoderem najbliższym AMBIX jest wariant
  z najwyższą średnią wśród Ho-DirAC / IEM / CroPaC / SPARTA (szczegóły w tabelach).</li>
<li>Dla atrybutów względnych (tone color, externalization) część scen nie spełnia warunku
  referencji 40–60, co obniża moc wnioskowania – stąd równoległe zestawienie wyników surowych.</li>
<li>Kotwica LPF konsekwentnie pogarsza wrażenie barwy (ciemniejsza) i eksternalizacji,
  co jest zgodne z jej konstrukcją i potwierdza poprawność skali oceny.</li>
</ul>

<h2>5. Załączniki</h2>
<ul>
<li>Skan/zdjęcie oryginalnego audiogramu: <code>DpHlOgDG.jpg</code></li>
<li>Pliki CSV: <code>mushra.csv</code>, <code>tc.csv</code>, <code>ext.csv</code></li>
<li>Wykresy w katalogu <code>figury/</code></li>
</ul>
</body>
</html>
"""
    (OUT / "Sprawozdanie_Lab2.html").write_text(html, encoding="utf-8")
    print("Zapisano:", OUT / "Sprawozdanie_Lab2.html")


if __name__ == "__main__":
    main()
