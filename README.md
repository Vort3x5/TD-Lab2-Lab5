# Technika Dźwiękowa – Lab 2 i Lab 5

Sprawozdania i materiały z laboratorium TD (Politechnika Warszawska, Zakład Elektroakustyki).

## Lab 2 – Właściwości słuchu

- Audiometria + test MUSHRA / SAQI (binauralne dekodery ambisoniczne)
- Sprawozdanie: [`Sprawozdanie_Lab2/Sprawozdanie_Lab2.pdf`](Sprawozdanie_Lab2/Sprawozdanie_Lab2.pdf)
- Dane: `mushra.csv`, `tc.csv`, `ext.csv`, `DpHlOgDG.jpg`
- Instrukcja: `TD_Lab_2_26Z.pdf`

## Lab 5 – Przetworniki elektroakustyczne (wersja zdalna)

- Charakterystyka JBL 4208, pogłos pomieszczenia, parametry Thiele & Small (STX GDS-17 / GDN-25)
- Sprawozdanie: [`Sprawozdanie_Lab5/Sprawozdanie_Lab5.pdf`](Sprawozdanie_Lab5/Sprawozdanie_Lab5.pdf)
- Materiały: `Laboratorium 5 - materiały/`

## Skrypty analizy

```bash
nix-shell -p python3Packages.numpy python3Packages.matplotlib python3Packages.scipy --run \
  'python3 scripts/lab2_analiza.py && python3 scripts/lab5_analiza.py'
```

Uwaga: skrypt Lab 5 oczekuje rozpakowanych plików `.mls`/`.Sini` w `/tmp/lab5wyniki/TD Lab 5 zdalne` (z `Wyniki pomiarów/TD Lab 5 zdalne.zip`).
