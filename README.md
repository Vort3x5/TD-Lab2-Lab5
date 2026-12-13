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

Skrypty generują wykresy do katalogów `figury/` i wypisują wyliczone wartości.

```bash
pip install numpy scipy matplotlib
python3 scripts/lab2_analiza.py
unzip "Laboratorium 5 - materiały/Wyniki pomiarów/TD Lab 5 zdalne.zip" -d /tmp/lab5wyniki
python3 scripts/lab5_analiza.py "/tmp/lab5wyniki/TD Lab 5 zdalne"
```
