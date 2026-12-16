# Proiect ALGA – Proiecții ortogonale

Proiect făcut la seminarul de ALGA (anul 1, AIASI).

## Parte interactiva
- **R² / R³**: primește vectori, construiește baza cu Gram–Schmidt, proiecteaza vectorii pe $W$, componenta ortogonală.
- **Semnale ($\mathbb{R}^n$)**: un CSV cu semnal, proiectat pe un subspațiu W (bază polinomială, Fourier sau din CSV) și proiectează semnalul pe W.
- Pentru semnale se folosește least squares rezolvat numeric prin **QR** (`A = QR`, `ŝ = Q Q^T y`), deci obțin direct cea mai bună aproximare a lui `y` în W.

## Stack
- Python 3
- `marimo` (UI)
- `numpy` (calcule, Gram–Schmidt, QR)
- `matplotlib` (grafice 2D/3D)

## Structură
- `app.py` – aplicația principală (UI + logica pe tab-uri)
- `linalg_utils.py` – Gram–Schmidt, proiecții
- `signal_utils.py` – citire CSV, baze, proiecție semnal
- `plots.py` – grafice
- `teorie/` – notițele teoretice afișate în app
- `exemple/`, `exemple_baze/` – CSV-uri de test

## Rulare
```bash
make install
make run
```
sau
```
pip install -r requirements.txt
python -m marimo run app.py
```

