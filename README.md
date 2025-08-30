# Projet 1 – Volatility Surface & Option Pricing (4 semaines)

**Objectif :** Montrer la maîtrise des modèles de volatilité et des produits dérivés.

## Roadmap (S1 → S4)

- **S1** : Collecte des données d’options (Yahoo Finance → SPX, Euro Stoxx, CAC40). Implémentation Black–Scholes (pricing call/put). Extraction de la volatilité implicite.
- **S2** : Construction d’un smile/skew (2D) et d’une surface de volatilité (strike × maturité × vol implicite).
- **S3** : Implémentation et calibration d’un modèle avancé (Heston + SABR).
- **S4** : Comparaison Black–Scholes vs Heston, plots 3D, RMSE de calibration.

## Stack

Python: `pandas`, `numpy`, `scipy.optimize`, `matplotlib`, `yfinance`.
(Optionnel) `QuantLib` si vous souhaitez aller plus loin.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Lancer le notebook

```bash
jupyter notebook notebooks/VolSurface_OptionPricing.ipynb
```

Le notebook :

1. Télécharge les chaînes d’options (SPX par défaut via `yfinance`).
2. Price BS (call/put), en déduit `IV` par Brent.
3. Construit smile/surface.
4. Calibre SABR (Hagan) et Heston sur une échéance/plusieurs strikes.
5. Compare BS vs Heston et calcule un RMSE.

> Astuce hors‑ligne : si la collecte échoue (pas d’Internet), un dataset synthétique est généré pour démontrer toutes les étapes et produire des images dans `images/`.

## Structure

```
volatility-surface-option-pricing/
├─ notebooks/
│  └─ VolSurface_OptionPricing.ipynb
├─ src/
│  ├─ data.py
│  ├─ pricing.py
│  └─ plotting.py
├─ images/  # figures générées
├─ requirements.txt
├─ README.md
└─ LICENSE
```

## Résultats attendus

- Smiles/skews par maturité.
- Surface 3D (strike, maturité, IV).
- Paramètres calibrés SABR & Heston.
- Tableau RMSE de calibration et figures comparatives.

---

**Avertissement pédagogique :** Ce code est conçu pour être clair et modulaire, avec une précision numérique suffisante pour une étude applied/educative. Pour la production, pensez aux optimisations (quadratures rapides, calibration robuste multi‑start, contrôle des bornes, etc.).
