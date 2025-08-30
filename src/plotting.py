\
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def plot_smile(df, T_target, ax=None, label=None):
    d = df.loc[(df["T"].sub(T_target)).abs().idxmin()]
    tol = 5/365
    sl = df[(df["T"] > d["T"]-tol) & (df["T"] < d["T"]+tol)].copy()
    if "IV" in sl.columns:
        y = sl["IV"]
    else:
        y = sl["impliedVolatility"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sl["K"], y, marker="o", linestyle="-",
            label=label or f"T≈{d['T']:.2f}y")
    ax.set_xlabel("Strike K")
    ax.set_ylabel("Implied Vol")
    ax.grid(True)
    if label is not None:
        ax.legend()
    return ax


def plot_surface(df, ax=None):
    # Build a grid (K,T)->IV
    piv = df.pivot_table(index="T", columns="K", values="IV", aggfunc="mean")
    Tvals = piv.index.values
    Kvals = piv.columns.values
    TT, KK = np.meshgrid(Tvals, Kvals, indexing="ij")
    ZZ = piv.values
    fig = None
    if ax is None:
        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(KK, TT, ZZ, linewidth=0, antialiased=True)
    ax.set_xlabel("Strike K")
    ax.set_ylabel(
        "Maturity T (years)")
    ax.set_zlabel("Implied Vol")
    return ax


def savefig(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
