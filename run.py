\
"""
Quick runner to generate figures offline (uses synthetic data if yfinance fails).
"""
import pandas as pd
from src.data import load_data
from src.pricing import bs_price, implied_vol, calibrate_sabr, sabr_iv_hagan, HestonParams, calibrate_heston, heston_price
from src.plotting import plot_smile, plot_surface, savefig
import matplotlib.pyplot as plt
import numpy as np

S, r, chain = load_data("^GSPC")
df = chain.copy()
if df['impliedVolatility'].isna().all() or (df['impliedVolatility']<=0).all():
    df['IV'] = [implied_vol(p, S, K, r, T, side='call' if s=='calls' else 'put') for K,p,T,s in zip(df['K'], df['price'], df['T'], df['side'])]
else:
    df['IV'] = df['impliedVolatility']
df = df[np.isfinite(df['IV']) & (df['IV']>0) & (df['K']>0) & (df['T']>0)].copy()

# Smiles
targets = [30/365, 90/365, 180/365, 365/365]
fig, ax = plt.subplots(figsize=(7,4))
for t in targets:
    plot_smile(df, t, ax=ax)
ax.legend()
savefig('images/smiles.png')

# Surface
df_call = df[df['side']=='calls'].copy().sample(min(len(df[df['side']=='calls']), 1500), random_state=0)
piv = df_call.pivot_table(index='T', columns='K', values='IV', aggfunc='mean').interpolate(axis=0).interpolate(axis=1).dropna(how='any')
df_grid = piv.stack().reset_index(); df_grid.columns=['T','K','IV']

fig = plt.figure(figsize=(7,5))
ax = fig.add_subplot(111, projection='3d')
plot_surface(df_grid, ax=ax)
savefig('images/surface.png')

# Calibration on ~90d
T_target = 90/365; tol = 7/365
slice_df = df[(df['T']>T_target-tol)&(df['T']<T_target+tol)&(df['side']=='calls')].copy().sort_values('K')
F = S*np.exp(r*slice_df['T'].mean())
p_sabr, rmse_sabr = calibrate_sabr(F, slice_df['T'].mean(), slice_df['K'].values, slice_df['IV'].values, beta=0.5)
slice_df['IV_SABR'] = [sabr_iv_hagan(F, K, slice_df['T'].mean(), p_sabr) for K in slice_df['K']]

Ks = slice_df['K'].values
Ts = np.full_like(Ks, slice_df['T'].mean())
mkt_prices = [bs_price(S, K, r, Ts[0], iv, side='call') for K,iv in zip(Ks, slice_df['IV'])]
ph, rmse_heston = calibrate_heston(S, r, Ks, Ts, mkt_prices, init=HestonParams(1.5,0.05,0.6,-0.5,0.05))
slice_df['Price_Heston'] = [heston_price(S, K, r, Ts[0], ph) for K in Ks]
slice_df['IV_Heston'] = [implied_vol(p, S, K, r, Ts[0], side='call') for p,K in zip(slice_df['Price_Heston'], Ks)]

fig, ax = plt.subplots(figsize=(7,4))
ax.plot(slice_df['K'], slice_df['IV'], marker='o', linestyle='-', label='Market IV')
ax.plot(slice_df['K'], slice_df['IV_SABR'], linestyle='--', label='SABR (Hagan)')
ax.plot(slice_df['K'], slice_df['IV_Heston'], linestyle=':', label='Heston (via price→IV)')
ax.set_xlabel("Strike K"); ax.set_ylabel("Implied Vol"); ax.grid(True); ax.legend()
savefig('images/slice_fit.png')

slice_df.to_csv("images/calibration_slice_results.csv", index=False)
print("Generated: images/smiles.png, images/surface.png, images/slice_fit.png, images/calibration_slice_results.csv")
print("SABR RMSE:", rmse_sabr, "Heston Price RMSE:", rmse_heston)
