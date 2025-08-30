\
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Callable, Dict
from math import log, sqrt, exp
from scipy.stats import norm
from scipy.optimize import brentq, minimize

# -------- Black-Scholes --------
def bs_d1(S,K,r,T,sigma):
    return (np.log(S/K) + (r + 0.5*sigma**2)*T)/(sigma*np.sqrt(T))

def bs_d2(S,K,r,T,sigma):
    return bs_d1(S,K,r,T,sigma) - sigma*np.sqrt(T)

def bs_price(S,K,r,T,sigma, side="call"):
    if T <= 0:  # intrinsic
        if side=="call":
            return max(0.0, S-K)
        else:
            return max(0.0, K-S)
    d1 = bs_d1(S,K,r,T,sigma); d2 = d1 - sigma*np.sqrt(T)
    if side=="call":
        return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)

def implied_vol(price, S,K,r,T, side="call", a=1e-6, b=5.0):
    # Root on f(sigma)=BS(sigma)-price
    if T<=0 or price<=0:
        return np.nan
    def f(sig):
        return bs_price(S,K,r,T,sig,side=side)-price
    try:
        return brentq(f, a, b, maxiter=500, xtol=1e-10)
    except Exception:
        return np.nan

# -------- SABR (Hagan) --------
@dataclass
class SABRParams:
    alpha: float
    beta: float
    rho: float
    nu: float

def sabr_iv_hagan(F, K, T, p:SABRParams, eps=1e-12):
    # Hagan 2002 lognormal vol
    if F<=0 or K<=0 or T<=0: 
        return np.nan
    beta = p.beta; alpha=p.alpha; rho=p.rho; nu=p.nu
    one_m_beta = 1.0 - beta
    FK = F*K
    logFK = np.log(F/K)
    z = (nu/alpha) * (FK**(0.5*one_m_beta)) * logFK
    xz = np.log((np.sqrt(1-2*rho*z+z*z)+z - rho)/(1-rho+eps))
    A = alpha / ( (FK)**(0.5*one_m_beta) * (1 + one_m_beta**2/24*logFK**2 + one_m_beta**4/1920*logFK**4) )
    B = 1 + ( (one_m_beta**2/24)*(alpha**2)/( (FK)**(one_m_beta) ) + 0.25*rho*beta*nu*alpha/( (FK)**(0.5*one_m_beta) ) + (2-3*rho**2)/24 * nu**2 )*T
    if abs(z) < 1e-12:
        return A*B
    return A * (z/xz) * B

def calibrate_sabr(F, T, Ks, IVs, beta=0.5, bounds=((1e-6,5.0),(-0.999,0.999),(1e-6,5.0))):
    # Fit alpha, rho, nu; keep beta fixed (common practice)
    Ks = np.asarray(Ks); IVs=np.asarray(IVs)
    mask = np.isfinite(IVs) & np.isfinite(Ks) & (Ks>0)
    Ks = Ks[mask]; IVs = IVs[mask]
    def obj(x):
        alpha, rho, nu = x
        p = SABRParams(alpha=alpha, beta=beta, rho=rho, nu=nu)
        mod = np.array([sabr_iv_hagan(F, K, T, p) for K in Ks])
        return np.nanmean((mod - IVs)**2)
    x0 = np.array([0.2, 0.0, 0.5])
    res = minimize(obj, x0, bounds=bounds, method="L-BFGS-B")
    p = SABRParams(alpha=res.x[0], beta=beta, rho=res.x[1], nu=res.x[2])
    rmse = np.sqrt(res.fun)
    return p, rmse

# -------- Heston (semi-closed form) --------
@dataclass
class HestonParams:
    kappa: float  # mean reversion speed
    theta: float  # long-run variance
    sigma: float  # vol of vol
    rho: float    # correlation
    v0: float     # initial variance

def _heston_char(u, T, r, S0, p:HestonParams):
    kappa, theta, sigma, rho, v0 = p.kappa, p.theta, p.sigma, p.rho, p.v0
    i = 1j
    d = np.sqrt((rho*sigma*i*u - kappa)**2 + sigma**2*(i*u + u**2))
    g = (kappa - rho*sigma*i*u - d) / (kappa - rho*sigma*i*u + d)
    # Avoid numerical issues when |g|~1
    expdT = np.exp(-d*T)
    C = r*i*u*T + (kappa*theta/(sigma**2))*((kappa - rho*sigma*i*u - d)*T - 2*np.log((1 - g*expdT)/(1-g)))
    D = ((kappa - rho*sigma*i*u - d)/sigma**2) * ((1 - expdT)/(1 - g*expdT))
    return np.exp(C + D*v0 + i*u*np.log(S0))

def _Pj(j, S0, K, T, r, p:HestonParams, limit=200.0, N=2000):
    # Numerical integration of Heston probabilities P1/P2
    # j=1 or 2
    u = np.linspace(1e-6, limit, N)
    i = 1j
    if j==1:
        phi = lambda uu: _heston_char(uu - i, T, r, S0, p) / (S0 * (i*uu))
    else:
        phi = lambda uu: _heston_char(uu, T, r, S0, p) / (i*uu)
    integrand = np.real(np.exp(-1j*u*np.log(K)) * phi(u))
    # Trapezoidal
    du = (u[-1] - u[0])/(N-1)
    return 0.5 + (1/np.pi) * np.sum(integrand)*du

def heston_price(S0, K, r, T, p:HestonParams):
    if T<=0:
        return max(0.0, S0-K)
    P1 = _Pj(1, S0, K, T, r, p)
    P2 = _Pj(2, S0, K, T, r, p)
    return S0*P1 - K*np.exp(-r*T)*P2

def calibrate_heston(S0, r, Ks, Ts, market_prices, init:HestonParams=None, bounds=None):
    Ks = np.asarray(Ks); Ts = np.asarray(Ts); market_prices = np.asarray(market_prices)
    mask = np.isfinite(Ks) & np.isfinite(Ts) & np.isfinite(market_prices) & (Ts>0) & (Ks>0)
    Ks = Ks[mask]; Ts = Ts[mask]; market_prices = market_prices[mask]
    if init is None:
        init = HestonParams(kappa=1.5, theta=0.04, sigma=0.6, rho=-0.5, v0=0.04)
    if bounds is None:
        bounds = [(1e-4,10.0), (1e-6,1.0), (1e-4,5.0), (-0.999,0.999), (1e-6,1.0)]
    x0 = np.array([init.kappa, init.theta, init.sigma, init.rho, init.v0])
    def obj(x):
        p = HestonParams(*x)
        model = np.array([heston_price(S0, K, r, T, p) for K,T in zip(Ks,Ts)])
        return np.nanmean((model - market_prices)**2)
    res = minimize(obj, x0, bounds=bounds, method="L-BFGS-B", options={"maxiter":200})
    ph = HestonParams(*res.x)
    rmse = np.sqrt(res.fun)
    return ph, rmse

# Utility: BS vs Heston RMSE on a slice
def rmse_bs_vs_heston(S, r, Ks, T, ivs, heston_params):
    # Compare BS prices with IVs vs Heston prices (same Ks,T)
    bs_prices = np.array([bs_price(S, K, r, T, iv, side="call") for K,iv in zip(Ks,ivs)])
    h_prices = np.array([heston_price(S, K, r, T, heston_params) for K in Ks])
    return np.sqrt(np.nanmean((bs_prices - h_prices)**2))
