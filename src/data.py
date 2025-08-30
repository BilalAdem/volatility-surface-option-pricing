\
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Dict, Optional

def _synth_underlying_path(S0: float = 5000.0, mu: float = 0.05, sigma: float = 0.2, days:int=252, seed:int=42):
    rng = np.random.default_rng(seed)
    dt = 1/252
    rets = (mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*rng.standard_normal(days)
    path = S0*np.exp(np.cumsum(rets))
    dates = pd.date_range(datetime.today().date(), periods=days, freq="B")
    return pd.Series(path, index=dates, name="S")

def _synth_option_chain(S: float, r: float, maturities_days=(30,60,90,180,360), strikes=None, base_iv=0.22):
    # Create synthetic option chain with a smile
    if strikes is None:
        strikes = np.round(np.linspace(0.6*S, 1.4*S, 21), 2)
    rows = []
    for Tdays in maturities_days:
        T = Tdays/365.0
        for K in strikes:
            moneyness = np.log(K/S)
            # Simple smile: higher vol away from ATM + mild skew
            iv = base_iv*(1 + 0.3*(moneyness**2))*(1 + 0.1*np.sign(moneyness))
            rows.append({"expiration_days": Tdays, "T": T, "K": K, "iv_synth": float(iv)})
    df = pd.DataFrame(rows)
    return df

def try_load_yfinance(symbol: str = "^GSPC") -> Optional[Dict]:
    """Return dict with keys: 'underlying' (last close), 'r' (flat), 'chain' (DataFrame like yfinance options).
    Returns None if yfinance not available or no internet.
    """
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d")
        if hist.empty:
            return None
        S = float(hist["Close"].iloc[-1])
        # Risk-free approx via 1y Treasury could be added; here use flat r
        r = 0.02
        # Build synthetic-like chain from available maturities
        exps = ticker.options
        rows = []
        for exp in exps[:6]:  # limit to a few maturities for speed
            opt = ticker.option_chain(exp)
            for side, df in [("calls", opt.calls), ("puts", opt.puts)]:
                if df is None or df.empty: 
                    continue
                df = df.copy()
                df["expiration"] = pd.to_datetime(exp)
                df["side"] = side
                rows.append(df)
        if not rows:
            return {"underlying": S, "r": r, "chain": None}
        chain = pd.concat(rows, ignore_index=True)
        return {"underlying": S, "r": r, "chain": chain}
    except Exception:
        return None

def load_data(symbol: str="^GSPC") -> Tuple[float, float, pd.DataFrame]:
    """High-level loader: tries yfinance; if it fails, builds a synthetic chain."""
    yfd = try_load_yfinance(symbol)
    if yfd is not None and yfd.get("chain") is not None:
        S = yfd["underlying"]; r = yfd["r"]; chain = yfd["chain"]
        # Keep necessary columns; create time-to-maturity in years
        chain = chain.rename(columns={"strike":"K", "lastPrice":"price"})
        chain["T"] = (pd.to_datetime(chain["expiration"]) - pd.Timestamp.utcnow()).dt.days.clip(lower=1)/365.0
        # Drop obvious bad rows
        chain = chain.dropna(subset=["K","price","T"])
        chain = chain[chain["T"]>0]
        return S, r, chain[["K","price","T","impliedVolatility","side","expiration"]].reset_index(drop=True)
    # Fallback: synthetic
    S = 5000.0
    r = 0.02
    synth = _synth_option_chain(S, r)
    # Create mid prices from BS with the synthetic IV; price both call and put
    from .pricing import bs_price
    rows = []
    for _,row in synth.iterrows():
        for side in ("calls","puts"):
            price = bs_price(S, row["K"], r, row["T"], row["iv_synth"], side=side[:-1])  # "call"/"put"
            rows.append({"K":row["K"], "price":price, "T":row["T"], "impliedVolatility":row["iv_synth"], "side":side, "expiration": pd.Timestamp.utcnow()+pd.Timedelta(days=int(row["T"]*365))})
    chain = pd.DataFrame(rows)
    return S, r, chain
