"""Model features. The local price medians are the part that is easy to get wrong.

Leak-free: for each sale, the median adjusted price of sales in the same area strictly BEFORE that
sale's date (a rolling window). This is information a valuer would really have on the day.

Leaky (for the demonstration only): the same three-year window, but centred on the sale, so it contains
the sale being predicted and sales that happen after it. It looks harmless, but it hands the model part
of the answer. Everything else (model, split, other features) is identical.
"""
import numpy as np
import pandas as pd

WINDOW = "1095D"     # look back three years
MIN_COUNT = 3        # fewer earlier sales than this -> treat the median as missing

AREAS = {"county": ["county"],
         "eircode": ["county", "eircode_area"],
         "locality": ["county", "locality"],
         "street": ["county", "street"]}      # address without the house number


def _prior_median(df: pd.DataFrame, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Rolling median of log adjusted price per area, using only sales on EARLIER dates.

    df must be sorted by date. Rows whose area key is missing get NaN / 0.
    """
    y = np.log(df["price_adj"].to_numpy())
    dates = df["date"].to_numpy()
    med = np.full(len(df), np.nan)
    cnt = np.zeros(len(df))
    for _, pos in df.groupby(keys, sort=False, dropna=True).indices.items():
        g = pd.Series(y[pos], index=pd.DatetimeIndex(dates[pos]))
        r = g.rolling(WINDOW, closed="left")          # closed='left': the sale's own date is excluded
        med[pos] = r.median().to_numpy()
        cnt[pos] = r.count().fillna(0).to_numpy()
    med[cnt < MIN_COUNT] = np.nan
    return med, cnt


def _leaky_median(df: pd.DataFrame, keys: list[str]) -> np.ndarray:
    """Same 3-year area median, but centred on the sale: it includes the sale itself and the 18 months after it."""
    y = np.log(df["price_adj"].to_numpy())
    dates = df["date"].to_numpy()
    med = np.full(len(df), np.nan)
    cnt = np.zeros(len(df))
    for _, pos in df.groupby(keys, sort=False, dropna=True).indices.items():
        g = pd.Series(y[pos], index=pd.DatetimeIndex(dates[pos]))
        r = g.rolling(WINDOW, center=True, closed="both")
        med[pos] = r.median().to_numpy()
        cnt[pos] = r.count().fillna(0).to_numpy()
    med[cnt < MIN_COUNT] = np.nan
    return med


def build(df: pd.DataFrame, leaky: bool = False) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["new_dwelling"] = df["new_dwelling"]
    X["vat_exclusive"] = df["vat_exclusive"]
    X["apartment_hint"] = df["apartment_hint"]
    X["has_eircode"] = (df["eircode_area"] != "").astype(int)
    X["months_since_2010"] = (df["date"].dt.year - 2010) * 12 + df["date"].dt.month
    X["county"] = df["county"].astype("category")
    X["size_band"] = df["size_band"].astype("category")
    keyed = df.assign(locality=df["locality"].replace("", np.nan),
                      eircode_area=df["eircode_area"].replace("", np.nan),
                      street=df["street"].replace("", np.nan))
    for name, keys in AREAS.items():
        if leaky:
            X[f"{name}_median"] = _leaky_median(keyed, keys)
            X[f"{name}_count"] = _prior_median(keyed, keys)[1]
        else:
            X[f"{name}_median"], X[f"{name}_count"] = _prior_median(keyed, keys)
    return X
