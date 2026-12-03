"""Download and clean the public data: Property Price Register (PPR) and the CSO price index."""
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PPR_CSV = RAW / "PPR-ALL.csv"
CSO_JSON = RAW / "cso_hpm09.json"

PPR_URL = "https://www.propertypriceregister.ie/website/npsra/ppr/npsra-ppr.nsf/Downloads/PPR-ALL.zip/$FILE/PPR-ALL.zip"
CSO_URL = "https://ws.cso.ie/public/api.restful/PxStat.Data.Cube_API.ReadDataset/HPM09/JSON-stat/2.0/en"

VAT_RATE = 0.135          # VAT on new homes; VAT-exclusive prices are grossed up so all prices are comparable
MIN_PRICE, MAX_PRICE = 30_000, 3_000_000

# County -> CSO RPPI regional series (NUTS 3 regions; Louth is in Mid-East since the 2016 revision).
CSO_REGION = {
    "Dublin": "05",                                     # Dublin, all residential properties
    **dict.fromkeys(["Cavan", "Donegal", "Leitrim", "Monaghan", "Sligo"], "21"),        # Border
    **dict.fromkeys(["Laois", "Longford", "Offaly", "Westmeath"], "14"),                # Midland
    **dict.fromkeys(["Galway", "Mayo", "Roscommon"], "15"),                             # West
    **dict.fromkeys(["Kildare", "Meath", "Wicklow", "Louth"], "22"),                    # Mid-East
    **dict.fromkeys(["Clare", "Limerick", "Tipperary"], "23"),                          # Mid-West
    **dict.fromkeys(["Carlow", "Kilkenny", "Waterford", "Wexford"], "24"),              # South-East
    **dict.fromkeys(["Cork", "Kerry"], "19"),                                           # South-West
}


def download():
    """Fetch both sources into data/raw/ (skips files that already exist)."""
    RAW.mkdir(parents=True, exist_ok=True)
    if not PPR_CSV.exists():
        print("downloading Property Price Register ...")
        with urllib.request.urlopen(PPR_URL, timeout=300) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        PPR_CSV.write_bytes(z.read(z.namelist()[0]))
    if not CSO_JSON.exists():
        print("downloading CSO price index (HPM09) ...")
        with urllib.request.urlopen(CSO_URL, timeout=120) as r:
            CSO_JSON.write_bytes(r.read())


def load_index() -> pd.DataFrame:
    """CSO Residential Property Price Index as a table: month x region series."""
    d = json.loads(CSO_JSON.read_text())
    dims = d["id"]
    cats = [list(d["dimension"][k]["category"]["index"]) for k in dims]
    idx = pd.MultiIndex.from_product(cats, names=dims)
    s = pd.Series(d["value"], index=idx, dtype="float")
    s = s.xs("HPM09C01", level="STATISTIC")                    # the index level itself
    t = s.unstack(dims[2])
    t.index = pd.PeriodIndex(pd.to_datetime(t.index, format="%Y%m"), freq="M")
    return t


def _read_ppr() -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(PPR_CSV, encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError("could not decode the PPR file")


def locality(address: str, county: str) -> str:
    """Last address part that isn't the county, e.g. '5 Braemor Drive, Churchtown, Co.Dublin' -> 'churchtown'."""
    parts = [p.strip().lower() for p in str(address).split(",") if p.strip()]
    c = county.lower()
    parts = [p for p in parts if not re.match(r"^(co\.?|county)\s*\w*", p) and p != c]
    if len(parts) < 2:
        return ""
    return re.sub(r"[^a-z0-9 ]", "", parts[-1]).strip()


def load_sales() -> tuple[pd.DataFrame, dict]:
    """Clean PPR sales and express every price at the latest index month. Returns (sales, cleaning log)."""
    df = _read_ppr()
    df.columns = ["date", "address", "county", "eircode", "price", "not_full_market",
                  "vat_exclusive", "description", "size_description"]
    log = {"raw_rows": len(df)}

    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    df["price"] = pd.to_numeric(df["price"].str.replace(r"[^\d.]", "", regex=True), errors="coerce")

    # 1. only full-market-price sales
    df = df[df["not_full_market"].str.strip().str.lower() == "no"]
    log["after_full_market_only"] = len(df)

    # 2. bulk sales: several units in one development sold on one date at one price (often the block total).
    #    Same development = same address once the house/apartment number is removed. A duplicated price that
    #    isn't a round number is also treated as bulk; two unrelated round-price sales on one day are kept.
    street = df["address"].str.lower().str.replace(r"^(?:(?:apt|apartment|unit|no|flat)\.?\s*(?:no\.?)?\s*)?\d+\w*[\s,]*", "", regex=True)
    same_dev = df.assign(street=street).duplicated(["date", "price", "county", "street"], keep=False)
    odd_dup = df.duplicated(["date", "price", "county"], keep=False) & (df["price"] % 1000 != 0)
    df = df[~(same_dev | odd_dup)]
    df["street"] = street.loc[df.index].str.strip()
    log["after_bulk_sales_removed"] = len(df)

    # 3. VAT-exclusive (new) homes: add VAT so prices compare like for like
    vat = df["vat_exclusive"].str.strip().str.lower() == "yes"
    df.loc[vat, "price"] *= 1 + VAT_RATE

    # 4. plausible residential price range
    df = df[df["price"].between(MIN_PRICE, MAX_PRICE)].copy()
    log["after_price_range"] = len(df)

    df["new_dwelling"] = df["description"].str.contains("New|Nua", case=False, na=False).astype(int)
    df["vat_exclusive"] = vat.loc[df.index].astype(int)
    df["size_band"] = df["size_description"].fillna("unknown").str.lower()
    df["eircode_area"] = df["eircode"].fillna("").str.upper().str.replace(" ", "").str[:3]
    df["locality"] = [locality(a, c) for a, c in zip(df["address"], df["county"])]
    df["apartment_hint"] = df["address"].str.contains(r"\b(?:apt|apartment|flat|unit|block)\b",
                                                      case=False, regex=True).astype(int)

    # 5. time adjustment: price x (index now / index in sale month), regional series
    index = load_index()
    ref = index.index.max()
    month = df["date"].dt.to_period("M")
    series = df["county"].map(CSO_REGION)
    df = df[series.notna() & month.isin(index.index)].copy()
    month, series = month.loc[df.index], series.loc[df.index]
    sale_idx = index.stack().reindex(list(zip(month, series))).to_numpy()
    now_idx = index.loc[ref].reindex(series).to_numpy()
    df["price_adj"] = df["price"] * now_idx / sale_idx
    df = df[np.isfinite(df["price_adj"])]
    log["final_rows"] = len(df)
    log["index_reference_month"] = str(ref)

    return df.sort_values("date").reset_index(drop=True), log


if __name__ == "__main__":
    download()
