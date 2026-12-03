# Irish property valuation from public data

An automated valuation model (AVM) for Irish homes, built only from public data: the **Property Price Register** (every residential sale since 2010) and the **CSO Residential Property Price Index**.

It reproduces the *method* of a valuation model I built during my internship at a property-tech company. The data and code here are public, and none of the company's data or code is used. The focus is on doing the unglamorous parts right: cleaning, time adjustment, honest validation, and keeping data leakage out.

![Leakage demonstration](figures/leakage_demo.png)

## Results

Tested on **54,777 sales from the last 12 months** (Aug 2025 – Aug 2026). The model never saw these sales during training.

| | Median error | Within 10% | Within 20% |
|---|---|---|---|
| County median (baseline) | 26.0% | 21.1% | 39.9% |
| Local median of earlier sales (street → locality → Eircode area → county) | 18.2% | 32.1% | 53.2% |
| **Gradient-boosting model** | **17.7%** | **32.4%** | **54.2%** |
| Same model with a leaky area feature ⚠️ | 15.2% | 38.4% | 58.3% |

**Price ranges:** every estimate comes with an 80% range calibrated on a separate period (split conformal prediction). On the test year it covers **81.0%** of sales, which is close to the 80% target.

### Why the public model is less accurate than my internship model (9.6%)

The register records the price, address, date and whether the home is new. It does **not** record bedrooms, floor area or property type, and those are what separate a 1-bed apartment from a 4-bed house on the same street. My internship model got them by matching sales to property listings, which aren't public. With public data alone, location and timing are most of what's left, so ~18% is a realistic result for this information.

## The leakage demonstration

The most useful feature is the **median price of nearby sales**. It's also the easiest one to get wrong.

- **Leak-free (used by the model):** for each sale, take the median of sales in the same street / locality / Eircode area in the **three years before** that sale's date. A valuer would really have this information on the day.
- **Leaky (red bar):** the *same* three-year window, but centred on the sale. It now includes the sale being predicted and sales that happen after it.

Everything else is identical: the model, the split and the other features. The leaky version looks better on every metric, with a median error of 15.2% instead of 17.7% and 6 points more estimates within 10%. **None of that improvement would exist in real use**, because on the day of a valuation the future sales and the sale price aren't known yet. The damage is largest for small areas like a single street, where one sale's own price moves the median a lot.

In my internship model, leakage was suspected, so I tested three possible sources. The extra columns and shared locations made almost no difference; testing on random sales instead of the most recent year did. This repository makes that kind of effect visible and measurable.

## Method

1. **Cleaning** (`src/data.py`): 801,320 raw sales → 711,923.
   - Kept only full-market-price sales.
   - Removed bulk sales (several units in one development, one date, one price, which is often the total for the whole block).
   - Added 13.5% VAT back to VAT-exclusive new homes so that all prices compare like for like.
   - Kept prices between €30k and €3M.
2. **Time adjustment:** each price is converted to September 2026 euros with the CSO regional price index (Dublin, plus the seven regional house-price series, matched by county). The model then predicts a price, not a price trend.
3. **Features** (`src/features.py`):
   - county
   - new vs second-hand, and VAT status
   - whether an Eircode is recorded
   - an apartment hint from the address ("Apt", "Unit", …)
   - the size band where recorded
   - leak-free local medians and sale counts for county, Eircode area, locality and street
4. **Model:** gradient boosting (`HistGradientBoostingRegressor`) on log price.
5. **Validation:** time-based split. Training uses everything up to Feb 2025, calibration Feb–Aug 2025, and the test set is the last 12 months. A random split would let the model learn from sales that happened *after* the ones it is tested on.

![Predicted vs actual](figures/predicted_vs_actual.png)

Accuracy varies by county (see `figures/error_by_county.png`). It's best in the commuter counties with many similar homes (Kildare, Meath, Louth at 12–13%, Dublin at 16%) and weakest in rural counties with few, very different homes (Mayo, Donegal, Leitrim at 29–35%).

## Run it

```bash
pip install -r requirements.txt
python3 src/run.py
```

This downloads both datasets into `data/raw/` (about 100 MB), cleans them, trains the model and writes `results/metrics.json` and the charts in `figures/`. It takes about a minute on a laptop.

## Data sources

- [Property Price Register](https://www.propertypriceregister.ie/), Property Services Regulatory Authority
- [CSO Residential Property Price Index, table HPM09](https://data.cso.ie/table/HPM09), Central Statistics Office

## Copyright

© 2026 Rohan Arya Arasikere Rajesh. All rights reserved. This code is shared so you can read it and check the results. Please don't reuse or redistribute it without permission.
