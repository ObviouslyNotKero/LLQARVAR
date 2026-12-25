# Bank Deposit Outflows: LLQAR with Enough Data

A follow-up to the [VaR backtest](../README.md). LLQAR gives most weight to past cases that look like today, so on one daily price series it can run short of data after a large move. This test moves it to a problem with thousands of similar cases: how much of its deposits a US bank could lose next quarter, given how its deposits changed last quarter.

> **Headline result.** The worst 1% of outflows is U-shaped in past growth. Banks that just shrank fast and banks that just grew fast both face much larger losses than stable ones. On 202,357 bank-quarters from 2016 to 2026, LLQAR's 99% pinball loss is 20.1% below one fixed level and 16.8% below a straight-line quantile regression. A finely cut table of past growth does almost as well, so the finding is the shape more than the algorithm.

![Worst 1% outflow against last quarter's growth](figures/u_shape.png)

## Why it is U-shaped

The chart shows a pattern and does not prove a cause. I looked at the worst 1% of outcomes from 2016 to 2026 at each end:

- **After growth above 10%, some of the money was only passing through.** In 44% of these 109 cases, deposits ended within 10% of where they had been two quarters earlier. A reporting error that was later corrected would look the same in this data.
- **After a fall of more than 10%, some banks were probably closing down.** About half of these cases stopped filing within a year, against 3% of all banks. There are only 22 cases, so this is a hint.

A straight line cannot rise at both ends, which is why it does badly here. This check was added after the main test.

## Results

All figures are for the 99% level on 2016 Q1 to 2026 Q3. The target breach rate is 1%. The last column shows the lowest and highest breach rate across eight groups of past growth.

| Model | Inputs | Pinball loss | Against the fixed level (95% interval) | Breach rate (%) | Range across groups (%) |
|---|---|---:|---:|---:|---:|
| Fixed level | None | 0.1871 | | 0.85 | 0.24 to 8.34 |
| Straight line | Growth | 0.1798 | -3.9% (-5.0 to -2.7) | 0.83 | 0.28 to 13.21 |
| Table of past growth | Growth | 0.1503 | -19.7% (-21.9 to -17.4) | 0.98 | 0.79 to 1.00 |
| **LLQAR** | Growth | 0.1496 | -20.1% (-22.2 to -17.9) | 0.91 | 0.76 to 0.95 |
| Straight line | Growth, volatility, size | 0.1355 | -27.6% (-29.5 to -25.7) | 0.92 | 0.80 to 2.78 |
| **LLQAR** | Growth, volatility | 0.1327 | -29.1% (-31.1 to -27.0) | 0.85 | 0.54 to 1.23 |

Intervals come from 2,000 resamples of whole quarters. LightGBM with all three inputs scored slightly better than any model here, a tie with two-input LLQAR. The [full table](#all-models) lists ten models.

## Where it falls short

- **The local fit adds little.** With growth alone LLQAR is 0.5% better than the table. With volatility added it ties LightGBM.
- **Volatility matters more than growth.** Scaling by each bank's own past volatility beats growth-only LLQAR by about 5%.
- **The extremes carry the gain.** For banks that moved by less than 10%, LLQAR is only 2.7% better than a fixed level set from those banks alone. That check was added after the main test.
- **It did not see 2023 coming.** First Republic lost 40.8% of its deposits in 2023 Q1. The two-input LLQAR put its worst case at 9.9%.
- **Failed banks are missing.** All 36 banks that failed in the test period filed no report for that quarter. Counting the 28 that meet the sample rules as total losses leaves the ranking unchanged.
- **It is slightly too cautious.** The Kupiec and Christoffersen tests reject both LLQAR versions because a sample this large detects a breach rate of 0.91% or 0.85% against 1%.
- **This is not a test of the liquidity coverage rule.** That rule covers a 30-day stress by deposit type. This test covers total deposits over a quarter.

## All models

Same test and columns as the results table above. `results.csv` has every model, level and subset.

| Model | Inputs | Pinball loss | Against the fixed level (95% interval) | Breach rate (%) | Range across groups (%) |
|---|---|---:|---:|---:|---:|
| Fixed level | None | 0.1871 | | 0.85 | 0.24 to 8.34 |
| Straight line | Growth | 0.1798 | -3.9% (-5.0 to -2.7) | 0.83 | 0.28 to 13.21 |
| V-shaped line | Growth | 0.1581 | -15.5% (-17.6 to -13.1) | 0.93 | 0.34 to 3.33 |
| Table of past growth | Growth | 0.1503 | -19.7% (-21.9 to -17.4) | 0.98 | 0.79 to 1.00 |
| LightGBM | Growth | 0.1517 | -19.0% (-21.2 to -16.6) | 0.93 | 0.76 to 0.95 |
| **LLQAR** | Growth | 0.1496 | -20.1% (-22.2 to -17.9) | 0.91 | 0.76 to 0.95 |
| Volatility scaling | Volatility | 0.1425 | -23.9% (-26.7 to -21.0) | 0.92 | 0.56 to 1.64 |
| Straight line | Growth, volatility, size | 0.1355 | -27.6% (-29.5 to -25.7) | 0.92 | 0.80 to 2.78 |
| LightGBM | Growth, volatility, size | 0.1324 | -29.3% (-31.3 to -27.1) | 1.00 | 0.68 to 1.37 |
| **LLQAR** | Growth, volatility | 0.1327 | -29.1% (-31.1 to -27.0) | 0.85 | 0.54 to 1.23 |

## Data and method

- **Source:** the free [FDIC API](https://api.fdic.gov/banks/docs/), every quarter from 1992 Q4 to 2026 Q3.
- **Target:** the percentage of total deposits lost over the next quarter.
- **Cleaning:** quarters with a merger, branch sale, charter change or failure deal are removed, because they move deposits without a customer leaving.
- **Sample:** banks with at least $25m of deposits and enough history to measure volatility.
- **Split:** settings were chosen on 1996 to 2015. Each test year uses a model refitted on earlier quarters only.
- **LLQAR here:** the same local linear quantile fit as the VaR project, pooled across banks and without the time-lag weight. The window widens until at least 1,000 cases carry weight.

`plan.md` holds the models, settings and win rules fixed before the 2016 to 2026 results were scored. It gives 47 settings tried per sample, but the correct count is 46.

## Reproducing the results

Tested on Python 3.13. The run takes about 30 minutes on two cores after the download.

```bash
cd deposits
pip install -r requirements.txt
mkdir raw

python download.py q
python download.py h
python download.py f

python run.py panel
python run.py tune 0
python run.py tune 1000000
python run.py test 0
python run.py test 1000000
python run.py score
python run.py context
python tests.py
python make_figure.py
```

`tune` and `test` stop after about four minutes and save their progress. Repeat each one until it prints `left 0`. The FDIC revises old filings, so a fresh download can move the numbers slightly.

## Live forecast for 2026 Q4

`forecasts/2026Q4.csv` holds the 99% outflow level for 4,033 banks, one row per FDIC certificate number and one column per model. It was made on 25 December 2026 from filings up to 30 September, before the quarter had ended and before any bank had reported on it. The models and settings are the ones tested above and nothing was retuned.

Scoring rules, fixed before the outcome exists:

- **Growth-only LLQAR** should have a lower pinball loss than the fixed level and the straight line.
- **Two-input LLQAR** should have a lower pinball loss than the fixed level and the three-input line.
- **Breach rates** for both should fall between 0.5% and 2%.
- Banks with a merger, branch sale or other deal in the quarter are left out. Banks that file no report are counted and stated.
- The result goes here whichever way it falls.

One quarter is a small test. Growth-only LLQAR beat the fixed level in 42 of the 43 quarters already scored, so a win there is expected. Two-input LLQAR beat the three-input line in only 31 of 43. Its breach rate was inside 0.5% to 2% in 31 of 43 and the growth-only version's was in 36 of 43, so either could miss that rule by chance.

To score it once the FDIC has published the quarter:

```bash
rm raw/his_2026.parquet
python download.py q 2026Q4
python download.py h 2027
python forecast.py score 2026Q4
```

## Related work

- Gelman, M., & MacKinlay, A. (2023). [*Dynamic Deposits: The Role of Inflows on Future Outflows*](https://www.communitybanking.org/-/media/files/communitybanking/2023/dynamic-deposits-the-role-of-inflows-on-future-outflows.pdf?sc_lang=en). Links past inflows to later outflows on average.
- European Central Bank. [Working Paper 3092](https://www.ecb.europa.eu/pub/pdf/scpwps/ecb.wp3092~84ac652507.en.pdf). Fits straight-line quantile regressions to deposit growth using digital use, size and profit.
- Ma, H. (2026). [*Public Measurement of Bank Deposit Betas and Deposit Runoff Risk*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6859298). Uses the same filings to link average deposit growth to interest rates.
