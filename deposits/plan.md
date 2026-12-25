# Plan: next quarter's deposit outflow given this quarter's change

Written 24 December 2026, before any outcome after 2015 Q4 was tabulated. Section 8 (tuned settings) is filled in from training years only and the file is then frozen.

## 1. Hypothesis
The worst 1% of next quarter's outflow is U-shaped in this quarter's deposit growth. A fixed run-off level is flat and linear quantile regression is a straight line, so both must fail at one end or both. LLQAR (local linear quantile fit of next outflow on the last change) can bend. With about 600,000 bank-quarters it is not starved.

## 2. Data
- FDIC financials API, every quarter 1992 Q4 to 2026 Q3 (136 files), FDIC history API 1992 to 2026 (430,801 events), FDIC failures list.
- Growth g = 100 x (total deposits this quarter / last quarter - 1). Target y = minus next quarter's growth, so y above 0 is an outflow in percent. Inflows above 100% count as 100%.
- Cleaning: a bank-quarter is dropped if either the state quarter or the target quarter holds a merger, absorption, consolidation, assisted deal, failure resolution, branch purchase, branch acquired, branch sale, liquidation, interim reorganisation, new charter, change of charter, class, organisation type or insurance status. Both sides of each deal are flagged. Events within 7 days of a quarter end flag both quarters.
- Target quarters start in 1996 Q1 because the history names the seller in branch deals only from mid 1995.
- Main sample: total deposits of at least $25m in the state quarter and at least 4 clean quarters out of the last 8 to measure volatility. Chosen on training data to stop near-empty charters setting the tail.

## 3. States
- s1 = asinh(g/2): straight for small changes and logarithmic for large ones.
- vol = root mean square of clean growth over the last 8 quarters including the current one, growth clipped at 50 either way, floor 0.5.
- size = log total assets.

## 4. Split
Train: target quarters 1996 Q1 to 2015 Q4. Tuning: five folds of four whole years, fit on the other sixteen. Test: 2016 Q1 to 2026 Q3, 43 quarters, opened once. Each test year is predicted by a model refitted on all earlier target quarters.

## 5. Models
One-state tier (last change only)
- FIXED (institutional): pooled historical quantile, the best a fixed run-off table can do.
- LQR1 (institutional): linear quantile regression on last change.
- ABS1, QUAD1 (simple): the line plus an absolute value or a squared term.
- BIN1 (simple): empirical quantile within equal-count bins of last change.
- LGB1 (ML): LightGBM quantile.
- LLQAR1: local linear, one state.
Several-state tier
- LQR3 (institutional): linear quantile regression on last change, volatility and size. The ECB paper regresses on digital use, log assets and profit change, not on last quarter's change, so this is its linear method with our states.
- ABS3 (simple): LQR3 plus the absolute value term.
- VOLSC (simple): pooled quantile of outflow / volatility, times volatility.
- BIN2 (simple): empirical quantile in cells of last change by volatility.
- LGB3 (ML): LightGBM on the three states.
- LLQAR2: local linear on last change plus one more state, volatility or size, picked in tuning.
Tuning grids: linear models choose how growth enters (clipped at 1% tails, clipped at 2.5% tails or asinh). BIN1 10 to 320 bins. BIN2 10x5 to 40x20 cells. LightGBM 7, 15 or 31 leaves with 100 trees at rate 0.1 and at least 500 rows a leaf. LLQAR bandwidth 0.1, 0.2, 0.35 or 0.6 standard deviations of each state, widened until the kernel weights in the window sum to 1,000.
Tuning score: mean over folds of pinball at 99%. One setting is then used at every level.
Levels 90, 95, 99 and 99.5%. Quantiles are sorted across levels for every model.

## 6. Scoring
- Pinball, breach rate, Kupiec, Christoffersen on pairs of consecutive quarters within a bank, breach by eight buckets of last change (edges -10, -5, -2, 0, 2, 5, 10).
- 95% intervals from 2,000 resamples of whole quarters. A second set resamples whole banks.
- Subsets: 2020, 2023, 2023 Q1. Banks above $1bn and $10bn, once with the pooled models and once with models trained only on banks above $1bn.
- Context: share of bank-quarters losing more than 3% and 10%. The rule is a 30-day stress rate for retail deposits, so it is not like for like.
- Banks that fail in the target quarter have no next report. They are counted and a sensitivity gives each a 100% outflow.

## 7. Win conditions, at 99%, main sample
- Beats the institution: pinball below FIXED and below the linear model of its tier with both quarter-resampled intervals below zero, all eight buckets between 0.5% and 2% breaches, while each institutional tool has at least one bucket outside.
- Local adds something: beats every simple and ML model of its tier by at least 1% with the interval below zero. LLQAR1 is also shown against VOLSC and LLQAR2 against BIN1 and ABS1 for information.
- Anything else is a tie or a loss.

## 8. Tuned settings
Chosen on 1996 to 2015 only, by mean 99% pinball over the five folds.

| Model | All banks | Banks above $1bn | Fold score against FIXED, all / above $1bn |
|---|---|---|---|
| LQR1 | clip 1% | clip 1% | -3.3% / -3.9% |
| ABS1 | clip 1% | clip 1% | -16.2% / -29.2% |
| QUAD1 | asinh | asinh | -19.8% / -31.0% |
| BIN1 | 320 bins | 160 bins | -21.4% / -28.5% |
| LGB1 | 7 leaves | 7 leaves | -20.6% / -28.7% |
| LLQAR1 | 0.1 sd | 0.35 sd | -21.7% / -31.0% |
| LQR3 | clip 1% | asinh | -27.3% / -44.5% |
| ABS3 | clip 1% | clip 1% | -28.1% / -44.9% |
| VOLSC | none | none | -23.9% / -44.3% |
| BIN2 | 40x20 | 20x10 | -27.7% / -39.5% |
| LGB3 | 7 leaves | 7 leaves | -30.8% / -44.8% |
| LLQAR2 | volatility, 0.35 sd | volatility, 0.6 sd | -30.2% / -44.5% |

Fits tried in tuning: 47 settings per sample. The local grids were made finer once before freezing, after a synthetic test showed 1% bias from interpolation. Training years already hint that volatility does most of the work, so LLQAR2 is expected to tie LGB3 and ABS3 and not to beat them by much.

U-shape before and after cleaning, training years, 99% outflow by last change (below -10, -10 to -5, -5 to -2, -2 to 0, 0 to 2, 2 to 5, 5 to 10, above 10): raw 62.8, 14.3, 9.9, 8.4, 8.0, 8.8, 11.5, 30.6. Clean 61.6, 13.9, 9.6, 8.1, 7.8, 8.7, 11.4, 31.5. It survives, so the test goes ahead.
