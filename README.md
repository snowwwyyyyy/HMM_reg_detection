# FX Regime Detection using Hidden Markov Models

Unsupervised market regime detection on EURUSD using Hidden Markov Models.
Identifies calm vs turbulent regimes purely from return data — no labeled data required.

## Results

| | Regime 0 (Calm) | Regime 1 (Turbulent) |
|---|---|---|
| Days | 3107 (85%) | 538 (15%) |
| Mean Return | -0.000047 | -0.000219 |
| Daily Volatility | 0.46% | 0.90% |

The model correctly identified every major FX stress period:
- **2010-2012** — European Sovereign Debt Crisis
- **2015-2016** — China crash, Brexit, ECB negative rates  
- **2020** — COVID crash
- **2023** — Banking crisis (SVB)

## Methodology
- EURUSD daily data 2010-2024 via yfinance
- Log returns computed from Close price
- 2-state Gaussian HMM fitted via hmmlearn
- Hidden states decoded using Viterbi algorithm

## How to Run
```bash
pip install -r requirements.txt
```
Open `hmm_regime_detection.ipynb` and run all cells.

## Stack
`yfinance` `hmmlearn` `pandas` `numpy` `matplotlib`

## Next Steps
- [ ] Extend to 3 regimes
- [ ] Use regime as feature in ML alpha model
- [ ] Build regime-switching trading strategy
