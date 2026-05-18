# TFT-GNN Hybrid Stock Market Prediction

> Reproducing *Lynch et al. (2025) — AppliedMath 5, 176*  
> Course project for **DS-5006 Deep Learning** · FAST-NUCES

---

## Overview

This project implements a simplified but structurally faithful version of the **Temporal Fusion Transformer + Graph Neural Network (TFT-GNN)** hybrid for daily stock return prediction. The core idea: most forecasting models treat stocks in isolation — this one doesn't. A Graph Attention Network (GAT) captures cross-asset relationships (sector links, correlation structure, macro co-exposure) and fuses them with a TFT's temporal embeddings to improve prediction.

**Paper:** Lynch, S.T.; Derakhshan, P.; Lynch, S. *A Novel Hybrid TFT-GNN Model for Stock Market Prediction.* AppliedMath 2025, 5, 176. [DOI](https://doi.org/10.3390/appliedmath5040176)

---

## Architecture

```
Stock Time Series (30 × 27 features)        Stock Graph (15 × 15)
           │                                        │
  ┌────────▼──────────────┐            ┌────────────▼────────┐
  │  Variable Selection   │            │  Graph Attention Net │
  │  Network (VSN/GRN)    │            │  2-layer GAT         │
  │  LSTM Encoder (×2)    │            └────────────┬────────┘
  │  Multi-Head Attention │                         │
  └────────────┬──────────┘                         │
               │  TFT embedding (H=64)   GAT embedding (H=64)
               └──────────────────┬──────────────────┘
                            ┌─────▼──────┐
                            │ Fusion MLP  │
                            └─────┬──────┘
                                  ▼
                        Predicted next-day log-return
```

---

## Results

### Predictive Accuracy (Test: 2023–2024, 15 stocks)

| Model    | RMSE    | MAE     | Dir. Accuracy |
|----------|---------|---------|---------------|
| TFT-GNN  | 0.01860 | 0.01239 | **49.9%**     |
| TFT-only | 0.01889 | 0.01279 | 48.2%         |

### Long-Short Backtest (Long top-3 / Short bottom-3 daily)

| Strategy    | Ann. Return | Sharpe | Max Drawdown |
|-------------|-------------|--------|--------------|
| TFT-GNN L/S | 44.7%       | 1.21   | −27.2%       |
| TFT-only L/S| 65.6%       | 1.95   | −13.3%       |
| AAPL B&H    | 39.9%       | 1.45   | −17.2%       |

---

## Quickstart

Open directly in Google Colab — no setup needed beyond a T4 GPU runtime.

```
Runtime → Change runtime type → T4 GPU → Run All
```

All dependencies are installed in the first cell (`yfinance`, `scikit-learn`; PyTorch is pre-installed on Colab).

---

## Repository Structure

```
├── TFT_GNN_Stock_Prediction.ipynb   # Full Colab notebook (run end-to-end)
├── ProjectPaper.pdf           #short paper
└── README.md
```

---

## Key Design Choices

| Component | This Implementation |
|-----------|-------------------|
| Data | 15 U.S. equities, 2015–2024, via `yfinance` |
| Features | 27 features: OHLCV, returns, MA, RSI, MACD, volatility, candlestick |
| Graph | Pearson correlation threshold (τ = 0.35) → symmetric normalised adjacency |
| TFT | VSN → 2-layer LSTM → 4-head self-attention → GRN + LayerNorm |
| GAT | 2-layer, 4-head Graph Attention Network (Veličković et al. 2018) |
| Fusion | `cat(TFT_emb, GAT_emb)` → 3-layer MLP |
| Training | AdamW + cosine LR decay + early stopping (patience=12) |

---

## References

- Lynch et al. (2025) — *AppliedMath* 5, 176
- Lim et al. (2021) — *Temporal Fusion Transformers* — Int. J. Forecast.
- Veličković et al. (2018) — *Graph Attention Networks* — ICLR
- Vaswani et al. (2017) — *Attention Is All You Need* — NeurIPS
