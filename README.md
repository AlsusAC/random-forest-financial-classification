# Random Forest Financial Classification (Train vs Forward Test)

This project builds a **binary classifier (Random Forest)** to predict next-day direction (**Target_Direccion**) using technical indicators, and evaluates the result in a **strict temporal split**:

- **Train (In-Sample):** 2010–2017  
- **Forward Test (Out-of-Sample):** 2018–2019  

Beyond classification metrics, the notebook also maps predictions into a simple long/short system and compares its **equity curve vs Buy & Hold**.

---

## 1) Objective

- Train a Random Forest classifier on engineered technical indicators.
- Control model complexity (feature selection + max depth).
- Validate generalization using a **forward test** (no leakage).
- Interpret both:
  - **Statistical performance** (accuracy + confusion matrix)
  - **Economic performance** (equity curve vs Buy & Hold)

---

## 2) Dataset

- Rows: ~2,489  
- Features: ~495 technical-indicator features (multi-period)
- Period: 2010-05-25 to 2019-12-30  
- Targets:
  - `Target_Direccion` (0/1)
  - `Target_Return` (daily return)

---

## 3) Methodology (High-Level)

1. **Temporal split** (Train / Forward)
2. **Feature selection** using Random Forest feature importances (TRAIN only)
3. Random Forest training with:
   - `n_estimators = 200`
   - `max_depth = 3`
   - `max_features = "sqrt"`
   - `random_state = 42`
4. Probability outputs + **thresholding** (`UMBRAL = 0.50`)
5. Classification diagnostics:
   - Accuracy, precision, recall, F1
   - Confusion matrices
6. Trading mapping:
   - Pred 1 → +1 (long)
   - Pred 0 → -1 (short)
7. Equity curve:
   - RF strategy vs Buy & Hold
   - Continuous train → forward equity

---

## 4) Key Results (Snapshot)

- **Accuracy**
  - Train: ~0.60
  - Forward: ~0.52
  - Gap: ~0.08 (moderate overfitting / regime shift effect)

- **Equity**
  - Train: strong compounding
  - Forward: positive return and outperformance vs Buy & Hold in this sample

> Note: In financial ML, strong in-sample results do not guarantee stable out-of-sample performance due to **non-stationarity** and low signal-to-noise ratio. This project emphasizes correct temporal validation and critical interpretation.

---

## 5) Limitations

- No explicit transaction costs / slippage.
- Threshold optimized on TRAIN candidates only (risk of sensitivity).
- Results may vary under different market regimes.

---

## 6) Possible Improvements

- Walk-forward / rolling validation across multiple time blocks
- Include realistic costs and position sizing
- Threshold selection using financial objectives (e.g., Sharpe)
- Feature stability checks across subperiods

---

## 7) How to run

Open the notebook:

`notebook/Ejercicio_RF_Estudiantes.ipynb`

Recommended environment:
- Python 3.10+
- scikit-learn, pandas, numpy, matplotlib

---

## Equity Curve (example)

![Equity Curve](assets/equity_curve.png)