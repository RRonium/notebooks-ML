# ML Pipeline Practice

Goal: run the full pipeline on varied data until it is muscle memory. You write all the code. Each notebook is a scaffold: markdown instructions + empty TODO cells.

## The pipeline checklist (every notebook)

1. **Frame** the problem: target, unit of prediction, metric, baseline to beat.
2. **Acquire** the data and save a raw copy. Never edit the raw copy.
3. **Split first.** Hold out a test set before EDA (random, stratified, or time-based).
4. **EDA** on train only: target distribution, feature types, correlations, missingness.
5. **Clean**: dtypes, duplicates, impossible values, missing data (why is it missing?).
6. **Diagnose**: outliers, high-leverage points, heteroscedasticity, skew, multicollinearity, leakage.
7. **Feature engineering**, written as reusable functions or transformers.
8. **Preprocess inside a `Pipeline`** so CV never sees test-fold statistics.
9. **Baseline**, then **compare models** with cross-validation.
10. **Tune** the best one or two models.
11. **Evaluate once** on the test set. Residuals and error by segment.
12. **Predict / forecast** on new input, and write 5 lines of conclusions.

## Curriculum

| # | Notebook | Data | Type | New skills on top of the checklist |
|---|----------|------|------|------------------------------------|
| 01 | Asset valuation | Ames house prices (OpenML `house_prices`) | Tabular regression | Messy missing data, leverage and Cook's distance, heteroscedasticity and log targets, `ColumnTransformer`, regularized linear models |
| 02 | Credit default | Taiwan credit card default (UCI) | Imbalanced classification | Undocumented category codes, stratified CV, ROC vs PR, threshold choice from a cost matrix, calibration |
| 03 | Trees and leakage | Bank marketing (UCI) | Classification | Closes your ISLR trees gap: decision trees, random forest, gradient boosting. The `duration` column is a textbook leak to find |
| 04 | Volatility forecasting | Daily ETF prices (yfinance or Stooq) | Time series | Prices vs returns, stationarity, lag features without look-ahead, walk-forward validation, beating the naive forecast |
| 05 | Macro forecasting | FRED series (CPI, unemployment) | Time series | Seasonality, differencing, `TimeSeriesSplit`, SARIMA vs gradient boosting on lags, multi-step forecasts |
| 06 | News sentiment | Financial PhraseBank (Hugging Face) | Text classification | Cleaning text, TF-IDF, linear models on sparse data, error analysis |
| 07 | Capstone: fraud | Credit card fraud (Kaggle / OpenML) | Extreme imbalance | Turning the pipeline into a reusable `.py` module, PR-AUC, a one-page write-up for your portfolio |

After 07: PyTorch, starting by re-solving 01 and 02 with a hand-written MLP.

## Rules for yourself

- No LLM for the code in these notebooks. Docs (pandas, sklearn, statsmodels) are fair game.
- Write a one-line *why* in a markdown cell for every decision (dropping a row, choosing a transform).
- Repeat a notebook from blank a week later. If it isn't fluid yet, do it again.
