# Regime Detection in Indian Financial Markets using Deep Learning

A multi-source, multi-horizon research pipeline for analysing market regimes, volatility, return behaviour, and downside/upside risk across major Indian equity indices.

**Research scope:** NIFTY 50, NIFTYNEXT 50, and BANK NIFTY  
**Primary workflow:** Data acquisition → cleaning and exploratory analysis → feature engineering → model development → evaluation and statistical analysis → explainability  
**Implementation environment:** Jupyter notebooks / Google Colab with Google Drive-backed storage

---

## Overview

This project investigates how market, macroeconomic, geopolitical-risk, and news-related information can be combined to study changing financial-market conditions. The implementation is organised as a sequence of research phases, with separate workflows for data preparation, feature construction, model training, model comparison, robustness analysis, and explainability.

The modelling experiments cover multiple prediction horizons:

- 1 trading day
- 3 trading days
- 5 trading days
- 10 trading days
- 21 trading days

The repository contains notebooks, persisted model objects, prediction files, feature-attribution outputs, publication-oriented tables, and plots.

## Research objectives

1. Study market behaviour across NIFTY50, NIFTYNEXT50, and BANKNIFTY.
2. Build a structured data pipeline for market and contextual information.
3. Construct technical, statistical, candle, volatility, and external-information features.
4. Evaluate classification and regression tasks across multiple forecast horizons.
5. Compare statistical baselines, conventional machine-learning models, deep-learning models, and ensemble approaches.
6. Examine feature contributions and information-domain importance using Mutual Information and SHAP-based artefacts.
7. Aggregate model results and conduct robustness, ablation, sensitivity, and statistical analyses.

## Markets and prediction tasks

### Instruments

| Symbol |
|---|
| `NIFTY50` |
| `NIFTYNEXT50` |
| `BANKNIFTY` |

### Target families represented in the experiment artefacts

| Target / experiment identifier | Purpose |
|---|---|
| `L1_1_DIR` | Binary direction classification |
| `L1_1_TRI` | Ternary direction classification |
| `L1_2_MAXDRAW` | Maximum drawdown / downside-risk modelling |
| `L1_2_RVOL` | Realised-volatility modelling |
| `L1_3_PCT` | Percentage-return modelling |
| `L1_3_RET` | Return modelling |
| `L1_3_UPSIDE` | Upside-return modelling |

The exact target construction, thresholds, and evaluation metric definitions should be taken from the corresponding Phase 03 and Phase 05 notebook configuration cells. They are deliberately not inferred from the abbreviated folder names.

## Methodology and research workflow

The notebooks are organised into the following phases. Notebook names and headings below are based on the uploaded repository inventory and notebook inspection.

### Phase 01 — Data collection

**Main notebooks**
- `Phase01A_Index_Data_Setup.ipynb`
- `Phase01B_GPR_News_Sentiment_v7.ipynb`

The index-data workflow covers daily market-data acquisition, Kite authentication, missing daily-bar gap filling, one-minute data acquisition, and collection logging for the three indices.

The contextual-data workflow includes:
- Geopolitical Risk (GPR) index collection
- Climate-policy uncertainty data
- Financial-news RSS ingestion
- Yahoo Finance news
- GDELT 2.0 document API data
- GDELT 1.0 historical data
- Alpha Vantage news sentiment
- Historical news and sentiment processing
- Regime-event data

The notebooks use external services and APIs. Availability, credentials, rate limits, and source-specific coverage may affect reproducibility.

### Phase 02 — Data cleaning, EDA, and market structure

**Main notebooks**
- `Phase02A_Index_EDA_Cleaning_v2.ipynb`
- `Phase02B_GPR_EDA_Cleaning_v7.ipynb`

The market-data notebook includes:
- OHLC consistency enforcement
- Gap detection and daily-data handling
- Outlier winsorisation
- Intraday resampling from one-minute data to 5, 15, 30, and 60-minute intervals
- Stationarity tests and stylised-fact analysis
- Log-price, return, rolling-volatility, and volume analysis
- Volatility clustering
- Heavy-tail checks using Q-Q plots
- Volatility-quantile regime segmentation

The contextual-data notebook includes data inventory and coverage analysis, cleaning, derived-feature engineering, GPR analysis, historical threat/act sub-components, news-corpus analysis, and source-coverage audits.

### Phase 03 — Feature engineering

**Main notebooks**
- `Phase03_Feature_Engineering_v13.ipynb`
- `Phase03_Feature_Engg_EDA_TrainSet.ipynb`

The feature-engineering workflow loads daily OHLCV data and lagged external monthly features, then constructs daily features. The inspected notebook sections include:
- Raw price and return features
- Candle-body and microstructure features
- Momentum indicators
- Trend indicators
- Additional feature families and target construction documented in the notebooks

- Data overview
- Target-variable exploration
- Feature-category overview
- Distribution analysis by feature family
- Feature-to-target correlation ranking
- Augmented Dickey–Fuller stationarity checks
- Regime-conditional comparisons
- Redundancy and multicollinearity analysis
- Hypothesis testing

### Phase 05 — Model development and leaderboard aggregation

**Main notebooks**
- `Code/Final Code Book/{INDEX}/Phase05_Unified_L1_{HORIZON}.ipynb`
- `Code/Final Code Book/{INDEX}/Phase05_Unified_L2_{HORIZON}.ipynb`
- `Code/Final Code Book/{INDEX}/Phase05_Unified_L3_{HORIZON}.ipynb`
- `Phase05_Leaderboard_Aggregation_Publication_v8.ipynb`
- `Phase05_Leaderboard_Aggregation_Publication_v9.ipynb`

The unified model notebooks are organised by index, layer, and horizon. The inspected notebook sections describe:
- Configuration and feature-selection settings
- Domain and pattern feature-name taxonomy
- Loading Phase 03 matrices
- Train-only feature selection
- Shared classification and regression evaluation helpers
- Reusable model-factory functions
- Model-roster checks and methodological-hardening notes
- Horizon-specific model runs

The saved model inventory includes examples from the following model families:

- Statistical and persistence baselines: Naive, Persistence, Rolling Historical, Rolling Mean, Zero Return
- Classical machine learning: Logistic / Linear Logistic, Gaussian Naive Bayes, KNN, SVM, Random Forest, Gradient Boosting
- Boosting libraries: XGBoost, CatBoost, LightGBM
- Deep learning: LSTM, Bidirectional LSTM, Attention LSTM, GRU, MLP
- Volatility models: GARCH(1,1), EWMA volatility, HAR-RV, Historical Volatility
- Hybrid and ensemble approaches: Attention-LSTM + XGBoost, Voting Ensemble, Stacking Ensemble, Multi-Paradigm Meta-Stacker

Model availability varies by target family and horizon. The saved model files are experimental artefacts; their presence alone should not be interpreted as evidence that a model is the best-performing model.

The leaderboard notebooks aggregate saved experiment results, handle duplicate and degenerate rows, perform data-quality checks, create split-specific leaderboards, and prepare publication-style descriptive tables. The v9 notebook is labelled as publication essentials with an FT50 / ABDC-oriented focus.

### Phase 06 — Robustness, ablation, statistics, and charts

**Main notebooks**
- `Phase06_FINAL_Publication_Statistics_and_Charts.ipynb`
- `Phase06_Unified_Model_Metrics.ipynb`

The final publication-statistics notebook includes:
- Full experiment-grid artefact completeness audit
- Information-set ablation
- Regime-feature ablation
- Feature-count sensitivity
- Feature-selection stability across horizons and symbols
- Regime-Z threshold sensitivity
- Bootstrap, McNemar, and Diebold–Mariano tests
- Holm multiple-testing correction
- Conditional performance and walk-forward stability
- Economic-value diagnostics
- Task-aware leaderboard aggregation

The metrics notebook provides an additional workflow for loading and checking model metric artefacts.

### Phase 07 — Explainability and information dynamics

**Main notebook**
- `Phase07_FINAL_Explainability_Information_Dynamics.ipynb`

The inspected sections cover:
- Loading and auditing persisted feature-attribution files
- Harmonising feature domains and information buckets
- Feature-level and domain-level attribution tables
- Publication figures

The artefact folders contain train/test feature-importance and SHAP-related outputs, domain-level contribution tables, cross-index comparisons, and publication-ready plots/tables.

---

## Repository structure

The Google Drive audit shows a large artefact-oriented project. The following is a **logical overview** of the observed structure; it is not intended to reproduce every one of the thousands of individual output files.

```text
Regime_Detection_Swagato_M25AI2107/
│
├── Code/
│   ├── Phase01A_Index_Data_Setup.ipynb
│   ├── Phase01B_GPR_News_Sentiment_v7.ipynb
│   ├── Phase02A_Index_EDA_Cleaning_v2.ipynb
│   ├── Phase02B_GPR_EDA_Cleaning_v7.ipynb
│   ├── Phase03_Feature_Engg_EDA_TrainSet.ipynb
│   ├── Phase03_Feature_Engineering_v12.ipynb
│   ├── Phase03_Feature_Engineering_v13.ipynb
│   └── Final Code Book/
│       ├── BANKNIFTY/
│       ├── NIFTY50/
│       ├── NIFTYNEXT50/
│       ├── Phase01–Phase07 notebooks
│       └── Phase05 unified L1/L2/L3 horizon notebooks
│
├── Artifacts/
│   ├── feature_importance/
│   │   ├── BANKNIFTY/
│   │   ├── NIFTY50/
│   │   ├── NIFTYNEXT50/
│   │   ├── feature_importance_aggregated_publication_v2/
│   │   └── publication_essentials_train_test/
│   ├── l1_predictions/
│   │   ├── BANKNIFTY/
│   │   ├── NIFTY50/
│   │   └── NIFTYNEXT50/
│   └── models/
│       ├── BANKNIFTY/
│       ├── NIFTY50/
│       └── NIFTYNEXT50/
│
├── Data/                         # Input and processed datasets (where present)
├── Documents/                    # Research and project documentation (where present)
├── Outputs/                      # Analysis outputs and reports (where present)
├── Models/                       # Model storage (where present)
└── README.md
```

### Important artefact conventions

- `Artifacts/models/{INDEX}/{TARGET}/h{HORIZON}/` stores fitted model objects, commonly in `.joblib` format.
- `Artifacts/l1_predictions/{INDEX}/h{HORIZON}/` stores combined Layer 1 predictions and separate predicted direction/regime outputs.
- `Artifacts/feature_importance/{INDEX}/{TARGET}/h{HORIZON}/` stores train/test Mutual Information and SHAP-related feature-importance files.
- Aggregated feature-importance directories contain cross-index and train/test comparison tables, publication-oriented CSV/TeX tables, and plots.

The full directory listing is available in the separately generated `directory_tree.md` audit output.

## Evaluation and interpretation

The project contains separate classification and regression tasks, so metrics must be interpreted in a task-aware manner.

The Phase 05 leaderboard and Phase 06 analysis notebooks implement or reference:
- Split-specific leaderboard construction
- Validation-based model ranking and test-set evaluation
- Bootstrap-based inference
- McNemar tests
- Diebold–Mariano tests
- Holm correction for multiple comparisons
- Walk-forward and conditional-performance analysis
- Ablation and sensitivity analyses

**No headline performance values are included in this README yet.** The supplied directory tree and notebook inventory identify the evaluation workflows and saved result artefacts, but do not provide a verified final metric table. Add final test metrics only after checking the final report and the relevant publication leaderboard outputs.

## Explainability outputs

The feature-importance artefacts include:
- Mutual Information and SHAP outputs by index, target, horizon, and train/test split
- Feature-level importance summaries
- Domain-level SHAP contribution and share tables
- Cross-index domain comparisons
- Train/test attribution stability tables
- Publication-ready figures in PNG, PDF, and TIFF formats
- CSV and LaTeX tables for reporting

These outputs are intended to support analysis of which feature groups and information domains contribute to model predictions. Attribution values describe model behaviour and should not be interpreted as causal effects.

## Running the project

The inspected notebooks use Google Drive mounting and configurable Drive paths. They are therefore best treated as a Google Colab / Google Drive workflow unless the paths and environment setup are adapted for local execution.

### 1. Open the notebooks

Open the relevant notebook in Google Colab or Jupyter. For the Drive-based workflow, mount Google Drive when prompted.

### 2. Configure paths and credentials

Review each notebook's configuration section before running it. Depending on the phase, the workflow may require:
- A Google Drive project directory
- Market-data access and, for the Kite workflow, valid Kite Connect credentials
- API credentials for external data providers used by the relevant collection notebook
- Internet access for data downloads and package installation

Do not commit API keys, access tokens, private credentials, or personal data to the repository.

### 3. Follow the research phases

For a fresh end-to-end run, use the phase sequence:

1. Phase 01 — collect market and contextual data.
2. Phase 02 — clean data and perform EDA.
3. Phase 03 — engineer features and targets.
4. Phase 04 — analyse the training set and feature behaviour.
5. Phase 05 — train models and aggregate leaderboards.
6. Phase 06 — run robustness, ablation, and statistical analyses.
7. Phase 07 — generate explainability artefacts.

Some notebooks consume outputs created by earlier phases. Check the input/output paths and configuration cells before execution. The Phase 05 model notebooks are further divided by index, layer, and forecast horizon.

### 4. Install dependencies

The notebook setup cells install or import their own dependencies. The inspected notebooks use packages and tools including:

- `numpy`, `pandas`, `scipy`
- `scikit-learn`, `statsmodels`
- `matplotlib`, `seaborn`
- `ta`
- `xgboost`, `catboost`, `lightgbm`
- `torch`, `transformers`
- `shap`
- `arch`
- `yfinance`, `kiteconnect`
- `requests`, `feedparser`, `beautifulsoup4`, `gdeltdoc`, `fredapi`
- `joblib`, `nbformat`

This is an indicative package list derived from notebook imports, not a pinned, tested environment specification. Install the versions required by the individual notebook setup cells. A consolidated, version-pinned `requirements.txt` should be maintained separately for reproducible local execution.

## Data, access, and reproducibility notes

- The audit was run against a Google Drive folder named `Regime_Detection_Swagato_M25AI2107`.
- The scanned Drive directory contained 8,015 files at the time of audit.
- The Drive folder was not a Git checkout during the audit; Git-tracked status could therefore not be determined from the uploaded notebook output.
- The complete Drive data and artefacts are not necessarily present in the public GitHub repository.
- Large raw datasets, trained models, and generated artefacts may need to be stored outside GitHub or made available through a separate controlled storage location.
- External data providers may change API behaviour, historical coverage, rate limits, and access conditions.
- To reproduce an experiment, record the notebook version, configuration, data snapshot, feature set, target definition, horizon, split dates, random seed, and package versions.

## Limitations

- This is a research and decision-support project, not an automated trading system.
- Model performance may vary across indices, targets, horizons, and market conditions.
- Results depend on the quality, availability, and temporal alignment of input data.
- Attribution methods explain model associations, not causal relationships.
- No performance guarantee or investment recommendation is made.

## Citation and academic use

If you use or extend this work, cite the associated M.Tech project report and the relevant data providers and methodological references. Add the final report citation details here once the report's title page and bibliographic information have been finalised.

## Disclaimer

This repository is intended for academic research and experimentation. It does not constitute financial advice, a recommendation to buy or sell securities, or a promise of future returns. All investment decisions require independent research and risk assessment.
