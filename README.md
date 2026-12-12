# Regime Detection in Indian Financial Markets using Deep Learning

| Project detail | Information |
|---|---|
| Researcher | Swagato Bag |
| Supervisor | Professor Souryabrata Mohapatra |
| Report | *Multi-Signal Deep Learning for Market Regime Detection and Risk-Aware Forecasting in Emerging Markets* |
| Report date | 2025-2026 |
| Market universe | NIFTY50, BANKNIFTY, NIFTYNEXT50 |
| Forecast horizons | 1, 3, 5, 10 and 21 trading days |

---

## 1. Start here — guide to navigating the project

This README is organised as a navigation guide for reviewing the research implementation and its supporting artefacts. The project is divided into research phases, data domains, model layers, and output categories.

## 2. Project overview

Financial markets exhibit changing return distributions, volatility, and information environments across market states and forecasting horizons. This project develops a multi-signal, multi-horizon framework to study the out-of-sample predictability of market states, risk and returns in the Indian equity market.

The framework combines conventional market information with macroeconomic, geopolitical, news-sentiment, intraday and sustainability-related information. It evaluates whether the predictive contribution of these information sources changes across forecasting targets, horizons, market regimes and equity-market segments.

### Research objectives

1. Examine regime and directional predictability in Indian equity-market indices.
2. Integrate market-derived and heterogeneous external information in a unified feature space.
3. Forecast future volatility, downside risk, return magnitude and upside potential.
4. Compare statistical, machine-learning, deep-learning and hybrid model families.
5. Evaluate whether information sets and explicit regime information provide incremental predictive value.
6. Study how feature and information-domain contributions change across horizons and market segments using SHAP.

### Research questions

- **RQ1:** To what extent can market regimes and directional states be predicted out of sample?
- **RQ2:** Does heterogeneous information add predictive power beyond market information?
- **RQ3:** Does current regime information help forecast future volatility, downside risk and returns?
- **RQ4:** How does the predictive contribution of information families vary across horizons?
- **RQ5:** Does the importance of information sources differ across market regimes and equity-market segments?

### Research hypotheses

| Hypothesis | Research proposition |
|---|---|
| H1 | Market regimes exhibit statistically significant out-of-sample predictability beyond benchmark models. |
| H2 | Integrating heterogeneous market, macroeconomic, geopolitical, sentiment and sustainability signals provides incremental predictive value relative to market-information-based models. |
| H3 | Incorporating regime information improves the forecasting of future risk and return relative to models without market-state information. |
| H4 | The predictive contribution of individual signal families varies across forecasting horizons. |
| H5 | The predictive importance of heterogeneous signal families differs across market regimes and equity-market segments. |

---

## 3. Research universe and data coverage

### 3.1 Market indices

| Index identifier | Market segment represented |
|---|---|
| `NIFTY50` | Broad Indian equity market |
| `BANKNIFTY` | Financial / banking sector |
| `NIFTYNEXT50` | Next-tier large-cap market segment |

The report's sample-coverage table records 2,964 daily observations for each index over the 2010–2026 analytical window. The report also distinguishes this analytical window from the wider raw-data coverage, which begins in 2007.

### 3.2 Forecast horizons

All target families are evaluated at five horizons:

\[
h \in \{1,3,5,10,21\}
\]

These represent short-term through approximately monthly trading horizons.

### 3.3 Information domains

| Domain | Main sources / examples | Analytical purpose |
|---|---|---|
| Market data | OHLCV, daily returns, intraday bars | Price dynamics, trading activity and endogenous market state |
| Market risk | India VIX, USD/INR, Gold | Market uncertainty, currency pressure and safe-haven behaviour |
| Macroeconomic | 23 FRED-derived series | Inflation, interest rates, monetary conditions, economic activity and external-sector conditions |
| Geopolitical risk | Global and India-specific GPR | Geopolitical uncertainty and potential regime pressure |
| Climate-policy uncertainty | Narrow, broad and alternative CPU series | Climate-policy and transition-related uncertainty |
| News and sentiment | GDELT, RSS, Yahoo Finance, Alpha Vantage, Wayback Machine, FinBERT | News intensity, sentiment and risk-category information |
| Regime events | Elections, Union Budgets, RBI policy events, reforms, crises and global shocks | Discrete information events and event intensity |
| Sustainability | Climate-related news, ESG sentiment, green-transition news and CPU measures | Sustainability and climate-risk information |

The report describes monthly external information spanning approximately 2000–2026, with source-specific availability. Article-level news coverage and the market data have their own source-specific date ranges.

---

## 4. End-to-end methodology

The research workflow follows five broad steps:

1. **Data acquisition and harmonisation:** collect market and alternative information from multiple sources and align it in time.
2. **Data quality and exploratory analysis:** validate observations and investigate market stylised facts, including non-Gaussian returns, volatility clustering and regime persistence.
3. **Feature engineering:** construct market, macroeconomic, geopolitical, sentiment, sustainability, intraday and event-derived predictors.
4. **Target-specific model development:** train models separately for each index, prediction target and forecast horizon.
5. **Evaluation and interpretation:** assess out-of-sample performance, incremental information value, robustness and model explanations.

### 4.1 Three-layer forecasting architecture

The project uses a hierarchical design: market-state and direction information is modelled first, risk forecasts form the second layer, and return-magnitude forecasts form the third layer.

| Layer | Sub-layer | Prediction task | Target |
|---|---|---|---|
| Layer 1 — Regime and direction | 1.1 | Binary direction classification | Positive vs. non-positive forward return |
| Layer 1 — Regime and direction | 1.2 | Ternary regime classification | Bull, sideways and bear |
| Layer 2 — Volatility and risk | 2.1 | Forward realised-volatility regression | Future realised volatility |
| Layer 2 — Volatility and risk | 2.2 | Downside-risk regression | Maximum drawdown |
| Layer 3 — Return magnitude | 3.1 | Forward return regression | Forward log return |
| Layer 3 — Return magnitude | 3.2 | Forward return regression | Forward percentage return |
| Layer 3 — Return magnitude | 3.3 | Upside-potential regression | Maximum upside return |

Each target is modelled at the five forecast horizons for each of the three indices, subject to the availability of the required feature set and experiment artefacts.

#### Layer 1 — Regime and direction detection

- **Binary direction:** classifies whether the cumulative forward return is positive.
- **Ternary regime:** classifies future movement as bull, bear or sideways using a volatility-adjusted threshold. The report standardises forward return by 20-trading-day historical volatility scaled to the forecast horizon and uses symmetric thresholds of one standardised volatility unit.

#### Layer 2 — Volatility and risk forecasting

- **Forward realised volatility:** measures the magnitude of future returns over the forecast horizon, without encoding their direction.
- **Maximum drawdown:** captures the largest percentage decline from the running peak during the forecast window, including the forecast-origin close as the initial reference peak.

#### Layer 3 — Return magnitude forecasting

- **Forward log return:** cumulative log return from the forecast origin to the end of the horizon.
- **Forward percentage return:** the corresponding cumulative simple percentage return.
- **Maximum upside return:** the greatest cumulative price appreciation relative to the forecast-origin close during the forecast window.

The three-layer design separates direction, risk and return because these targets have different statistical properties and decision uses.

---

## 5. Detailed project structure

The following tree is intended to help a reviewer locate each project component. It follows the supplied project-structure screenshots and the report's phase organisation. The `Code/Final Code Book/` sub-tree contains the index-specific and horizon-specific experiment notebooks.

```text
Regime_Detection_Swagato_M25AI2107/
│
├── README.md                                                              # README.md file created for navigation
├── README.pdf                                                             # PDF version of README.md file
├── requirements.txt
├── config.yaml
│
├── Code/
│   ├── Phase01A_Index_Data_Setup.ipynb                                    # Market data collection
│   ├── Phase01B_GPR_News_Sentiment_v7.ipynb                               # News ingestion, GPR + macro + events
│   ├── Phase02A_Index_EDA_Cleaning_v2.ipynb                               # Market data cleaning
│   ├── Phase02B_GPR_EDA_Cleaning_v7.ipynb                                 # News ingestion, GPR + macro + events data cleaning 
│   ├── Phase03_Feature_Engineering_v13.ipynb                              # Feature engineering  
│   ├── Phase03_Feature_Engg_EDA_TrainSet.ipynb                            # EDA post feature engineering
│   │
│   └── Final Code Book/                                                   # Code files for modelling across horizons and Index
│       ├── BANKNIFTY/
│       │   └── Phase05_Unified_L{1,2,3}_{HORIZON}.ipynb
│       ├── NIFTY50/
│       │   └── Phase05_Unified_L{1,2,3}_{HORIZON}.ipynb
│       ├── NIFTYNEXT50/
│       │   └── Phase05_Unified_L{1,2,3}_{HORIZON}.ipynb
│       ├── Phase05_Leaderboard_Aggregation_Publication_v8.ipynb           # Aggregation of model results
│       ├── Phase05_Leaderboard_Aggregation_Publication_v9.ipynb           # Aggregation of model results
│       ├── Phase06_Unified_Model_Metrics.ipynb                            # Aggregation of model results
│       ├── Phase06_FINAL_Publication_Statistics_and_Charts.ipynb          # Aggregation of model results
│       └── Phase07_FINAL_Explainability_Information_Dynamics.ipynb        # Aggregation of model results
│
├── Data/                                                                  
│   ├── raw/                                                               # Raw, unprocessed data.
│   │   ├── 1min/                                                          # High-frequency intraday data (~2 years)
│   │   │   ├── NIFTY50_1min.csv
│   │   │   ├── BANKNIFTY_1min.csv
│   │   │   └── NIFTYNEXT50_1min.csv
│   │   ├── daily/                                                         # Long-term OHLCV data (2007–present)
│   │   │   ├── NIFTY50_daily.csv
│   │   │   ├── BANKNIFTY_daily.csv
│   │   │   └── NIFTYNEXT50_daily.csv
│   │   ├── gpr/                                                           # Geopolitical Risk Index data, captures global + India-specific risk sentiment
│   │   ├── rss/                                                           # Real-time financial news from RSS feeds, short-term market-moving signals
│   │   ├── gdelt/                                                         # Global news dataset (2000–present), provides historical news coverage at scale
│   │   ├── alphavantage/                                                  # Pre-scored sentiment data, used as validation for FinBERT outputs
│   │   ├── yfinance/                                                      # Ticker-specific news data, provides company/index-focused sentiment
│   │   ├── wayback/                                                       # Archived news (2008–2015), fills historical gaps where APIs lack data
│   │   ├── sentiment/                                                     # FinBERT outputs (article-level sentiment), intermediate NLP results
│   │   ├── regime_events/                                                 # Structured dataset of major events: elections, budgets, crises, reforms
│   │   ├── fred/                                                          # Macroeconomic indicators (interest rates, FX, inflation), captures economic regime shifts
│   │   └── logs/
│   │       └── collection_log.csv
│   │
│   ├── cleaned/                                                           # cleaned data
│   ├── meta_reslts/                                                       # Stores intermediate analysis results, Example: feature importance, correlations
│
├── 📂 Documents/                        
│   ├── admin/                                                             # A20, A21 and other approvals
│   ├── planning/                                                          # research calendar
│   ├── methodology/                                                       # model variables, documentation
│   └── references/                                                        # papers, literature
│
├── Artifacts/                                                             # Raw files for prediction and other files 
│   ├── models/
│   │   ├── BANKNIFTY/
│   │   ├── NIFTY50/
│   │   └── NIFTYNEXT50/
│   ├── l1_predictions/
│   │   ├── BANKNIFTY/
│   │   ├── NIFTY50/
│   │   └── NIFTYNEXT50/
│   └── feature_importance/                                                # feature importance for train and test
│       ├── BANKNIFTY/
│       ├── NIFTY50/
│       └── NIFTYNEXT50/
│
├── 📂 Outputs/
│   ├── plots/                                                             # EDA + results graphs
│   ├── reports/                                                           # summaries / PDFs
│   └── predictions/                                                       # model prediction files
│
└── Models/                                                                # saved models (.pkl/.h5)
    └── saved model exports (where maintained separately)
```

**Path conventions**

- `{INDEX}` refers to `NIFTY50`, `BANKNIFTY` or `NIFTYNEXT50`.
- `{HORIZON}` refers to the relevant horizon configuration, such as `1d`, `3d`, `5d`, `10d` or `21d` (use the exact suffix used by the notebook in the working copy).
- `L1`, `L2` and `L3` refer to the three forecasting layers.
- Some model and prediction artefacts are stored under `Artifacts/`; `Models/` is retained in the documented project layout for separately maintained model exports. Check the actual working copy before assuming that the two locations contain identical files.

### 5.1 Top-level files

| File / folder | Purpose |
|---|---|
| `README.md` | Main project navigation and documentation |
| `README.pdf` | Portable version of the project guide, if generated |
| `Code/` | Data, EDA, feature-engineering, model and analysis notebooks |
| `Data/` | Raw, cleaned, processed and intermediate datasets |
| `Documents/` | Administrative, planning, methodology and reference material |
| `Artifacts/` | Persisted model, prediction and feature-importance artefacts |
| `Outputs/` | Plots, reports and exported predictions |
| `Models/` | Model exports retained separately, where applicable |

### 5.2 Data folder — where to find the inputs

| Path | Contents / purpose |
|---|---|
| `Data/raw/1min/` | One-minute intraday index data for the three indices |
| `Data/raw/daily/` | Daily OHLCV data for the three indices |
| `Data/raw/gpr/` | Global and India-specific geopolitical-risk source data |
| `Data/raw/rss/` | Financial and topic-specific RSS news |
| `Data/raw/gdelt/` | GDELT 1.0 and GDELT 2.0 source data |
| `Data/raw/alphavantage/` | Alpha Vantage news and sentiment source data |
| `Data/raw/yfinance/` | Yahoo Finance market and news source data |
| `Data/raw/wayback/` | Archived historical news records |
| `Data/raw/sentiment/` | Article-level and aggregated sentiment outputs |
| `Data/raw/regime_events/` | Structured event records for relevant market events |
| `Data/raw/fred/` | FRED-derived macroeconomic series |
| `Data/raw/logs/` | Collection logs and source-ingestion records |
| `Data/cleaned/` | Cleaned source datasets |
| `Data/processed/` | Harmonised, aligned and feature-engineered datasets |
| `Data/meta_results/` | Intermediate analysis metadata and supporting results |

Raw data should remain distinguishable from cleaned and processed data. This makes it easier to trace a modelling input back to its source and preprocessing steps.

### 5.3 Documents folder — research administration and supporting material

| Path | Contents / purpose |
|---|---|
| `Documents/admin/` | Academic administration, approvals and project submissions |
| `Documents/planning/` | Research calendar, milestones and project planning |
| `Documents/methodology/` | Method notes, variable definitions, data dictionaries and modelling decisions |
| `Documents/references/` | Literature, papers and bibliographic material |

### 5.4 Outputs and Artifacts — where to find results

| Path | Contents / purpose |
|---|---|
| `Outputs/plots/` | EDA, model-comparison, feature-analysis and publication plots |
| `Outputs/reports/` | Summaries, exported reports and PDF outputs |
| `Outputs/predictions/` | Prediction exports for analysis and review |
| `Artifacts/models/` | Persisted fitted models organised by index and target / horizon |
| `Artifacts/l1_predictions/` | Layer 1 combined predictions and direction / regime prediction outputs |
| `Artifacts/feature_importance/` | Mutual Information, SHAP, feature-domain and train/test attribution outputs |

The `Artifacts/` folders are the primary locations identified in the project audit for persisted experiment outputs. The report and analysis notebooks should be used to interpret the contents rather than treating a saved model or CSV as a result by itself.

---

## 6. Notebook and phase guide

### Phase 01 — Data acquisition

**Notebooks**
- `Phase01A_Index_Data_Setup.ipynb`
- `Phase01B_GPR_News_Sentiment_v7.ipynb`

**Purpose**
- Acquire daily OHLCV data for NIFTY50, BANKNIFTY and NIFTYNEXT50.
- Detect missing observations against the NSE trading calendar.
- Reconcile missing historical observations using Kite Connect rather than mechanically interpolating market prices.
- Collect intraday one-minute data.
- Ingest GPR, climate-policy uncertainty, macroeconomic and market-risk data.
- Collect multi-source news and create the source-level inputs used in sentiment processing.
- Maintain collection logs for data traceability.

**Important sources identified in the report**
- Yahoo Finance / `yfinance`
- Zerodha Kite Connect
- Caldara–Iacoviello GPR data
- GDELT 1.0 and 2.0
- RSS feeds
- Yahoo Finance News
- Alpha Vantage News
- Internet Archive Wayback Machine
- FRED

**Outputs to inspect**
- Daily and intraday index data under `Data/raw/`
- Source-specific external datasets under `Data/raw/`
- `Data/raw/logs/collection_log.csv`

### Phase 02 — Data cleaning and exploratory analysis

**Notebooks**
- `Phase02A_Index_EDA_Cleaning_v2.ipynb`
- `Phase02B_GPR_EDA_Cleaning_v7.ipynb`

**Purpose**
- Validate OHLC consistency and trading-date coverage.
- Detect gaps and data-quality issues.
- Apply the cleaning and outlier-handling procedures documented in the notebooks.
- Resample intraday data to the required intervals.
- Examine return distributions, stationarity, rolling volatility and volatility clustering.
- Inspect external-data coverage, missingness, news sources and sentiment distributions.

**Outputs to inspect**
- Cleaned market and alternative-information datasets
- EDA plots and summary tables
- Data-quality and coverage diagnostics

### Phase 03 — Feature engineering and target construction

**Notebooks**
- `Phase03_Feature_Engineering_v13.ipynb`

**Purpose**
- Build historical market and technical indicators.
- Construct candle and microstructure features.
- Derive volatility, volume, rolling, lagged and cross-market variables.
- Align macroeconomic, geopolitical, sentiment, sustainability and event information with market dates.
- Construct the seven forecasting targets for all five horizons.
- Persist the modelling matrices and target-specific inputs.

**Outputs to inspect**
- Feature-engineered datasets
- Target columns and horizon-specific matrices
- Feature-domain definitions and data dictionaries, where maintained

### Phase 04 — Training-set EDA and feature analysis

**Notebook**
- `Phase03_Feature_Engg_EDA_TrainSet.ipynb`

The notebook filename retains the `Phase03` prefix; its internal documentation identifies it as the training-set EDA / Phase 04 workflow.

**Purpose**
- Explore target distributions and feature families.
- Examine feature–target relationships.
- Conduct stationarity and regime-conditional analysis.
- Inspect redundancy, correlation and multicollinearity.
- Review hypothesis tests and feature behaviour in the training sample.

### Phase 05 — Model training and leaderboard aggregation

**Model notebooks**
- `Code/Final Code Book/{INDEX}/Phase05_Unified_L1_{HORIZON}.ipynb`
- `Code/Final Code Book/{INDEX}/Phase05_Unified_L2_{HORIZON}.ipynb`
- `Code/Final Code Book/{INDEX}/Phase05_Unified_L3_{HORIZON}.ipynb`

**Aggregation notebooks**
- `Phase05_Leaderboard_Aggregation_Publication_v8.ipynb`
- `Phase05_Leaderboard_Aggregation_Publication_v9.ipynb`

**Purpose**
- Run target- and horizon-specific experiments for each index.
- Apply training-only feature selection.
- Train and evaluate the configured model roster.
- Select model configurations using validation data.
- Aggregate test-set results into index-, target- and horizon-specific leaderboards.
- Generate publication-oriented result tables.

**Model families represented in the experiment artefacts**
- Baselines: Naive, Persistence, Rolling Historical, Rolling Mean and Zero Return.
- Classical machine learning: Logistic / Linear Logistic, Gaussian Naive Bayes, KNN, SVM, Random Forest and Gradient Boosting.
- Boosting models: XGBoost, CatBoost and LightGBM.
- Deep learning: MLP, LSTM, Bidirectional LSTM, Attention LSTM and GRU.
- Volatility models: GARCH(1,1), EWMA volatility, HAR-RV and Historical Volatility.
- Hybrid / ensemble models: Attention-LSTM + XGBoost, Voting Ensemble, Stacking Ensemble and Multi-Paradigm Meta-Stacker.

Model availability is task- and horizon-dependent. The list describes model families present in the experiment artefacts; it does not imply that every model was trained for every target, index and horizon.

### Phase 06 — Robustness, ablation and statistical analysis

**Notebooks**
- `Phase06_Unified_Model_Metrics.ipynb`
- `Phase06_FINAL_Publication_Statistics_and_Charts.ipynb`

**Purpose**
- Audit experiment-grid and output completeness.
- Compare information sets to estimate incremental predictive contribution.
- Examine the contribution of explicit regime information.
- Run feature-count and regime-threshold sensitivity analyses.
- Assess feature-selection stability across horizons and indices.
- Conduct bootstrap, McNemar and Diebold–Mariano analyses where applicable.
- Apply Holm correction for multiple comparisons.
- Examine conditional performance and economic-value diagnostics.

### Phase 07 — Explainability and information dynamics

**Notebook**
- `Phase07_FINAL_Explainability_Information_Dynamics.ipynb`

**Purpose**
- Load and audit saved feature-attribution artefacts.
- Harmonise feature names and information domains.
- Aggregate feature-level SHAP contributions into domain-level summaries.
- Compare feature and information-domain importance across indices, targets, horizons and train/test samples.
- Generate explainability tables and publication figures.

SHAP values are used to explain model predictions; they are not interpreted as causal effects.

---

## 7. Feature engineering framework

The report groups candidate predictors into eight economically interpretable feature families.

| Feature family | Representative variables | Information captured |
|---|---|---|
| Price and return dynamics | OHLCV, simple and log returns, gaps, price ranges, drawdowns, illiquidity measures | Price behaviour, return dynamics and market ranges |
| Candle and microstructure | Candle body, upper/lower wick, candle direction, candlestick patterns, close-within-range | Intraday price formation, buying/selling pressure and reversal structure |
| Momentum and trend | RSI, Stochastic RSI, Williams %R, ROC, TSI, moving averages, MACD, ADX, Aroon, CCI, Ichimoku | Momentum, trend persistence, reversals and directional strength |
| Volatility and volume | ATR, Bollinger/Keltner/Donchian measures, historical and range-based volatility, OBV, CMF, MFI, VWAP distance | Market instability, volatility compression, volume and liquidity |
| Rolling, lagged, calendar and regime | Rolling mean/std/skewness/kurtosis, autocorrelation, lagged values, calendar indicators, regime persistence | Temporal dependence, seasonality and state transitions |
| Cross-market | Peer-index returns, relative strength, return spreads, rolling correlations/betas, relative volatility | Spillovers, common movements and sectoral divergence |
| Macro, geopolitical, sentiment and sustainability | FRED variables, GPR, India VIX, USD/INR, Gold, FinBERT sentiment, CPU, sustainability news | External uncertainty, macro-financial conditions and information arrival |
| Nonlinear and interaction | GPR × volatility, sentiment × volatility, event intensity × volatility, climate-risk interactions | Conditional and nonlinear relationships |

### Temporal alignment and leakage control

- Features at time \(t\) must use information available by the prediction date.
- Rolling and lagged features are computed from historical observations.
- Monthly external information is lagged by one period before daily alignment and forward filling, as described in the report.
- Future-oriented quantities are used as targets, not as predictors.
- Feature selection is performed on the training sample; the selected feature list is then frozen for validation and test data.

### Target-specific feature selection

The report documents the following train-only selection sequence:

1. Missingness filter: remove variables exceeding 30% missingness in the training sample.
2. Variance filter: remove zero-variance or effectively constant variables.
3. Mutual Information ranking: rank predictors against the target.
4. Top-K selection: retain the configured number of highest-ranked variables.
5. Correlation pruning: remove redundant variables where pairwise correlation exceeds 0.95.
6. Frozen application: apply the training-derived feature list unchanged to validation and test observations.

Feature selection is target-specific because the predictors useful for regime classification need not be the same as those useful for volatility, drawdown or return forecasting.

---

## 8. Training, validation and evaluation

### 8.1 Chronological split

The report specifies a chronological 70% / 15% / 15% train-validation-test design, preserving temporal order for each index and horizon.

| Partition | Role |
|---|---|
| Training | Model estimation and all feature-selection operations |
| Validation | Model selection and hyperparameter tuning |
| Test | Final out-of-sample evaluation after the model specification is fixed |

The exact date boundaries should be read from the relevant experiment configuration or notebook cells. The percentage split is the design stated in the report; do not substitute date boundaries from an earlier experiment without checking the final run configuration.

### 8.2 Evaluation metrics

| Task | Primary metrics in the report | Interpretation |
|---|---|---|
| Binary direction and ternary regime classification | Accuracy, Macro-F1 | Higher values indicate better classification performance |
| Continuous volatility, drawdown and return forecasting | RMSE, Directional Accuracy | Lower RMSE and higher directional accuracy indicate better performance |

Model comparisons are made on an index-target-horizon basis rather than relying only on a single pooled performance score.

---

## 9. Explainability and information dynamics

The project uses SHAP (SHapley Additive exPlanations) to study the contribution of individual predictors and broader feature domains to model predictions.

The explainability workflow:
1. Loads persisted feature-attribution outputs.
2. Harmonises feature names and maps them to information domains.
3. Summarises mean absolute SHAP contributions.
4. Compares attribution patterns across indices, targets and forecast horizons.
5. Examines train/test attribution patterns and information-domain stability.
6. Produces tables and plots for interpretation.

### Main interpretation reported in the M.Tech report

- Trend, rolling, lagged and price-related information remains important across several prediction tasks.
- Externally derived information becomes more important in selected longer-horizon predictions.
- At the 21-day horizon, the report highlights external-domain SHAP values of 0.197 for ternary regime prediction, 0.222 for binary direction prediction and 0.405 for maximum drawdown prediction.
- There is no single model architecture that dominates every target and horizon.
- The contribution of additional information depends on the prediction task; external information does not improve every target uniformly.

SHAP attribution indicates contribution to the fitted model's predictions in the evaluated setting. It does not establish that a feature causes future market movements.

---

## 10. Main empirical takeaways

The report's abstract, results and post-analysis support the following high-level conclusions:

1. **Market behaviour is heterogeneous.** The three indices exhibit non-Gaussian return distributions and volatility clustering, with differences in their responses to common shocks.
2. **Model performance is target- and horizon-dependent.** No single architecture is the universal winner across all targets and horizons.
3. **Information value is conditional.** Macroeconomic, geopolitical, sentiment and sustainability variables have different incremental contributions depending on the task.
4. **Explicit regime information has partial, not universal, value.** The report finds improvements for selected tasks, including ternary classification and some regression targets, but deterioration for others.
5. **External information matters at selected longer horizons.** SHAP analysis shows an increased role for external-domain features in selected 21-day predictions.
6. **Predictive performance is not the same as investment profitability.** The economic analysis does not establish a universally superior return or Sharpe-ratio strategy; the framework is positioned as complementary risk and decision support.

### Important interpretation and limitations

The report notes that:
- The empirical universe is limited to three Indian equity indices.
- Monthly external information cannot fully capture rapid daily changes, even after temporal alignment.
- Heterogeneous news sources and sentiment measures can introduce measurement variation.
- High-dimensional feature spaces make model selection difficult.
- Some regime-information comparisons are unavailable because relevant regime features were not retained after feature selection. The report records 63 completed comparisons out of 105 possible combinations for the relevant H3 analysis.
- The economic assessment uses simplified transaction-cost assumptions and does not fully incorporate market impact, liquidity constraints, financing costs or capital allocation.
- The economic analysis does not establish a superior trading strategy.

---

## 11. How to run or review the project

The notebooks were developed around a Google Drive / Google Colab workflow. A local Jupyter setup may require path and environment changes.

### Recommended execution order

| Order | Notebook group | Dependency / expected result |
|---:|---|---|
| 1 | Phase 01A and Phase 01B | Raw market and alternative-information datasets |
| 2 | Phase 02A and Phase 02B | Cleaned datasets and EDA outputs |
| 3 | Phase 03 feature engineering | Feature matrices and forecasting targets |
| 4 | Training-set EDA / Phase 04 | Training-sample feature and target diagnostics |
| 5 | Phase 05 unified model notebooks | Fitted models and predictions for configured index/layer/horizon tasks |
| 6 | Phase 05 leaderboard aggregation | Consolidated model comparison tables |
| 7 | Phase 06 metrics and publication statistics | Robustness, ablation and statistical outputs |
| 8 | Phase 07 explainability | SHAP and information-domain outputs |

### Environment and configuration

Before execution:
- Review each notebook's configuration and input/output paths.
- Mount Google Drive if running in Colab.
- Set up the required market-data and external-provider credentials.
- Confirm package compatibility with the notebook setup cells.
- Keep credentials in a secure environment variable or secret store; never commit API keys or access tokens.
- Check that the required upstream data and artefacts exist before running downstream notebooks.

### Main Python libraries used in the notebooks

The notebook imports include libraries from the following ecosystem:

- Data processing: `numpy`, `pandas`, `scipy`
- Statistics and econometrics: `statsmodels`, `arch`
- Machine learning: `scikit-learn`, `xgboost`, `catboost`, `lightgbm`
- Deep learning and NLP: `torch`, `transformers`
- Explainability: `shap`
- Visualisation: `matplotlib`, `seaborn`
- Market and external data: `yfinance`, `kiteconnect`, `pandas_market_calendars`, `requests`, `feedparser`, `beautifulsoup4`, `gdeltdoc`, `fredapi`
- Persistence and notebook utilities: `joblib`, `nbformat`

This is an indicative list from the notebook environment, not a verified, version-pinned dependency lockfile. Use the actual `requirements.txt` if present and validate package versions before reproducing experiments.

---

## 12. Reproducibility and data governance

For each experiment, retain or record:
- Index, target, layer and forecast horizon
- Data snapshot or source-collection date
- Notebook version and configuration
- Train/validation/test boundaries
- Target definition and feature list
- Model family, hyperparameters and random seed
- Evaluation metrics and prediction artefact
- Feature-attribution output, where generated

Keep raw source data separate from processed data. Do not overwrite raw data with cleaned or transformed versions. External APIs may change their historical coverage, access conditions and rate limits; a reproducible run should retain the data snapshot and collection log used by the experiment.

Large raw datasets, fitted models and generated outputs may be stored outside a Git repository. If so, document the storage location and access procedure without publishing credentials or private links.

---

## 13. Academic and financial-use disclaimer

This repository supports academic research and experimentation in market-regime detection, multi-horizon forecasting and risk-aware financial decision support. It is not an automated trading system and does not constitute investment advice, a recommendation to buy or sell securities, or a guarantee of future performance.

---
