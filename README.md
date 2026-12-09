# Forecasting Harmful Algal Bloom (HAB) Risk Using Multi-Source Water Quality and Weather Data

Break Through Tech AI Studio, Fall 2026 · Host company: **Biointerphase**

We forecast whether the Sarasota coast of Florida will have no bloom, be at risk of a bloom, or have a bloom of the red-tide alga *Karenia brevis* 1, 2 and 4 weeks ahead. The forecasts use 16 years of weekly water-quality, weather, satellite and cell-count data.

---

### 👥 **Team Members**

| Name | School and major | GitHub Handle | Contribution |
|---|---|---|---|
| Litzy Yanez | Hunter College, Computer Science and Human-Computer Interaction | [@lyanez22](https://github.com/lyanez22) | Encoded categorical variables and scaled numerical features; EDA and summary statistics; baseline metrics analysis; Random Forest and Logistic Regression models; final repository structure and reproducibility |
| Nicole Adelson | Hofstra University, Computer Engineering with an AI concentration | [@nadelson121](https://github.com/nadelson121) | Handled missing values and outliers; feature engineering; preprocessed new data files; Seasonal Climatology baseline; XGBoost training and tuning |
| Lindley Minton | Florida State University, Cyber Criminology | [@mintonlindley](https://github.com/mintonlindley) | Feature engineering and dataset merging; feature-selection research; SVM and Persistence models; final model comparison and feature-importance analysis |
| Chinyemba Kalenga | Grambling State University, Computer Science | [@Chinyemba-ck](https://github.com/Chinyemba-ck) | Researched candidate models; built the data pipeline and weekly feature table; validation and evaluation framework; Hybrid Logistic Regression and Hybrid XGBoost models |

---

## 🎯 **Project Highlights**

- Merged **9 public data sources** into one table with one row per week: 853 weeks from January 2010 to May 2026, with 62 model features.
- Compared **8 models** on the same bloom-year validation folds: 2 baselines (Persistence and Seasonal Climatology), Logistic Regression, Random Forest, XGBoost, SVM, Hybrid Logistic Regression and Hybrid XGBoost.
- Found that **simple persistence is very hard to beat**. Repeating last week's bloom class scored a macro-F1 of 0.71 at 1 week, and no model clearly exceeded it.
- Built a **persistence-plus-escalation hybrid**. It matches persistence on macro-F1 at 1 week (0.71) and comes close at 2 weeks (0.66). Unlike persistence, it can **raise warnings during quiet weeks**: it flagged 8 of 11 bloom onsets at 1 week, compared with 7 for persistence.
- Showed that **bloom history carries most of the forecasting signal**. Water-quality measures (creek dissolved oxygen, biochemical oxygen demand (BOD), turbidity and phosphate) only become important at the 4-week horizon.
- Validated by **bloom year** (August to July) and never with random splits, which matches how Biointerphase would use the model: train on past seasons and forecast the next one.

---

## 👩🏽‍💻 **Setup and Installation**

The data and saved models are stored with **Git LFS**. Without `git lfs pull`, the CSV, JSON and model files are 3-line placeholder files.

```bash
# 1. Clone the repository and download the LFS files
git clone https://github.com/Break-Through-Tech/Biointerphase-1A-forecasting-harmful-algal-bloom-risk.git
cd Biointerphase-1A-forecasting-harmful-algal-bloom-risk
git lfs install
git lfs pull

# 2. Create an environment and install the dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Work from the models/ folder
cd models
```

**Retrain and score the hybrid models:**

```bash
python run_pipeline.py                 # all hybrid models, all horizons
python run_pipeline.py --horizons 1    # one horizon
python run_pipeline.py --rebuild-table # rebuild the weekly table after adding data
```

The scores are written to `models/results/h<H>w/<model>/metrics.csv`. Model settings are stored in `models/model_config.toml`.

**Use a saved model:**

```python
import joblib
from common.weekly import build_weekly

table, _ = build_weekly()
bundle = joblib.load("results/h1w/hybrid_lr/final__kb_only.joblib")
forecast = bundle["model"].predict(table[bundle["features"]])
```

**Run the tests:**

```bash
python -m pytest --doctest-modules common tests hybrid_escalation save_final_models.py run_pipeline.py
```

**Other models.** Each of these notebooks loads `models/notebooks/outputs/cleaned/merged_weekly_sarasota.csv`:

| Notebook | Model(s) |
|---|---|
| `PersistenceModelTraining.ipynb` | Persistence baseline |
| `SVMModelTraining.ipynb` | SVM (linear and RBF kernels) |
| `SeasonalClimatology.ipynb` | Seasonal Climatology baseline |
| `XGBoostTraining_tuned_v2.ipynb` | Tuned XGBoost |
| `Model_Comparison.ipynb` | Comparison of all models and feature importance |

`TODO: merge the model branches (add-svm-persistence, nadelson121/baseline, nadelson121-xgboost_tuned, model-comparison) into main, and add the Random Forest and Logistic Regression notebooks, so these paths exist on main.`

**Google Colab:** run the commands in steps 1 and 2 with `!` in front, then `%cd models`.

---

## 🏗️ **Project Overview**

This project was completed as part of the **Break Through Tech AI Program's AI Studio**. In AI Studio, teams of fellows work on a real machine learning challenge from a host company, with guidance from a Challenge Advisor and an AI Studio Coach.

**Host company.** Biointerphase develops advanced biomaterials and biosignal intelligence platforms. In the water-quality sector, it uses data-driven approaches to monitor, predict and reduce biological risks in aquatic environments.

**Objective and scope.** We used public data on water quality, weather and satellite chlorophyll to classify the *K. brevis* bloom class off Sarasota several weeks ahead. The project had three goals:

- detect "at risk" conditions early enough to act on them;
- show which environmental drivers matter;
- produce outputs clear enough to support monitoring decisions, such as where to sample more or when to start mitigation.

**Why it matters.** Red tide blooms off Florida's coast can last more than a year. They kill marine life, close beaches, and cost tourism businesses millions, often with little warning about when or where the next bloom will strike.

Blooms are hard to predict because they depend on several factors at once, including water temperature, nutrients, wind and ocean conditions. We tested whether machine learning can combine data on all of these factors to forecast a bloom before it happens.

Earlier warnings would help several groups prepare:
- beach managers;
- businesses that depend on open beaches, such as tourist shops and fishers;
- health officials;
- residents.

Even a small improvement in prediction could protect public health and local economies.

**Timeline:**

| Month | Milestone | Main work |
|---|---|---|
| September | Data understanding | Handled missing values and outliers; encoding and scaling; feature engineering; dataset merging; EDA |
| October | Model development | Feature-selection research; candidate model research; baseline training; metrics analysis |
| November | Final models and presentation | 8 model configurations; final comparison and feature importance; reproducible repository; final presentation |

---

## 📊 **Data Exploration**

### Datasets

| Source | Coverage | What it contributes |
|---|---|---|
| [NOAA HABSOS cell counts](https://www.ncei.noaa.gov/products/harmful-algal-blooms-observing-system) | 1953 to April 2026 | *K. brevis* cells/L (the **target**), salinity and water temperature |
| [Sarasota Water Atlas nutrients](https://sarasota.wateratlas.usf.edu/water-quality-trends/) | 2006 to 2025 | Nitrogen, phosphorus, chlorophyll-a, dissolved oxygen, turbidity and other measurements from bay and creek stations |
| [NOAA CoastWatch satellite chlorophyll-a](https://coastwatch.noaa.gov/cwn/products/noaa-msl12-multi-sensor-dineof-global-2-km-gap-filled-products-chlorophyll-diffuse.html) | 2020 to 2026 | Gap-filled chlorophyll-a at 2 km resolution |
| [FSU Climate Center, Bradenton](https://climatecenter.fsu.edu/climate-data-access-tools/downloadable-data) | 2015 to 2025 | Daily air temperature and precipitation |
| CHIRPS daily rainfall | Gridded | Precipitation |
| [SECOORA, KSRQ airport station](https://erddap.secoora.org/erddap/tabledap/gov_noaa_awc_ksrq.html) | July 2022 to present | Wind, air pressure and air temperature |
| [SECOORA, Mote Marine bottom temperature](https://erddap.secoora.org/erddap/tabledap/org_secoora_scan_rng_sw.html) | 2020 to 2025 | Bottom water temperature |
| Gridded wind | 2019 onward | Wind components |
| [Florida cyanotoxins](https://storymaps.arcgis.com/stories/ccc4c98425194605924ae474fb8002ba) | 2015 to 2026 | Explored, then excluded because it covers freshwater cyanobacteria, not marine *K. brevis* |

The data is numerical time-series in CSV and JSON format, about 1 to 5 GB of raw files in `data/`.

**Notes from our research on the data files:**
- **Bradenton weather** uses −99.9 for missing temperature and −99.99 for missing precipitation. These codes were treated as missing values, not real readings.
- **Cyanotoxins.** The EPA's recommended recreational water-quality criteria are 8 µg/L for microcystin and 15 µg/L for cylindrospermopsin. We explored this dataset but excluded it from the models, because these freshwater toxins do not measure marine *K. brevis*.
- **HABSOS** covers the whole Gulf of Mexico (latitude 24 to 30.7, longitude −97.7 to −78.3). We filtered it to the Sarasota target and regional boxes.
- **KSRQ airport station** data comes from the NOAA National Weather Service through SECOORA and includes quality-control flags. Its wind and pressure records start in July 2022.
- **Sarasota Water Atlas** compiles water-quality monitoring data with ten-year trend analyses, including nitrogen and phosphorus, the nutrients most linked to algal blooms.

### Target and preprocessing

- **Target area.** The target box covers latitude 26.9 to 27.6 and longitude −83.0 to −82.3 off Sarasota. A larger regional box is used only for features that describe conditions nearby.

  ![Target and regional boxes](models/figures/target_and_regional_boxes.png)

- **Classes.** The bloom class is based on the week's highest *K. brevis* count in the target box. It uses Florida Fish and Wildlife Conservation Commission (FWC) categories and the bloom threshold from Li et al. (2021):
  - **no bloom:** fewer than 10,000 cells/L;
  - **at risk:** 10,000 to 99,999 cells/L;
  - **bloom:** 100,000 cells/L or more.
- **Missing values and outliers.** Missing numerical values were filled with the median and categorical values with a placeholder. Columns that were mostly empty were dropped. Outliers were reviewed and either kept, winsorized or removed. Out-of-range values were removed using each measurement's valid range.
- **Encoding and scaling.** Categorical variables were one-hot encoded and numerical features scaled with `StandardScaler`. In the final pipeline, imputation and scaling are fitted inside each training fold so the test years never influence them.
- **Weekly table.** Every source is turned into weekly values (weeks end on Sunday) and merged into `models/notebooks/outputs/cleaned/merged_weekly_sarasota.csv`: 853 weeks, 88 columns. Weeks with no sample in the target box have no label, which leaves about **740 labelled weeks**. `cleaning_log.csv` records how many rows were kept after each of the 27 cleaning steps.
- **Engineered features:**
  - seasonal sine/cosine of the week of the year;
  - lagged and rolling *K. brevis* statistics;
  - weeks since the last sample and since the last bloom;
  - chlorophyll anomalies;
  - 1- to 12-week rainfall totals;
  - 8-week medians of nutrients;
  - water-temperature change;
  - wind components.

### EDA insights

- Blooms are strongly **seasonal**. They are most common from late summer through winter, which is why we validate by August-to-July bloom year.

  ![Bloom season by month](models/figures/bloom_season_by_month.png)

- The bloom class is **very persistent** from week to week, which makes persistence a strong baseline.
- Data **coverage is uneven**. Wind, Mote temperature and satellite data begin in 2019 to 2022, so they are missing in earlier years. Cell counts are only available for weeks that were sampled.
- **Class imbalance.** Most labelled weeks are "no bloom", and "at risk" is the smallest and hardest class.

---

## 🧠 **Model Development**

All models predict the 3-class target 1, 2 and 4 weeks ahead.

| Model | Role | Owner |
|---|---|---|
| Persistence | Baseline: repeat last week's class | Lindley |
| Seasonal Climatology | Baseline: typical risk for the time of year (binary setup) | Nicole |
| Logistic Regression | Interpretable linear model | Litzy |
| Random Forest | Tree ensemble | Litzy |
| XGBoost | Gradient-boosted trees, tuned | Nicole |
| SVM | Linear and RBF kernels; default, class-balanced and tuned versions | Lindley |
| Hybrid Logistic Regression / Hybrid XGBoost | Persistence plus escalation | Chinyemba |

**The hybrid models.** The bloom class rarely changes from one week to the next, so persistence is hard to beat, but it can never forecast a change. The hybrids work in two steps:

1. Forecast that last observed class will continue.
2. If the last class was "no bloom", check the base model's combined probability of "at risk" or "bloom". If it is above a tuned threshold, escalate the forecast to whichever of those two classes is more likely.

The threshold is tuned with F-beta (β = 1) using leave-one-year-out predictions **within the training years only**. Both base models are small and heavily regularized because there are only about 740 labelled weeks:

- **Logistic regression:** class-balanced, L2 penalty with C = 0.1.
- **XGBoost:** 300 trees, maximum depth 3, learning rate 0.05.

**Feature sets compared for the hybrids:**

| Set | Contents |
|---|---|
| `kb_only` | Season and *K. brevis* history |
| `long` | `kb_only` plus satellite chlorophyll, water quality, water temperature, air temperature and rain (sources available since 2010) |
| `full` | `long` plus the short-coverage wind and Mote sources |

**Validation schemes.** All three schemes split by bloom year, and training weeks whose label falls in the test year are removed.

| Scheme | How it works |
|---|---|
| **Forward-chaining (main)** | For each test year from 2016 onward, train on all earlier years |
| **Leave-one-year-out** | Each year is tested once; comparable to Medina et al. (2024) |
| **Final-years holdout** | The last 3 bloom years are held out; comparable to Li et al. (2021) |

![Forward-chaining folds](models/figures/forward_chaining_folds.png)

**Metrics.** We report accuracy, macro-F1, Cohen's kappa, per-class precision and recall, and ROC-AUC. We also report three early-warning measures:

- **warning recall and precision:** how many at-risk or bloom weeks were flagged, and how many flags were correct;
- **escalation recall:** the share of quiet weeks that turned into at-risk or bloom weeks and were caught;
- **onsets warned:** the number of bloom starts preceded by a warning.

---

## 📈 **Results & Key Findings**

### Macro-F1 by model and horizon

| Model | 1 week | 2 weeks | 4 weeks |
|---|---|---|---|
| Persistence | **0.71** | **0.65** | **0.60** |
| Logistic Regression | 0.64 | 0.60 | 0.58 |
| Random Forest | 0.68 | 0.62 | 0.59 |
| XGBoost | **0.71** | 0.64 | 0.58 |
| SVM RBF (tuned)* | 0.56 | 0.44 | 0.48 |
| Hybrid Logistic Regression (`kb_only`) | **0.71** | **0.66** | 0.58 |
| Hybrid XGBoost (`kb_only`) | 0.70 | 0.61 | 0.51 |

\*SVM scores are averaged across test years. All other scores are pooled across test weeks. The Seasonal Climatology baseline used a binary setup, so it is not directly comparable to this table.

### Early warning at 1 week (forward-chaining)

| Model | Accuracy | Warning recall | Warning precision | Escalation recall | Onsets warned (of 11) |
|---|---|---|---|---|---|
| Persistence | 0.83 | 0.85 | 0.85 | 0.00 | 7 |
| Hybrid Logistic Regression (`kb_only`) | 0.81 | 0.88 | 0.79 | 0.19 | 8 |
| Hybrid Logistic Regression (`full`) | 0.78 | 0.89 | 0.74 | 0.27 | 9 |

![Early-warning performance](models/figures/early_warning.png)

### Most predictive features

The importance measures show what each model relied on, not what causes blooms.

![Top features by model](models/figures/feature_importance.png)

### Key findings

- **Persistence is the benchmark to beat.** Because bloom classes last for weeks, repeating last week's class matched or beat every model on macro-F1. Logistic Regression, Random Forest and XGBoost on their own did not clearly improve on it, and SVM performed worst at every horizon.
- **The hybrids add early warning without giving up overall accuracy.** Hybrid Logistic Regression ties persistence at 1 week and edges it at 2 weeks. It also catches quiet weeks turning into blooms, which persistence cannot. The trade-off is more false alarms (lower warning precision). Adding environmental features (`full`, `long`) catches more turns but raises still more false alarms.
- **Bloom history dominates.** In XGBoost, 14 of the top 15 features at 1 week came from bloom history. Environmental drivers appear at longer horizons: at 4 weeks, creek dissolved oxygen, creek BOD, bay turbidity and phosphate rank among the top features for Logistic Regression and Random Forest.
- **"At risk" is the weak spot.** Recall for that class is about 0.3 to 0.45 and precision is about 0.2 to 0.35, because it is a short transitional state with few examples.
- **Accuracy drops with forecast distance.** The best macro-F1 falls from about 0.71 at 1 week to about 0.60 at 4 weeks.
- **Ethics trade-off.** A missed bloom (false negative) can leave drinking water, wildlife and people unprotected. A false alarm can trigger unnecessary treatment that harms the environment. The hybrids weigh the two equally (β = 1), and `model_config.toml` lets Biointerphase shift that balance.

---

## 🚀 **Next Steps**

**Limitations:**

- There are only about 740 labelled weeks and a few dozen bloom onsets, so scores on any single test year are noisy.
- The labels depend on where and when HABSOS samples were taken, so unsampled weeks have no label, and sampling increases during known blooms.
- Wind, Mote and satellite data start in 2019 to 2022, so those features are missing for most training years.
- Model scores were collected in separate notebooks with some differences in aggregation (SVM, Seasonal Climatology), so the comparison is not perfectly matched.
- The model covers a single target area off Sarasota.

**With more time:**

- Run every model through the shared `models/` evaluation framework so all scores come from the same folds and metrics.
- Apply Alyssa's recommendation to rebalance the target classes with a HAB-day threshold of about 4 days, and compare it with the cell-count classes.
- Tune β toward recall, since a missed bloom is likely more costly than a false alarm, and agree on the right trade-off with Biointerphase.
- Test an `env_only` feature set to see whether environmental conditions alone can forecast a bloom without current cell counts.
- Add more data: river discharge (for example, Peace and Caloosahatchee rivers), ocean currents and Loop Current position, more satellite products, and FWC sampling from neighboring counties.
- Try sequence models, such as LSTMs, once more labelled history is available.

---

## 💡 **What We Learned**

- **Technical:** cleaning and merging multi-source environmental time-series data, feature engineering, validation that avoids time leakage, comparing and evaluating classification models, interpreting feature importance, and agentic coding with AI assistants.
- **Professional:** team collaboration across four schools, task planning with GitHub Issues and Projects, time management against monthly milestones, and presenting technical results to non-technical stakeholders.

---

## 📄 **References**

- Li et al. (2021): source of the bloom threshold and the final-years holdout design. 
- Medina et al. (2024): source of the leave-one-year-out comparison and the finding that lagged *K. brevis* counts are the top predictors. 
- U.S. EPA. [Learn about harmful algae, cyanobacteria and cyanotoxins](https://www.epa.gov/habs/learn-about-harmful-algae-cyanobacteria-and-cyanotoxins)
- CDC. [Harmful algal blooms: contributing factors and impacts](https://www.cdc.gov/harmful-algal-blooms/about/harmful-algal-blooms-contributing-factors-and-impacts.html)
- U.S. EPA. [Cyanobacterial HABs forecasting research](https://www.epa.gov/water-research/cyanobacterial-harmful-algal-blooms-forecasting-research)

---

## **Acknowledgements**

We thank our Challenge Advisor **Alyssa Long** (Biointerphase) for the project, the datasets and her guidance. We also thank our AI Studio Coach **Eric Bayless** and the **Break Through Tech** program team for their support throughout AI Studio.
