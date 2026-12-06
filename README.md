# Laboratory Measurement Connection Discovery via Advanced Statistics and Explainable AI

[![All of Us Workspace](https://img.shields.io/badge/All_of_Us-Workbench_Workspace-blue.svg)](https://workbench.verily.com/workspaces/connection-discovery)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-brightgreen.svg)](https://www.python.org/)

> **Repository for code developed in the *All of Us* Researcher Workbench.**  
> 🔗 **Workspace Link:** [All of Us Workbench - Connection Discovery Workspace](https://workbench.verily.com/workspaces/connection-discovery)

This project investigates whether advanced non-monotonic statistical methods and Explainable AI (XAI) feature attribution techniques can discover novel, complex biological relationships between continuous laboratory measurements that traditional linear correlation methods fail to detect.

---

## 📌 Table of Contents

- [Research Overview](#-research-overview)
- [Repository Structure](#-repository-structure)
- [Methodological Framework](#-methodological-framework)
  - [Statistical Correlation Metrics](#1-statistical-correlation-metrics)
  - [Explainable AI & Machine Learning](#2-explainable-ai--machine-learning)
- [Data Processing Pipeline](#-data-processing-pipeline)
- [Experimental Design](#-experimental-design)
- [Environment & Setup](#-environment--setup)
- [Execution Order](#-execution-order)
- [Data Privacy & Compliance](#-data-privacy--compliance)

---

## 🔬 Research Overview

Standard clinical analysis heavily relies on linear ($r$) or monotonic ($\rho$, $\tau$) correlation frameworks to understand biomarker associations. However, human biological systems exhibit complex, non-linear, state-dependent, and multi-phasic dependencies.

Using **HbA1c** and **Insulin** as initial anchor target analytes, this project maps systemic, non-linear connections across broader laboratory test panels within the *All of Us* Electronic Health Record (EHR) database.

---

## 📁 Repository Structure

```text
AoU_connection_discovery/
│
├── results/                                      # Output directory for plots, Excel workbooks, and CSV summaries
├── .gitignore                                    # Git exclusion rules
├── Helper_Functions.py                           # Central utility library (unit audits, cluster validation, stats, plotting, ML)
├── lior_XAI_env.yaml                             # Conda environment definition
│
├── get single lab data with cleaning.ipynb       # Step 1: BigQuery anchor extraction, unit math normalization & dual-scale EMD/JSD unit audit
├── columns semantic clustering.ipynb             # Step 2: SapBERT embedding & hierarchical agglomerative clustering of lab test names
├── data cleaning 1.ipynb                         # Step 3: Graph-based cluster validation/splitting, column coalescing & perplexity filtering
├── Correlations tests.ipynb                      # Step 4 (Experiment 1): Correlation hierarchy (Pearson, Spearman, Kendall, dCor) & scoring
├── look at correlations results.ipynb            # Step 5 (Experiment 1 Deep Dive): SapBERT semantic proximity of non-monotonic vs. linear/monotonic hits
├── Multi-Method Consensus Evaluation.ipynb       # Step 6 (Experiment 2): Non-monotonic statistics & GBDT/SHAP cross-method consensus evaluation
└── Statistical Feature Selection.ipynb           # Step 7 (Experiment 3): Upstream statistical feature selection benchmarking for ML models
```

---

## 📐 Methodological Framework

### 1. Statistical Correlation Metrics

We assess continuous lab associations across three levels of dependency (with Bonferroni multiple-testing correction and data-quality-weighted composite scores):

- **Linear:** Pearson Correlation ($r$)
- **Monotonic:**
  - Spearman Rank Correlation ($\rho$)
  - Kendall Rank Correlation ($\tau$)
- **Non-Monotonic / Complex:**
  - Distance Correlation ($\text{dCor}$)
  - Maximal Information Coefficient ($\text{MIC}$) & Total Information Coefficient ($\text{TIC}$)
  - Chatterjee’s Rank Correlation ($\xi$)
  - Hoeffding’s $D$

### 2. Explainable AI & Machine Learning

To benchmark non-linear feature importance against statistical metrics and evaluate predictive utility, we utilize:

- **Gradient Boosted Decision Trees:**
  - **XGBoost:** Weight, Gain, and Cover Importance
  - **CatBoost:** PredictionValuesChange
  - **LightGBM:** Split and Gain Importance
- **Model-Agnostic Explainability:**
  - **SHAP (SHapley Additive exPlanations):** `TreeExplainer` mean absolute attribution values
- **Cross-Method Consensus:**
  - Standardized Z-score consensus and weighted mean-rank consensus across both non-monotonic statistical measures and XAI feature attributions

---

## 🛠 Data Processing Pipeline

```text
       [ All of Us EHR Data ]
                 │
                 ▼
 ┌──────────────────────────────┐
 │ 1. Anchor Extraction & Fetch │  (BigQuery regex extraction for HbA1c / Insulin co-occurring labs)
 └──────────────┬───────────────┘
                │
                ▼
 ┌──────────────────────────────┐
 │ 2. Unit Normalization & Audit│  (Mathematical unit conversion + dual-scale linear/log EMD & JSD unit filtering)
 └──────────────┬───────────────┘
                │
                ▼
 ┌──────────────────────────────┐
 │ 3. Reshaping & Aggregation   │  (Long-to-wide pivot per person_id, measurement_date & visit_occurrence_id)
 └──────────────┬───────────────┘
                │
                ▼
 ┌──────────────────────────────┐
 │ 4. Semantic Clustering       │  (SapBERT embeddings + Agglomerative Clustering of synonymous lab names)
 └──────────────┬───────────────┘
                │
                ▼
 ┌──────────────────────────────┐
 │ 5. Cluster Validation & Merge│  (Graph-connectivity splitting via overlap, EMD & JSD + prioritized coalescing)
 └──────────────┬───────────────┘
                │
                ▼
 ┌──────────────────────────────┐
 │ 6. Outlier & Entropy Filter  │  (5th–95th percentile trimming + Shannon perplexity & sample thresholding)
 └──────────────────────────────┘
```

---

## 🧪 Experimental Design

### **Experiment 1: The Correlation Hierarchy** (`Correlations tests.ipynb` & `look at correlations results.ipynb`)
* **Goal:** Quantify the yield of biological relationships discovered exclusively through non-monotonic metrics ($\text{dCor}$) vs. linear ($r$) and monotonic ($\rho$, $\tau$) metrics under Bonferroni-adjusted significance and composite quality scoring.
* **Deep-Dive Analysis (`look at correlations results.ipynb`):** Embeds Experiment 1's linearly, monotonically, and non-monotonically correlated lab tests using **SapBERT** (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) and computes pairwise cosine distances to identify the closest linear/monotonic tests for each non-monotonic finding—distinguishing genuinely novel biological relationships from semantic or assay variants of already-known linear/monotonic markers.

### **Experiment 2: Multi-Method Consensus Evaluation** (`Multi-Method Consensus Evaluation.ipynb`)
* **Goal:** Evaluate cross-method agreement across five non-monotonic statistical metrics ($\text{dCor}$, $\text{MIC}$, $\text{TIC}$, $\xi$, Hoeffding's $D$) and nine tree-based XAI attribution metrics (XGBoost, CatBoost, LightGBM native importances + SHAP values) using Z-score and mean-rank consensus to isolate high-confidence non-linear associations.

### **Experiment 3: Statistical Feature Selection for Machine Learning** (`Statistical Feature Selection.ipynb`)
* **Goal:** Benchmark `XGBoost`, `CatBoost`, and `LightGBM` regression performance ($\text{RMSE}$, $\text{MAE}$, $R^2$) using statistical correlation categories as upstream feature selection filters across four regimes:
  1. **Full Unfiltered Set** (Complete post-QC feature space)
  2. **Linear Only** ($r$)
  3. **Linear + Monotonic** ($r$, $\rho$, $\tau$)
  4. **Statistically Significant Set** (Union of linear, monotonic, and multi-metric non-monotonic hits)

---

## ⚙️ Environment & Setup

To replicate the execution environment locally or within an *All of Us* Jupyter instance:

```bash
# Clone the repository (or add [https://github.com/lior0110/AoU_connection_discovery.git](https://github.com/lior0110/AoU_connection_discovery.git) in the Workbench Apps section)
git clone [https://github.com/lior0110/AoU_connection_discovery.git](https://github.com/lior0110/AoU_connection_discovery.git)
cd AoU_connection_discovery

# Create and activate the conda environment
conda env create -f lior_XAI_env.yaml
conda activate lior_XAI_env
```

---

## 🚀 Execution Order

To run the complete pipeline sequentially:

1. **`get single lab data with cleaning.ipynb`**: Query BigQuery for anchor lab co-occurrences, standardize units, audit unit distributions via dual-scale EMD/JSD, and pivot to wide Parquet tables.
2. **`columns semantic clustering.ipynb`**: Generate SapBERT embeddings for lab column names and produce candidate semantic clusters.
3. **`data cleaning 1.ipynb`**: Validate and split candidate clusters using distributional compatibility graphs, coalesce merged columns, and filter low-perplexity features.
4. **`Correlations tests.ipynb`**: Run **Experiment 1** to classify linear, monotonic, non-monotonic, and uncorrelated lab tests, generate KDE plots, and export summary workbooks.
5. **`look at correlations results.ipynb`**: Inspect **Experiment 1** results in detail by mapping each non-monotonic discovery to its nearest linear and monotonic lab tests in SapBERT embedding space.
6. **`Multi-Method Consensus Evaluation.ipynb`**: Run **Experiment 2** to compute extended non-monotonic statistics, train GBDT models, extract SHAP/native importances, and evaluate consensus rankings.
7. **`Statistical Feature Selection.ipynb`**: Run **Experiment 3** to compare ML predictive performance across the four statistical feature-selection subsets.

---

## 🔐 Data Privacy & Compliance

This workspace code interacts with the **All of Us Research Program** EHR dataset.
- All individual-level data resides within the secure *All of Us* Researcher Workbench environment.
- No individual-level data, Protected Health Information (PHI), or Personally Identifiable Information (PII) is exported or included in this repository.
- All reported outputs conform to the *All of Us* Data User Code of Conduct guidelines regarding cell counts and aggregation.
