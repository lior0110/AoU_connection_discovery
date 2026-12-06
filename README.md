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

Using **HbA1c** and **Insulin** as initial anchor target analytes, this project maps systemic, non-linear connections across broader laboratory test panels within the *All of Us* Electronic Health Record (EHR) database, validating non-monotonic discoveries through both multi-method consensus and semantic literature embedding proximity.

---

## 📁 Repository Structure

```text
AoU_connection_discovery/
│
├── results/                                      # Output directory for Excel reports, CSVs, and diagnostic KDE plots
├── .gitignore                                    # Git exclusion rules
├── Helper_Functions.py                           # Central utility library (unit audit, EMD/JSD, perplexity, plotting, ML/SHAP)
├── lior_XAI_env.yaml                             # Conda environment definition
│
├── Initial_data_gathering.ipynb                  # Step 1: BigQuery extraction, unit math normalization, dual-scale audit & wide pivot
├── columns semantic clustering.ipynb             # Step 2: SapBERT/MedEmbed embedding & agglomerative clustering of lab names
├── Clusters checking and consolidation.ipynb     # Step 3: Graph-based EMD/JSD cluster validation, splitting & column merging
│
├── Experiment_1.ipynb                            # Step 4: The Correlation Hierarchy (Pearson, Spearman, Kendall, dCor)
├── look at correlations results.ipynb            # Step 5: Deep-dive semantic analysis of Experiment 1 non-monotonic findings via SapBERT
├── Experiment_2.ipynb                            # Step 6: Multi-Method Consensus Evaluation (5 non-monotonic stats + GBDT/SHAP XAI)
└── Experiment_3.ipynb                            # Step 7: Statistical Feature Selection for Machine Learning across 4 feature regimes
```

---

## 📐 Methodological Framework

### 1. Statistical Correlation Metrics

We assess continuous lab associations across three levels of dependency (applying Bonferroni multiple-testing correction and data-quality/perplexity weighting):

- **Linear:** Pearson Correlation ($r$)
- **Monotonic:**
  - Spearman Rank Correlation ($\rho$)
  - Kendall Rank Correlation ($\tau$)
- **Non-Monotonic / Complex:**
  - Distance Correlation ($\text{dCor}$)
  - Maximal Information Coefficient ($\text{MIC}$)
  - Total Information Coefficient ($\text{TIC}$)
  - Chatterjee’s Rank Correlation ($\xi$)
  - Hoeffding’s $D$

### 2. Explainable AI & Machine Learning

To benchmark non-linear feature importance against statistical metrics and evaluate predictive utility, we utilize:

- **Gradient Boosted Decision Trees:**
  - **XGBoost:** Weight, Gain, and Cover Importance
  - **CatBoost:** PredictionValuesChange
  - **LightGBM:** Split and Gain Importance
- **Model-Agnostic Explainability:**
  - **SHAP (SHapley Additive exPlanations):** TreeExplainer mean absolute attribution values

---

## 🛠 Data Processing Pipeline

```
       [ All of Us EHR Data (BigQuery) ]
                       │
                       ▼
 ┌────────────────────────────────────────────┐
 │ 1. Anchor Extraction & Unit Harmonization  │  (Regex matching for HbA1c/Insulin + mathematical unit conversions)
 └─────────────────────┬──────────────────────┘
                       │
                       ▼
 ┌────────────────────────────────────────────┐
 │ 2. Dual-Scale Unit Auditing & Wide Pivot   │  (Linear & Log EMD/JSD unit verification + person/date/visit aggregation)
 └─────────────────────┬──────────────────────┘
                       │
                       ▼
 ┌────────────────────────────────────────────┐
 │ 3. Semantic Name Clustering                │  (SapBERT embeddings + Agglomerative Clustering)
 └─────────────────────┬──────────────────────┘
                       │
                       ▼
 ┌────────────────────────────────────────────┐
 │ 4. Graph Validation & Cluster Merging      │  (Pairwise overlap + EMD/JSD graph splitting & coalescing)
 └─────────────────────┬──────────────────────┘
                       │
                       ▼
 ┌────────────────────────────────────────────┐
 │ 5. Quantile & Perplexity Filtering         │  (5th–95th percentile outlier trimming & Shannon perplexity thresholding)
 └────────────────────────────────────────────┘
```

---

## 🧪 Experimental Design

### **Experiment 1: The Correlation Hierarchy (`Experiment_1.ipynb`)**
* **Goal:** Quantify the yield of novel biological relationships discovered exclusively through non-monotonic Distance Correlation ($\text{dCor}$) versus linear ($r$) and monotonic ($\rho$, $\tau$) metrics, exporting ranked tables and 2D KDE plots.
* **Deep-Dive Follow-Up (`look at correlations results.ipynb`):** Embeds the discovered laboratory test names using **SapBERT** (`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`) and computes cosine distances between non-monotonic findings and known linear/monotonic correlates to identify the closest biologically related biomarkers for each non-monotonic discovery.

### **Experiment 2: Multi-Method Consensus Evaluation (`Experiment_2.ipynb`)**
* **Goal:** Evaluate cross-method agreement across five non-monotonic statistical metrics ($\text{dCor}$, $\text{MIC}$, $\text{TIC}$, $\xi$, $D$) and nine tree-based XAI attribution metrics (XGBoost, CatBoost, LightGBM, and SHAP) using Z-score and mean-rank consensus frameworks to isolate high-confidence non-linear associations.

### **Experiment 3: Feature Selection for Machine Learning (`Experiment_3.ipynb`)**
* **Goal:** Benchmark statistical correlation metrics as upstream feature selection filters for XGBoost, CatBoost, and LightGBM regression models across four feature regimes:
  1. **Full Unfiltered Set** (Complete feature space)
  2. **Linear Only** ($r$)
  3. **Linear + Monotonic** ($r$, $\rho$, $\tau$)
  4. **Statistically Significant Set** (Union of linear, monotonic, and multi-metric non-monotonic correlates)

---

## ⚙️ Environment & Setup

To replicate the execution environment locally or within the *All of Us* Researcher Workbench:

```bash
# Clone the repository (or add https://github.com/lior0110/AoU_connection_discovery.git in the Workbench apps section)
git clone https://github.com/lior0110/AoU_connection_discovery.git
cd AoU_connection_discovery

# Create and activate the conda environment
conda env create -f lior_XAI_env.yaml
conda activate lior_XAI_env
```

---

## 🚀 Execution Order

To run the complete pipeline sequentially:

1. **`Initial_data_gathering.ipynb`**: Query BigQuery for anchor lab co-occurrences, standardize units, audit unit distributions across linear/log scales, and save wide/long Parquet files.
2. **`columns semantic clustering.ipynb`**: Generate SapBERT semantic embeddings for lab test names and group synonymous tests via agglomerative clustering.
3. **`Clusters checking and consolidation.ipynb`**: Validate candidate clusters using empirical EMD/JSD graph connectivity, split incompatible units/distributions, merge validated columns, and filter low-perplexity features.
4. **`Experiment_1.ipynb`**: Run the hierarchical correlation screen ($r$, $\rho$, $\tau$, $\text{dCor}$) and export Excel summaries and KDE plots.
5. **`look at correlations results.ipynb`**: Perform SapBERT semantic proximity analysis on Experiment 1's non-monotonic discoveries against linear and monotonic correlates.
6. **`Experiment_2.ipynb`**: Compute extended non-monotonic statistics ($\text{MIC}$, $\text{TIC}$, $\xi$, $D$), train GBDT models with SHAP explanations, and evaluate cross-method consensus.
7. **`Experiment_3.ipynb`**: Compare GBDT predictive performance (RMSE, MAE, $R^2$) across the four statistical feature-selection subsets.

---

## 🔐 Data Privacy & Compliance

This workspace code interacts with the **All of Us Research Program** EHR dataset.
- All individual-level data resides within the secure *All of Us* Researcher Workbench environment.
- No individual-level data, Protected Health Information (PHI), or Personally Identifiable Information (PII) is exported or included in this repository.
- All reported outputs conform to the *All of Us* Data User Code of Conduct guidelines regarding cell counts and aggregation.