# 🍼 NourishV — Pediatric Malnutrition Risk Prediction

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](#)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%202.x-orange?logo=scikit-learn&logoColor=white)](#)
[![Flutter Optimized](https://img.shields.io/badge/Mobile-Zero--Dependency%20JSON-02569B?logo=flutter&logoColor=white)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](#)

**NourishV** is a machine learning pipeline designed to identify the risk of early childhood malnutrition. Built with **51 specialized features** covering dietary, biological, maternal, and socio-economic markers (anchored to **NFHS-5 Maharashtra Baselines**), it generates synthetic clinical profiles and trains an XGBoost classifier capable of detecting complex, non-linear risk factors like the "Urban Illusion" and "Delayed Weaning Crises".

Most importantly, the pipeline **compiles the trained decision trees into a pure JSON format**, allowing zero-dependency, offline inference directly on mobile devices (like a Flutter app for ASHA workers).

---

## 🗺️ The ML Pipeline

```mermaid
flowchart LR
    subgraph Python Environment
        A[Preprocessing & SMOTE] --> B(XGBoost Training)
        B --> C[Optimal Threshold\nSelection]
        B --> D[Evaluation\nROC/PR AUC]
        C --> E([JSON Model Export])
    end

    subgraph Flutter / Dart
        E --> F((Local JSON\nParsing))
        G[Offline Patient\nData] --> F
        F --> H{Tree Traversal\n& Sigmoid}
        H --> I(((HIGH / LOW\nRisk Warning)))
    end

    classDef python fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px;
    classDef export fill:#e3f2fd,stroke:#1e88e5,stroke-width:2px;
    classDef dart fill:#e8f5e9,stroke:#43a047,stroke-width:2px;
    classDef alert fill:#ffebee,stroke:#e53935,stroke-width:2px,color:#d32f2f,font-weight:bold;

    class B python;
    class E export;
    class H dart;
    class I alert;
```

1. **Synthetic Data Generation**: Simulates 15,000 highly correlated clinical profiles using NFHS-5 baselines and injected clinical anomalies/overrides.
2. **Preprocessing**: Label encoding, Train/Val/Test splits (70/15/15), and SMOTE oversampling.
3. **Training & Tuning**: Trains a 600-estimator XGBoost Classifier with Early Stopping and evaluates against Youden's J statistic for an optimal clinical threshold.
4. **Mobile Export**: Extracts the booster base score, decision tree structures, and feature maps, packaging them into a lightweight JSON file for native parsing in mobile frameworks.

---

## ✨ Key Features

* **🩺 Biological Priorities Over Wealth**: The model is penalized and weighted so that actual biological drivers (infection spirals, terrible diets, maternal anemia) correctly override lazy correlations like "high income = healthy".
* **📱 Zero-Dependency Mobile Deployment**: The model exports as `xgboost_mobile_model.json`. By writing a simple ~100-line JSON-tree traversal algorithm in Dart/Flutter, the mobile app performs inference **offline without TFLite or internet connectivity**.
* **🔍 Clinical Overrides ("The Black Swans")**:
    * **The Urban Illusion**: Wealthy, pipe-water households where the child eats exclusively nutrient-deficit junk food.
    * **The Infection Spiral**: Safe households where acute onset of fever, severe diarrhea, and parasite infections trigger sudden high-risk weight loss.
    * **Delayed Weaning Crisis**: Children >12 months still relying entirely on breastmilk with zero dietary frequency or solid food diversity.

---

## 🔬 Feature Space (51 Parameters)

The model is trained on a robust feature space spanning four critical pillars dimensions:

| Pillar | Features Included |
|---|---|
| **Early Childhood Biology** | Age, gender, birth weight, gestation term, recent weight loss |
| **Maternal Health & Diet** | Mother's age, BMI, anemia status, education, maternal diet score, folic acid |
| **Child Feeding & Diet** | Exclusive breastfeeding, feeding frequency, bottle feeding, diet diversity score (7 groups), junk food, protein intake |
| **WASH & Socio-Economics** | Water source/treatment, sanitation type, open defecation, handwashing, income, family size, recent diarrhea/fever, parasite infections |

## 📂 Project Structure
```text
.
├── MalnutritionRiskPrediction.py     # Main ML Pipeline Script
├── MalnutritionRiskPrediction.ipynb  # Jupyter Notebook Version
├── .gitignore                        # Standard Python/Data gitignore
├── README.md                         # Documentation
├── ml_pipeline_diagram.png           # Flowchart Image
├── docs/                             # Additional Articles & Posts
│   ├── GITHUB_POST.md
│   └── LINKEDIN_POST.md
├── tests/                            # Specific Scenario Tests
│   ├── run_test_rural.py             # 5 Rural Test Cases
│   ├── run_test_urban.py             # 5 Urban Test Cases
│   ├── run_test_mid_scale.py         # Mid-Risk Margin Tests
│   └── run_test_7.py                 # Isolated specific test
└── utils/
    └── find_mid_risk_cases.py        # Helper to brute-force specific probabilities
```

---

## 🚀 Getting Started

### Prerequisites
* Python 3.8+
* `xgboost`, `pandas`, `scikit-learn`, `imblearn`, `joblib`, `matplotlib`

### Running the Pipeline
Run the main script or open the Jupyter Notebook to execute the entire end-to-end pipeline. It will automatically generate data, train the model, plot the ROC/PR curves, and generate the mobile export files.
```bash
python MalnutritionRiskPrediction.py
```

### Generated Artifacts
After running the pipeline, you will see the following generated files:
* **`malnutrition_synthetic_dataset.csv`**: The 15,000 generated training rows.
* **`malnutrition_xgb_model.json`**: The standard XGBoost saved model.
* **`xgboost_mobile_model.json`**: **⭐ The core export for the Flutter App.** Contains the trees, threshold, and base score.
* **`malnutrition_model_artifacts.pkl`**: Label Encoders and feature column orders.
* **`malnutrition_model_report.png`**: Visual evaluation report (ROC/PR curves, feature importance).

### Testing Edge Cases
The repository includes isolated scripts to test exactly how the model behaves under edge-case stress:

```bash
# Tests 5 nuanced Rural scenarios (Resilient Mother, Teenage Risk, etc.)
python tests/run_test_rural.py

# Tests 5 nuanced Urban scenarios (Urban Illusion, Infection Spiral, etc.)
python tests/run_test_urban.py
```

---

## 📱 How Mobile Inference Works

We bypass heavy on-device ML libraries (like TensorFlow Lite) by extracting the pure tree structures into `xgboost_mobile_model.json`. The Flutter app simply parses the JSON, walks through each decision tree using the patient's data, sums up the leaf values, applies a base score, and passes the result through a Sigmoid function to generate the final Risk Probability between 0-100%.

If the probability exceeds the statically baked optimal threshold (e.g., 48%), the ASHA worker is immediately notified with a **HIGH RISK** warning.

---

*Developed by the NourishV Team for rapid, offline pediatric screening.*
# NourishV-Pediatric-Malnutrition-Risk-Prediction
