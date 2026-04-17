"""
Malnutrition Risk Prediction — Synthetic Data Generation + XGBoost Training Pipeline
Anchored to NFHS-5 Maharashtra State Baselines
Author: Nourish V Team
"""

import numpy as np
import pandas as pd
import joblib
import json
import warnings

from scipy.special import expit                  
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    RocCurveDisplay, PrecisionRecallDisplay,
    roc_curve
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
np.random.seed(42)
N = 15_000   # synthetic rows


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — NFHS-5 MAHARASHTRA BASELINES
# ─────────────────────────────────────────────────────────────────────────────

BASELINES = {
    "exclusive_bf_rate":           0.61,   
    "low_birth_weight_rate":       0.16,   
    "preterm_rate":                0.12,
    "maternal_anemia_rate":        0.48,   
    "teenage_mother_rate":         0.09,
    "low_mother_bmi_rate":         0.30,   
    "low_diet_diversity_rate":     0.52,
    "open_defecation_rate":        0.18,
    "unprotected_water_rate":      0.22,
    "no_water_treatment_rate":     0.55,
    "below_poverty_line_rate":     0.35,
    "rural_rate":                  0.55,
    "no_healthcare_access_rate":   0.28,
    "recent_diarrhea_rate":        0.09,
    "recent_fever_rate":           0.17,
    "parasite_infection_rate":     0.11,
    "incomplete_vaccination_rate": 0.24,
    "malnutrition_outcome_rate":   0.25,
}

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — HELPER UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def _safe_prob(p: float) -> float:
    return float(np.clip(p, 0.01, 0.99))

def _safe_cat_probs(arr) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    arr = np.clip(arr, 0.0, None)
    total = arr.sum()
    if total == 0:
        arr = np.ones_like(arr)
    return arr / arr.sum()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — PROBABILISTIC CORRELATED DATA GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

def generate_row() -> dict:
    B = BASELINES
    sev = float(np.random.beta(2, 5))

    child_age_months = int(np.random.uniform(0, 60))
    gender = int(np.random.binomial(1, 0.51))   

    preterm = int(np.random.binomial(1, _safe_prob(B["preterm_rate"] + 0.15 * sev)))
    birth_weight = float(np.clip(np.random.normal(2.8 - 0.5 * preterm - 0.3 * sev, 0.4), 0.8, 4.5))
    low_birth_weight = int(birth_weight < 2.5)
    recent_weight_loss = int(np.random.binomial(1, _safe_prob(0.05 + 0.25 * sev)))

    mother_age = int(np.clip(np.random.normal(25 - 5 * sev, 4), 16, 45))
    teenage_mother = int(mother_age < 20)

    mother_bmi = float(np.clip(np.random.normal(22 - 5 * sev, 2.5), 14.0, 35.0))
    mother_anemia = int(np.random.binomial(1, _safe_prob(B["maternal_anemia_rate"] + 0.30 * sev - 0.10 * (mother_bmi > 22))))
    
    mother_education = int(np.random.choice([0, 1, 2, 3], p=_safe_cat_probs([0.10 + 0.30 * sev, 0.25, 0.40 - 0.15 * sev, 0.25 - 0.15 * sev])))
    maternal_diet_score = int(np.clip(np.random.normal(4 - 3 * sev, 1.2), 0, 7))
    iron_folic_intake = int(np.random.binomial(1, _safe_prob(0.70 - 0.40 * sev)))
    maternal_calorie_intake = float(np.clip(np.random.normal(1900 - 500 * sev, 200), 900, 3000))

    exclusive_bf_prob = (B["exclusive_bf_rate"] - 0.15 * mother_anemia - 0.15 * sev + 0.05 * (mother_education >= 2))
    exclusive_bf = int(np.random.binomial(1, _safe_prob(exclusive_bf_prob)) if child_age_months <= 6 else 0)
    breastfeeding_duration = int(np.clip(np.random.normal(14 - 6 * sev, 4), 0, 24))
    complementary_food_start_age = int(np.clip(np.random.normal(7 + 3 * sev, 2), 3, 18))   
    feeding_frequency = int(np.clip(np.random.normal(4 - 2 * sev, 0.8), 1, 8))
    bottle_feeding = int(np.random.binomial(1, _safe_prob(0.15 + 0.20 * sev)))

    diet_probs = {
        "diet_grains_roots":     0.95 - 0.10 * sev,
        "diet_pulses_nuts":      0.80 - 0.30 * sev,
        "diet_dairy":            0.70 - 0.40 * sev,
        "diet_flesh_foods":      0.55 - 0.40 * sev,
        "diet_eggs":             0.60 - 0.35 * sev,
        "diet_vitA_rich":        0.60 - 0.30 * sev,
        "diet_other_fruits_veg": 0.65 - 0.30 * sev,
    }
    diet_flags = {k: int(np.random.binomial(1, _safe_prob(v))) for k, v in diet_probs.items()}
    dietary_diversity_score = sum(diet_flags.values())

    protein_intake_level = 2 if dietary_diversity_score >= 5 else 1 if dietary_diversity_score >= 3 else 0
    junk_food_frequency = int(np.clip(np.random.poisson(1 + 2 * sev), 0, 7))
    micronutrient_supplements = int(np.random.binomial(1, _safe_prob(0.50 - 0.35 * sev)))

    water_source = int(np.random.choice([0, 1, 2], p=_safe_cat_probs([0.05 + 0.15 * sev, 0.17 + 0.15 * sev, 0.78 - 0.30 * sev])))
    water_treatment = int(np.random.binomial(1, _safe_prob(0.45 - 0.30 * sev - 0.15 * (water_source == 0))))
    sanitation_type = int(np.random.choice([0, 1, 2], p=_safe_cat_probs([B["open_defecation_rate"] + 0.20 * sev, 0.35, 0.47 - 0.20 * sev])))
    handwashing = int(np.random.binomial(1, _safe_prob(0.60 - 0.35 * sev)))
    open_defecation = int(sanitation_type == 0)

    household_income = float(np.clip(np.random.lognormal(mean=10.0 - 1.5 * sev, sigma=0.6), 3000, 150_000))
    family_size = int(np.clip(np.random.poisson(4 + 3 * sev), 2, 12))
    number_of_children = int(np.clip(np.random.poisson(1.5 + 2 * sev), 1, 8))
    food_security = int(np.random.choice([0, 1, 2], p=_safe_cat_probs([0.10 + 0.35 * sev, 0.30, 0.60 - 0.35 * sev])))
    rural_urban = int(np.random.binomial(1, _safe_prob(B["rural_rate"] + 0.10 * sev)))
    healthcare_access = int(np.random.binomial(1, _safe_prob(0.72 - 0.40 * sev + 0.10 * (rural_urban == 0))))

    wash_score = (water_source / 2.0 + water_treatment + handwashing) / 3.0
    recent_diarrhea = int(np.random.binomial(1, _safe_prob(B["recent_diarrhea_rate"] + 0.25 * (1 - wash_score))))
    recent_fever = int(np.random.binomial(1, _safe_prob(B["recent_fever_rate"] + 0.15 * sev)))
    illness_days = int(np.clip(np.random.poisson(2 + 8 * sev + 4 * recent_diarrhea + 3 * recent_fever), 0, 14))
    vaccination_status = int(np.random.choice([0, 1, 2], p=_safe_cat_probs([0.05 + 0.15 * sev, 0.19 + 0.09 * sev, 0.76 - 0.24 * sev])))
    parasite_infection = int(np.random.binomial(1, _safe_prob(B["parasite_infection_rate"] + 0.20 * (1 - wash_score))))

    illness_burden_score = illness_days + 3 * parasite_infection + 2 * recent_diarrhea
    maternal_risk_score = (int(mother_bmi < 18.5) * 2 + mother_anemia + max(0, 3 - maternal_diet_score) + int(iron_folic_intake == 0))
    feeding_risk_score = (int(exclusive_bf == 0 and child_age_months <= 6) + int(complementary_food_start_age < 4 or complementary_food_start_age > 8) + max(0, 3 - feeding_frequency) + bottle_feeding)
    socio_risk_score = (int(food_security == 0) * 3 + open_defecation * 2 + int(healthcare_access == 0) + int(household_income < 8000))
    calorie_per_meal = float(maternal_calorie_intake / max(feeding_frequency, 1)) 


# ── 8.5 ANOMALY INJECTION (The "Black Swan" Training Data) ────────────
    # Force the model to see contradictions so it stops using wealth as a lazy shortcut.
    anomaly_dice = np.random.random()
    
    if anomaly_dice < 0.05:
        # Force: The Urban Illusion (Rich but terrible diet)
        household_income = float(np.random.uniform(40000, 150000))
        dietary_diversity_score = int(np.random.choice([1, 2]))
        protein_intake_level = 0
        junk_food_frequency = int(np.random.randint(4, 8))
        
    elif anomaly_dice < 0.10:
        # Force: The Infection Spiral (Rich but acute severe illness)
        household_income = float(np.random.uniform(30000, 100000))
        illness_days = int(np.random.randint(10, 15))
        recent_diarrhea = 1
        recent_weight_loss = 1
        
    elif anomaly_dice < 0.15:
        # Force: The Delayed Weaning Crisis (Old child, no solids)
        child_age_months = int(np.random.randint(12, 24))
        complementary_food_start_age = child_age_months
        exclusive_bf = 0
        dietary_diversity_score = 1
# ── 9. TARGET VARIABLE GENERATION (BIOLOGY > WEALTH) ───────────────
    # Downgrade the weight of poverty (sev) and massively upgrade biological drivers
    latent_risk = (
        0.10 * sev                                       # Downgraded: Poverty alone doesn't cause malnutrition
        + 0.30 * (1 - dietary_diversity_score / 7)       # Upgraded: Diet is the #1 direct driver
        + 0.15 * mother_anemia                            
        + 0.15 * int(mother_bmi < 18.5)                  
        + 0.15 * (illness_days / 14)                     # Upgraded: Illness blocks absorption
        + 0.10 * open_defecation                          
        + 0.08 * low_birth_weight                         
        + 0.08 * (1 - vaccination_status / 2)            
        + 0.05 * int(food_security == 0)                 
        + 0.05 * int(water_source == 0)                  
        + 0.05 * (1 - maternal_diet_score / 7)           
        + 0.05 * parasite_infection                       
        - 0.08 * exclusive_bf                             
        - 0.05 * (mother_education >= 2)                 
        - 0.05 * micronutrient_supplements               
    )
# ── CLINICAL OVERRIDES (Non-Linear Biological Realities) ──
    
    # 1. The "Rich but Reckless" Penalty (Neonatal risk)
    if child_age_months < 6 and exclusive_bf == 0:
        latent_risk += 0.45  
        
    # 2. The "Maternal Timebomb" Penalty
    if mother_bmi < 17.0 and mother_anemia == 1:
        latent_risk += 0.35  

    # 3. The "Acute Infection" Penalty (FIXED FOR TEST 1)
    # Severe prolonged illness + weight loss causes malnutrition regardless of wealth or diet.
    if illness_days >= 10 and recent_weight_loss == 1:
        latent_risk += 0.50

    # 4. The "Urban Illusion" Penalty (Wealthy but starving of nutrients)
    if junk_food_frequency >= 4 and protein_intake_level == 0:
        latent_risk += 0.40

    # 5. The "Weaning Crisis" Penalty (High mortality transition period)
    if 6 <= child_age_months <= 12 and recent_diarrhea == 1 and bottle_feeding == 1:
        latent_risk += 0.40

    # 6. The "Delayed Weaning" Penalty (FIXED FOR TEST 2)
    # Child is way past weaning age but eating no diverse solid foods.
    if child_age_months >= 9 and dietary_diversity_score <= 1:
        latent_risk += 0.45

    # 8% random noise to simulate genetics/unobserved factors
    noise = np.random.normal(0, 0.08)

    # Convert to probability using overflow-safe sigmoid
    risk_probability = float(np.clip(expit(5.0 * (latent_risk - 0.35) + noise), 0.01, 0.99))
    future_malnutrition_risk = int(risk_probability > 0.50)

    # ── Assemble row ──────────────────────────────────────────────────────
    return {
        "child_age_months":             child_age_months,
        "gender":                       gender,
        "birth_weight":                 round(birth_weight, 2),
        "low_birth_weight":             low_birth_weight,
        "gestation_term":               preterm,
        "recent_weight_loss":           recent_weight_loss,
        "mother_age":                   mother_age,
        "teenage_mother":               teenage_mother,
        "mother_bmi":                   round(mother_bmi, 1),
        "mother_anemia":                mother_anemia,
        "mother_education":             mother_education,
        "maternal_diet_score":          maternal_diet_score,
        "iron_folic_intake":            iron_folic_intake,
        "maternal_calorie_intake":      round(maternal_calorie_intake, 1),
        "exclusive_bf":                 exclusive_bf,
        "breastfeeding_duration":       breastfeeding_duration,
        "complementary_food_start_age": complementary_food_start_age,
        "feeding_frequency":            feeding_frequency,
        "bottle_feeding":               bottle_feeding,
        **diet_flags,
        "dietary_diversity_score":      dietary_diversity_score,
        "protein_intake_level":         protein_intake_level,
        "junk_food_frequency":          junk_food_frequency,
        "micronutrient_supplements":    micronutrient_supplements,
        "water_source":                 water_source,
        "water_treatment":              water_treatment,
        "sanitation_type":              sanitation_type,
        "handwashing":                  handwashing,
        "open_defecation":              open_defecation,
        "household_income":             round(household_income, 0),
        "family_size":                  family_size,
        "number_of_children":           number_of_children,
        "food_security":                food_security,
        "rural_urban":                  rural_urban,
        "healthcare_access":            healthcare_access,
        "recent_diarrhea":              recent_diarrhea,
        "recent_fever":                 recent_fever,
        "illness_days":                 illness_days,
        "vaccination_status":           vaccination_status,
        "parasite_infection":           parasite_infection,
        "illness_burden_score":         illness_burden_score,
        "maternal_risk_score":          maternal_risk_score,
        "feeding_risk_score":           feeding_risk_score,
        "socio_risk_score":             socio_risk_score,
        "calorie_per_meal":             round(calorie_per_meal, 1), 
        "risk_probability":             round(risk_probability, 4),
        "future_malnutrition_risk":     future_malnutrition_risk,
    }
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — GENERATE DATASET
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 65)
print("  MALNUTRITION RISK PREDICTION — SYNTHETIC DATA PIPELINE  v2.0")
print("=" * 65)
print(f"\n[1/6] Generating {N:,} synthetic records …")

records = [generate_row() for _ in range(N)]
df = pd.DataFrame(records)

print(f"      Dataset shape    : {df.shape}")
print(f"      Prevalence (y=1) : {df['future_malnutrition_risk'].mean():.1%}")
print(f"      Columns          : {df.shape[1]}")

df.to_csv("malnutrition_synthetic_dataset.csv", index=False)
print("      Saved → malnutrition_synthetic_dataset.csv")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

print("\n[2/6] Preprocessing …")

TARGET    = "future_malnutrition_risk"
DROP_COLS = ["risk_probability"]   

FEATURE_COLS = [c for c in df.columns if c not in [TARGET] + DROP_COLS]

X = df[FEATURE_COLS].copy()
y = df[TARGET].copy()

CAT_COLS = [
    "water_source", "sanitation_type", "food_security",
    "vaccination_status", "mother_education", "protein_intake_level",
]
ENCODERS: dict = {}
for col in CAT_COLS:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    ENCODERS[col] = le

joblib.dump(
    {"encoders": ENCODERS, "feature_cols": FEATURE_COLS},
    "malnutrition_model_artifacts.pkl",
)
print("      Artifacts saved → malnutrition_model_artifacts.pkl")

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)
print(f"      Train : {len(X_train):,}  |  Val : {len(X_val):,}  |  Test : {len(X_test):,}")

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — XGBOOST TRAINING
# ─────────────────────────────────────────────────────────────────────────────

print("\n[3/6] Training XGBoost model …")

# Early stopping is natively declared here in the constructor params
MODEL_PARAMS = dict(
    n_estimators      = 600,
    max_depth         = 6,
    learning_rate     = 0.05,
    subsample         = 0.80,
    colsample_bytree  = 0.80,
    min_child_weight  = 5,
    gamma             = 0.10,
    reg_alpha         = 0.10,
    reg_lambda        = 1.00,
    eval_metric       = "aucpr",
    verbosity         = 0,      
    random_state      = 42,
    n_jobs            = -1,
    early_stopping_rounds = 30, # Explicit definition for XGBoost 2.x API
)

model = xgb.XGBClassifier(**MODEL_PARAMS)

# Fit is kept clean of deprecated arguments
model.fit(
    X_train_bal, y_train_bal,
    eval_set=[(X_train_bal, y_train_bal), (X_val, y_val)],
    verbose=50
)

best_n = max(model.best_iteration + 1, 1)
print(f"      Best iteration : {model.best_iteration}  (trees used : {best_n})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — OPTIMAL THRESHOLD
# ─────────────────────────────────────────────────────────────────────────────

print("\n[4/6] Finding optimal classification threshold …")

val_probs  = model.predict_proba(X_val)[:, 1]
fpr_v, tpr_v, thresholds_v = roc_curve(y_val, val_probs)
youden_j   = tpr_v - fpr_v
best_idx   = int(np.argmax(youden_j))
OPTIMAL_THRESHOLD = float(thresholds_v[best_idx])
print(f"      Threshold (Youden's J on val set) : {OPTIMAL_THRESHOLD:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — EVALUATION 
# ─────────────────────────────────────────────────────────────────────────────

print("\n[5/6] Evaluating on held-out TEST set …")

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= OPTIMAL_THRESHOLD).astype(int)

roc_auc = roc_auc_score(y_test, y_prob)
pr_auc  = average_precision_score(y_test, y_prob)

print(f"\n  {'Metric':<34} {'Value':>8}")
print(f"  {'-'*44}")
print(f"  {'ROC-AUC':<34} {roc_auc:>8.4f}")
print(f"  {'PR-AUC  (Precision-Recall AUC)':<34} {pr_auc:>8.4f}")
print(f"  {'Threshold used (Youden J)':<34} {OPTIMAL_THRESHOLD:>8.4f}")
print(f"\n  Classification Report (threshold = {OPTIMAL_THRESHOLD:.3f}):\n")
print(classification_report(y_test, y_pred, target_names=["Normal", "At Risk"]))

# ── 5-Fold Stratified CV ──────────────────────────────────────────────────
print("\n  5-Fold Stratified Cross-Validation:")
print(f"  {'Fold':<6} {'ROC-AUC':>10} {'PR-AUC':>10}")
print(f"  {'-'*28}")

skf     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_roc  = []
cv_pr   = []

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    Xf_tr,  yf_tr  = X.iloc[tr_idx],  y.iloc[tr_idx]
    Xf_val, yf_val = X.iloc[val_idx], y.iloc[val_idx]

    Xf_tr_s, yf_tr_s = SMOTE(random_state=42).fit_resample(Xf_tr, yf_tr)

    # Strip early_stopping_rounds so the CV loop doesn't crash expecting an eval_set
    cv_params = {k: v for k, v in MODEL_PARAMS.items() if k != "early_stopping_rounds"}
    m = xgb.XGBClassifier(**{**cv_params, "n_estimators": best_n})
    m.fit(Xf_tr_s, yf_tr_s)

    fold_probs = m.predict_proba(Xf_val)[:, 1]
    fold_roc   = roc_auc_score(yf_val, fold_probs)
    fold_pr    = average_precision_score(yf_val, fold_probs)  

    cv_roc.append(fold_roc)
    cv_pr.append(fold_pr)
    print(f"  Fold {fold+1}  {fold_roc:>10.4f} {fold_pr:>10.4f}")

print(f"  {'-'*28}")
print(f"  {'Mean':<6} {np.mean(cv_roc):>10.4f} {np.mean(cv_pr):>10.4f}")
print(f"  {'Std':<6} {np.std(cv_roc):>10.4f} {np.std(cv_pr):>10.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — PLOTS 
# ─────────────────────────────────────────────────────────────────────────────

print("\n[6/6] Generating plots …")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Malnutrition Risk Prediction — Model Report", fontsize=14, fontweight="bold")

RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[0, 0], name="XGBoost")
axes[0, 0].plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random")
axes[0, 0].axvline(fpr_v[best_idx], color="orange", linestyle=":", label=f"Optimal threshold ({OPTIMAL_THRESHOLD:.2f})")
axes[0, 0].set_title(f"ROC Curve  (AUC = {roc_auc:.3f})")
axes[0, 0].legend(fontsize=8)

PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=axes[0, 1], name="XGBoost")
axes[0, 1].set_title(f"Precision-Recall Curve  (PR-AUC = {pr_auc:.3f})")
axes[0, 1].axhline(y_test.mean(), color="gray", linestyle="--", linewidth=0.8, label=f"Baseline prevalence ({y_test.mean():.2f})")
axes[0, 1].legend(fontsize=8)

imp = pd.Series(model.feature_importances_, index=FEATURE_COLS).nlargest(20)
imp.sort_values().plot(kind="barh", ax=axes[1, 0], color="steelblue")
axes[1, 0].set_title("Top 20 Feature Importances (gain)")
axes[1, 0].set_xlabel("Importance Score")

axes[1, 1].hist(y_prob[y_test == 0], bins=40, alpha=0.6, label="Normal",  color="steelblue")
axes[1, 1].hist(y_prob[y_test == 1], bins=40, alpha=0.6, label="At Risk", color="crimson")
axes[1, 1].axvline(OPTIMAL_THRESHOLD, color="orange", linestyle="--", linewidth=1.5, label=f"Threshold = {OPTIMAL_THRESHOLD:.2f}")
axes[1, 1].set_title("Risk Probability Distribution by True Class")
axes[1, 1].set_xlabel("Predicted Probability of Malnutrition")
axes[1, 1].set_ylabel("Count")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("malnutrition_model_report.png", dpi=150, bbox_inches="tight")
print("      Saved → malnutrition_model_report.png")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — END-TO-END INFERENCE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def predict_risk(profile: dict, threshold: float = OPTIMAL_THRESHOLD) -> dict:
    artifacts     = joblib.load("malnutrition_model_artifacts.pkl")
    saved_enc     = artifacts["encoders"]
    saved_feat    = artifacts["feature_cols"]

    row = {}
    for col in saved_feat:
        val = profile.get(col)
        if val is None:
            raise ValueError(f"Missing required feature in profile: '{col}'")
        if col in saved_enc:
            row[col] = int(saved_enc[col].transform([val])[0])
        else:
            row[col] = val

    df_in = pd.DataFrame([row])[saved_feat]
    prob  = float(model.predict_proba(df_in)[0][1])
    label = "HIGH RISK" if prob >= threshold else "LOW RISK"
    rec   = (
        "⚠  Flag for ASHA worker — initiate dietary counselling and supplement review."
        if prob >= threshold
        else "✓  Continue monitoring at next scheduled visit."
    )
    return {
        "risk_pct":       round(prob * 100, 1),
        "risk_label":     label,
        "recommendation": rec,
    }

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11 — INFERENCE DEMO
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("  INFERENCE DEMO — Prediction on a new RAW patient profile")
print("=" * 65)

demo_profile = {
    "child_age_months":             18,
    "gender":                        1,
    "birth_weight":                2.1,    
    "low_birth_weight":              1,
    "gestation_term":                1,    
    "recent_weight_loss":            1,
    "mother_age":                   19,    
    "teenage_mother":                1,
    "mother_bmi":                 16.2,    
    "mother_anemia":                 1,
    "mother_education":              0,    
    "maternal_diet_score":           1,
    "iron_folic_intake":             0,
    "maternal_calorie_intake":    1150.0,
    "exclusive_bf":                  0,
    "breastfeeding_duration":        3,
    "complementary_food_start_age":  3,    
    "feeding_frequency":             2,    
    "bottle_feeding":                1,
    "diet_grains_roots":             1,
    "diet_pulses_nuts":              0,
    "diet_dairy":                    0,
    "diet_flesh_foods":              0,
    "diet_eggs":                     0,
    "diet_vitA_rich":                0,
    "diet_other_fruits_veg":         0,
    "dietary_diversity_score":       1,
    "protein_intake_level":          0,
    "junk_food_frequency":           4,
    "micronutrient_supplements":     0,
    "water_source":                  0,    
    "water_treatment":               0,
    "sanitation_type":               0,    
    "handwashing":                   0,
    "open_defecation":               1,
    "household_income":           4200.0,
    "family_size":                   8,
    "number_of_children":            4,
    "food_security":                 0,    
    "rural_urban":                   1,
    "healthcare_access":             0,
    "recent_diarrhea":               1,
    "recent_fever":                  1,
    "illness_days":                 11,
    "vaccination_status":            0,    
    "parasite_infection":            1,
    "illness_burden_score":         11 + 3 * 1 + 2 * 1,   
    "maternal_risk_score":           2 + 1 + 2 + 1,        
    "feeding_risk_score":            1 + 1 + 1 + 1,        
    "socio_risk_score":              3 + 2 + 1 + 1,        
    "calorie_per_meal":           round(1150.0 / max(2, 1), 1),  
}

result = predict_risk(demo_profile)

print(f"\n  Child age          : {demo_profile['child_age_months']} months")
print(f"  Mother BMI         : {demo_profile['mother_bmi']}")
print(f"  Mother anemia      : {'Yes' if demo_profile['mother_anemia'] else 'No'}")
print(f"  Diet diversity     : {demo_profile['dietary_diversity_score']} / 7 food groups")
print(f"  Illness days       : {demo_profile['illness_days']}")
print(f"  WASH (water)       : Surface water, untreated, open defecation")
print(f"  Household income   : ₹{demo_profile['household_income']:,.0f} / month")
print(f"\n  ► Malnutrition Risk Forecast : {result['risk_pct']} %")
print(f"  ► Status : {result['risk_label']}")
print(f"  ► {result['recommendation']}")

model.save_model("malnutrition_xgb_model.json")
joblib.dump(OPTIMAL_THRESHOLD, "malnutrition_optimal_threshold.pkl")

# ── MOBILE-OPTIMIZED EXPORT (fixes Colab ↔ Mobile mismatch) ───────────────
booster = model.get_booster()
config = json.loads(booster.save_config())
base_score_raw = config['learner']['learner_model_param']['base_score']
base_score = float(str(base_score_raw).strip('[]'))

trees_raw = booster.get_dump(dump_format='json', with_stats=True)

mobile_export = {
    "base_score":    base_score,
    "num_trees":     len(trees_raw),
    "threshold":     OPTIMAL_THRESHOLD,
    "feature_names": FEATURE_COLS,
    "trees":         [json.loads(t) for t in trees_raw],
}

with open('xgboost_mobile_model.json', 'w') as f:
    json.dump(mobile_export, f)

print(f"\n  Model saved    → malnutrition_xgb_model.json")
print(f"  Mobile export  → xgboost_mobile_model.json  (base_score={base_score:.6f})")
print(f"  Threshold saved → malnutrition_optimal_threshold.pkl  ({OPTIMAL_THRESHOLD:.4f})")
print(f"  Encoders saved  → malnutrition_model_artifacts.pkl")
print("\n  Pipeline complete.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 12 — MOBILE VERIFICATION TEST CASES
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("  MOBILE VERIFICATION TEST CASES")
print("  Ammar: your Flutter app must match these exact percentages.")
print("=" * 65)

test_cases = {
    # ── TEST 1: Healthy child, everything ideal ──────────────────────
    "TEST_1_HEALTHY_CHILD": {
        "description": "Healthy 24-month child, educated mother, good diet, urban",
        "child_age_months":             24,
        "gender":                        0,
        "birth_weight":                3.4,
        "low_birth_weight":              0,
        "gestation_term":                0,
        "recent_weight_loss":            0,
        "mother_age":                   28,
        "teenage_mother":                0,
        "mother_bmi":                 22.5,
        "mother_anemia":                 0,
        "mother_education":              3,
        "maternal_diet_score":           6,
        "iron_folic_intake":             1,
        "maternal_calorie_intake":    2100.0,
        "exclusive_bf":                  0,
        "breastfeeding_duration":       18,
        "complementary_food_start_age":  6,
        "feeding_frequency":             4,
        "bottle_feeding":                0,
        "diet_grains_roots":             1,
        "diet_pulses_nuts":              1,
        "diet_dairy":                    1,
        "diet_flesh_foods":              1,
        "diet_eggs":                     1,
        "diet_vitA_rich":                1,
        "diet_other_fruits_veg":         1,
        "dietary_diversity_score":       7,
        "protein_intake_level":          2,
        "junk_food_frequency":           0,
        "micronutrient_supplements":     1,
        "water_source":                  2,
        "water_treatment":               1,
        "sanitation_type":               2,
        "handwashing":                   1,
        "open_defecation":               0,
        "household_income":          45000.0,
        "family_size":                   4,
        "number_of_children":            1,
        "food_security":                 2,
        "rural_urban":                   0,
        "healthcare_access":             1,
        "recent_diarrhea":               0,
        "recent_fever":                  0,
        "illness_days":                  0,
        "vaccination_status":            2,
        "parasite_infection":            0,
        "illness_burden_score":          0,
        "maternal_risk_score":           0,
        "feeding_risk_score":            0,
        "socio_risk_score":              0,
        "calorie_per_meal":           525.0,
    },

    # ── TEST 2: Moderate risk — poor diet but okay otherwise ─────────
    "TEST_2_MODERATE_POOR_DIET": {
        "description": "12-month child, poor diet diversity, rural, mild illness",
        "child_age_months":             12,
        "gender":                        1,
        "birth_weight":                2.8,
        "low_birth_weight":              0,
        "gestation_term":                0,
        "recent_weight_loss":            0,
        "mother_age":                   23,
        "teenage_mother":                0,
        "mother_bmi":                 19.5,
        "mother_anemia":                 1,
        "mother_education":              1,
        "maternal_diet_score":           3,
        "iron_folic_intake":             0,
        "maternal_calorie_intake":    1600.0,
        "exclusive_bf":                  0,
        "breastfeeding_duration":       10,
        "complementary_food_start_age":  8,
        "feeding_frequency":             3,
        "bottle_feeding":                0,
        "diet_grains_roots":             1,
        "diet_pulses_nuts":              1,
        "diet_dairy":                    0,
        "diet_flesh_foods":              0,
        "diet_eggs":                     0,
        "diet_vitA_rich":                0,
        "diet_other_fruits_veg":         1,
        "dietary_diversity_score":       3,
        "protein_intake_level":          1,
        "junk_food_frequency":           2,
        "micronutrient_supplements":     0,
        "water_source":                  1,
        "water_treatment":               0,
        "sanitation_type":               1,
        "handwashing":                   1,
        "open_defecation":               0,
        "household_income":          12000.0,
        "family_size":                   5,
        "number_of_children":            2,
        "food_security":                 1,
        "rural_urban":                   1,
        "healthcare_access":             1,
        "recent_diarrhea":               0,
        "recent_fever":                  1,
        "illness_days":                  3,
        "vaccination_status":            1,
        "parasite_infection":            0,
        "illness_burden_score":          3,
        "maternal_risk_score":           3,
        "feeding_risk_score":            1,
        "socio_risk_score":              1,
        "calorie_per_meal":           533.3,
    },

    # ── TEST 3: Rich but terrible diet (Urban Illusion) ──────────────
    "TEST_3_RICH_BAD_DIET": {
        "description": "Wealthy urban family, child eats only junk food, no protein",
        "child_age_months":             30,
        "gender":                        0,
        "birth_weight":                3.2,
        "low_birth_weight":              0,
        "gestation_term":                0,
        "recent_weight_loss":            0,
        "mother_age":                   32,
        "teenage_mother":                0,
        "mother_bmi":                 26.0,
        "mother_anemia":                 0,
        "mother_education":              3,
        "maternal_diet_score":           5,
        "iron_folic_intake":             1,
        "maternal_calorie_intake":    2200.0,
        "exclusive_bf":                  0,
        "breastfeeding_duration":       12,
        "complementary_food_start_age":  6,
        "feeding_frequency":             3,
        "bottle_feeding":                1,
        "diet_grains_roots":             1,
        "diet_pulses_nuts":              0,
        "diet_dairy":                    1,
        "diet_flesh_foods":              0,
        "diet_eggs":                     0,
        "diet_vitA_rich":                0,
        "diet_other_fruits_veg":         0,
        "dietary_diversity_score":       2,
        "protein_intake_level":          0,
        "junk_food_frequency":           6,
        "micronutrient_supplements":     0,
        "water_source":                  2,
        "water_treatment":               1,
        "sanitation_type":               2,
        "handwashing":                   1,
        "open_defecation":               0,
        "household_income":          80000.0,
        "family_size":                   3,
        "number_of_children":            1,
        "food_security":                 2,
        "rural_urban":                   0,
        "healthcare_access":             1,
        "recent_diarrhea":               0,
        "recent_fever":                  0,
        "illness_days":                  0,
        "vaccination_status":            2,
        "parasite_infection":            0,
        "illness_burden_score":          0,
        "maternal_risk_score":           0,
        "feeding_risk_score":            1,
        "socio_risk_score":              0,
        "calorie_per_meal":           733.3,
    },

    # ── TEST 4: Newborn at risk — preterm, low birth weight ──────────
    "TEST_4_PRETERM_NEWBORN": {
        "description": "3-month preterm baby, anemic teen mother, no breastfeeding",
        "child_age_months":              3,
        "gender":                        1,
        "birth_weight":                1.9,
        "low_birth_weight":              1,
        "gestation_term":                1,
        "recent_weight_loss":            0,
        "mother_age":                   17,
        "teenage_mother":                1,
        "mother_bmi":                 17.0,
        "mother_anemia":                 1,
        "mother_education":              0,
        "maternal_diet_score":           2,
        "iron_folic_intake":             0,
        "maternal_calorie_intake":    1300.0,
        "exclusive_bf":                  0,
        "breastfeeding_duration":        1,
        "complementary_food_start_age":  3,
        "feeding_frequency":             3,
        "bottle_feeding":                1,
        "diet_grains_roots":             0,
        "diet_pulses_nuts":              0,
        "diet_dairy":                    1,
        "diet_flesh_foods":              0,
        "diet_eggs":                     0,
        "diet_vitA_rich":                0,
        "diet_other_fruits_veg":         0,
        "dietary_diversity_score":       1,
        "protein_intake_level":          0,
        "junk_food_frequency":           0,
        "micronutrient_supplements":     0,
        "water_source":                  1,
        "water_treatment":               0,
        "sanitation_type":               1,
        "handwashing":                   0,
        "open_defecation":               0,
        "household_income":           8000.0,
        "family_size":                   6,
        "number_of_children":            3,
        "food_security":                 0,
        "rural_urban":                   1,
        "healthcare_access":             0,
        "recent_diarrhea":               0,
        "recent_fever":                  0,
        "illness_days":                  2,
        "vaccination_status":            0,
        "parasite_infection":            0,
        "illness_burden_score":          2,
        "maternal_risk_score":           5,
        "feeding_risk_score":            3,
        "socio_risk_score":              4,
        "calorie_per_meal":           433.3,
    },

    # ── TEST 5: Infection spiral — sick child, weight loss ───────────
    "TEST_5_INFECTION_SPIRAL": {
        "description": "Moderate home but severe acute illness with weight loss",
        "child_age_months":             15,
        "gender":                        0,
        "birth_weight":                3.0,
        "low_birth_weight":              0,
        "gestation_term":                0,
        "recent_weight_loss":            1,
        "mother_age":                   26,
        "teenage_mother":                0,
        "mother_bmi":                 21.0,
        "mother_anemia":                 0,
        "mother_education":              2,
        "maternal_diet_score":           4,
        "iron_folic_intake":             1,
        "maternal_calorie_intake":    1800.0,
        "exclusive_bf":                  0,
        "breastfeeding_duration":       14,
        "complementary_food_start_age":  6,
        "feeding_frequency":             3,
        "bottle_feeding":                0,
        "diet_grains_roots":             1,
        "diet_pulses_nuts":              1,
        "diet_dairy":                    1,
        "diet_flesh_foods":              0,
        "diet_eggs":                     1,
        "diet_vitA_rich":                1,
        "diet_other_fruits_veg":         0,
        "dietary_diversity_score":       5,
        "protein_intake_level":          2,
        "junk_food_frequency":           1,
        "micronutrient_supplements":     1,
        "water_source":                  1,
        "water_treatment":               1,
        "sanitation_type":               1,
        "handwashing":                   1,
        "open_defecation":               0,
        "household_income":          20000.0,
        "family_size":                   4,
        "number_of_children":            2,
        "food_security":                 1,
        "rural_urban":                   1,
        "healthcare_access":             1,
        "recent_diarrhea":               1,
        "recent_fever":                  1,
        "illness_days":                 12,
        "vaccination_status":            2,
        "parasite_infection":            1,
        "illness_burden_score":         17,
        "maternal_risk_score":           1,
        "feeding_risk_score":            0,
        "socio_risk_score":              0,
        "calorie_per_meal":           600.0,
    },

    # ── TEST 6: Worst case — everything bad ──────────────────────────
    "TEST_6_SEVERE_ALL_BAD": {
        "description": "Extreme: every risk factor present, worst possible profile",
        "child_age_months":             18,
        "gender":                        1,
        "birth_weight":                2.1,
        "low_birth_weight":              1,
        "gestation_term":                1,
        "recent_weight_loss":            1,
        "mother_age":                   19,
        "teenage_mother":                1,
        "mother_bmi":                 16.2,
        "mother_anemia":                 1,
        "mother_education":              0,
        "maternal_diet_score":           1,
        "iron_folic_intake":             0,
        "maternal_calorie_intake":    1150.0,
        "exclusive_bf":                  0,
        "breastfeeding_duration":        3,
        "complementary_food_start_age":  3,
        "feeding_frequency":             2,
        "bottle_feeding":                1,
        "diet_grains_roots":             1,
        "diet_pulses_nuts":              0,
        "diet_dairy":                    0,
        "diet_flesh_foods":              0,
        "diet_eggs":                     0,
        "diet_vitA_rich":                0,
        "diet_other_fruits_veg":         0,
        "dietary_diversity_score":       1,
        "protein_intake_level":          0,
        "junk_food_frequency":           4,
        "micronutrient_supplements":     0,
        "water_source":                  0,
        "water_treatment":               0,
        "sanitation_type":               0,
        "handwashing":                   0,
        "open_defecation":               1,
        "household_income":           4200.0,
        "family_size":                   8,
        "number_of_children":            4,
        "food_security":                 0,
        "rural_urban":                   1,
        "healthcare_access":             0,
        "recent_diarrhea":               1,
        "recent_fever":                  1,
        "illness_days":                 11,
        "vaccination_status":            0,
        "parasite_infection":            1,
        "illness_burden_score":         16,
        "maternal_risk_score":           6,
        "feeding_risk_score":            4,
        "socio_risk_score":              7,
        "calorie_per_meal":           575.0,
    },
}

# ── Run all test cases and collect results ────────────────────────────────
test_results = []

print(f"\n  {'#':<6} {'Test Case':<30} {'Risk %':>8} {'Label':>12}")
print(f"  {'-'*58}")

for i, (name, profile) in enumerate(test_cases.items(), 1):
    desc = profile.pop("description")
    result = predict_risk(profile)
    profile["description"] = desc  # put it back

    test_results.append({
        "test_id":     name,
        "description": desc,
        "input":       {k: v for k, v in profile.items() if k != "description"},
        "expected":    {
            "risk_pct":   result["risk_pct"],
            "risk_label": result["risk_label"],
        },
    })

    print(f"  {i:<6} {desc:<30} {result['risk_pct']:>7.1f}% {result['risk_label']:>12}")

# ── Export test cases to JSON for Ammar ───────────────────────────────────
with open('mobile_test_cases.json', 'w') as f:
    json.dump(test_results, f, indent=2)

print(f"\n  ✅ Exported → mobile_test_cases.json")
print(f"     Ammar: load this in Flutter and verify each risk_pct matches.")
