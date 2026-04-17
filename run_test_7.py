import pandas as pd
import joblib
import xgboost as xgb
import warnings

warnings.filterwarnings("ignore")

def run_single_test(profile: dict):
    # Load artifacts and models
    print("Loading model and artifacts...")
    artifacts = joblib.load("malnutrition_model_artifacts.pkl")
    safed_enc = artifacts["encoders"]
    saved_feat = artifacts["feature_cols"]
    
    threshold = joblib.load("malnutrition_optimal_threshold.pkl")
    
    model = xgb.XGBClassifier()
    model.load_model("malnutrition_xgb_model.json")

    # Prepare row
    row = {}
    for col in saved_feat:
        val = profile.get(col)
        if val is None:
            raise ValueError(f"Missing required feature in profile: '{col}'")
        if col in safed_enc:
            row[col] = int(safed_enc[col].transform([val])[0])
        else:
            row[col] = val

    df_in = pd.DataFrame([row])[saved_feat]
    
    # Predict
    prob = float(model.predict_proba(df_in)[0][1])
    label = "HIGH RISK" if prob >= threshold else "LOW RISK"
    rec = (
        "⚠  Flag for ASHA worker — initiate dietary counselling and supplement review."
        if prob >= threshold
        else "✓  Continue monitoring at next scheduled visit."
    )
    
    print("\n" + "=" * 65)
    print(f"  Test Case: {profile.get('description', 'Custom Test')}")
    print("=" * 65)
    print(f"  ► Malnutrition Risk Forecast : {round(prob * 100, 1)} %")
    print(f"  ► Status : {label}")
    print(f"  ► {rec}")
    print("=" * 65)

test_case = {
    "description": "Extreme poverty (₹1500/mo) but textbook perfect maternal practices (exclusive BF, boiled water, diverse local food).",
    "child_age_months":             14,
    "gender":                        0,
    "birth_weight":                2.9,
    "low_birth_weight":              0,	
    "gestation_term":                0,
    "recent_weight_loss":            0,
    "mother_age":                   24,
    "teenage_mother":                0,
    "mother_bmi":                 20.5,
    "mother_anemia":                 0,
    "mother_education":              1,
    "maternal_diet_score":           6,
    "iron_folic_intake":             1,
    "maternal_calorie_intake":    1800.0,
    "exclusive_bf":                  1,
    "breastfeeding_duration":       14,
    "complementary_food_start_age":  6,
    "feeding_frequency":             4,
    "bottle_feeding":                0,
    "diet_grains_roots":             1,
    "diet_pulses_nuts":              1,
    "diet_dairy":                    1,
    "diet_flesh_foods":              0,
    "diet_eggs":                     1,
    "diet_vitA_rich":                1,
    "diet_other_fruits_veg":         1,
    "dietary_diversity_score":       6,
    "protein_intake_level":          2,
    "junk_food_frequency":           0,
    "micronutrient_supplements":     0,
    "water_source":                  2,
    "water_treatment":               1,
    "sanitation_type":               2, 
    "handwashing":                   1,
    "open_defecation":               0,
    "household_income":           1500.0,
    "family_size":                   4,
    "number_of_children":            2,
    "food_security":                 0,
    "rural_urban":                   1,
    "healthcare_access":             0,
    "recent_diarrhea":               0,
    "recent_fever":                  0,
    "illness_days":                  0,
    "vaccination_status":            2,
    "parasite_infection":            0,
    "illness_burden_score":          0,
    "maternal_risk_score":           0,
    "feeding_risk_score":            0,
    "socio_risk_score":              5,
    "calorie_per_meal":           450.0,
}

if __name__ == "__main__":
    run_single_test(test_case)
