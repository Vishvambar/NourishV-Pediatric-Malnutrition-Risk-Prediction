import pandas as pd
import joblib
import xgboost as xgb
import warnings

warnings.filterwarnings("ignore")

def run_mid_range_tests(test_cases: list):
    print("Loading model and artifacts...")
    artifacts = joblib.load("malnutrition_model_artifacts.pkl")
    safed_enc = artifacts["encoders"]
    saved_feat = artifacts["feature_cols"]
    
    threshold = joblib.load("malnutrition_optimal_threshold.pkl")
    
    model = xgb.XGBClassifier()
    model.load_model("malnutrition_xgb_model.json")

    print(f"\n[Note: Optimal threshold for HIGH RISK is {round(threshold * 100, 1)}%]")

    for profile in test_cases:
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
        
        prob = float(model.predict_proba(df_in)[0][1])
        label = "HIGH RISK" if prob >= threshold else "LOW RISK"
        
        print("\n" + "=" * 80)
        print(f"  Test Case: {profile.get('description', 'Custom Test')}")
        print("=" * 80)
        print(f"  ► Malnutrition Risk Forecast : {round(prob * 100, 1)}% ({label})")
        print("=" * 80)

mid_risk_cases = [
    {
        "description": "Mid Risk (~50%): Borderline Moderate Risk (Mild poverty, moderate diet)",
        "child_age_months": 12, "gender": 1, "birth_weight": 2.8, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 0, "mother_age": 25, "teenage_mother": 0, "mother_bmi": 19.5, "mother_anemia": 1,
        "mother_education": 1, "maternal_diet_score": 4, "iron_folic_intake": 1, "maternal_calorie_intake": 1800.0,
        "exclusive_bf": 0, "breastfeeding_duration": 6, "complementary_food_start_age": 6, "feeding_frequency": 3,
        "bottle_feeding": 0, "diet_grains_roots": 1, "diet_pulses_nuts": 1, "diet_dairy": 1, "diet_flesh_foods": 0,
        "diet_eggs": 1, "diet_vitA_rich": 0, "diet_other_fruits_veg": 0, "dietary_diversity_score": 4,
        "protein_intake_level": 1, "junk_food_frequency": 1, "micronutrient_supplements": 1,
        "water_source": 1, "water_treatment": 1, "sanitation_type": 1, "handwashing": 1, "open_defecation": 0,
        "household_income": 12000.0, "family_size": 4, "number_of_children": 2, "food_security": 1, "rural_urban": 1,
        "healthcare_access": 1, "recent_diarrhea": 0, "recent_fever": 1, "illness_days": 3, "vaccination_status": 1,
        "parasite_infection": 0, "illness_burden_score": 3, "maternal_risk_score": 1, "feeding_risk_score": 0,
        "socio_risk_score": 0, "calorie_per_meal": 600.0,
    },
    {
        "description": "Mid Risk (~60%): Elevated Risk (Urban slum, poor diet, increasing illness)",
        "child_age_months": 18, "gender": 0, "birth_weight": 2.6, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 0, "mother_age": 23, "teenage_mother": 0, "mother_bmi": 18.5, "mother_anemia": 1,
        "mother_education": 1, "maternal_diet_score": 3, "iron_folic_intake": 0, "maternal_calorie_intake": 1600.0,
        "exclusive_bf": 0, "breastfeeding_duration": 8, "complementary_food_start_age": 7, "feeding_frequency": 3,
        "bottle_feeding": 1, "diet_grains_roots": 1, "diet_pulses_nuts": 0, "diet_dairy": 0, "diet_flesh_foods": 0,
        "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 1, "dietary_diversity_score": 2,
        "protein_intake_level": 0, "junk_food_frequency": 3, "micronutrient_supplements": 0,
        "water_source": 1, "water_treatment": 0, "sanitation_type": 0, "handwashing": 0, "open_defecation": 1,
        "household_income": 6000.0, "family_size": 5, "number_of_children": 2, "food_security": 0, "rural_urban": 0,
        "healthcare_access": 1, "recent_diarrhea": 1, "recent_fever": 0, "illness_days": 6, "vaccination_status": 1,
        "parasite_infection": 1, "illness_burden_score": 11, "maternal_risk_score": 2, "feeding_risk_score": 2,
        "socio_risk_score": 5, "calorie_per_meal": 533.3,
    },
    {
        "description": "Mid Risk (~70%): High Moderate Risk (Preterm, rural poverty, severe recent illness)",
        "child_age_months": 9, "gender": 1, "birth_weight": 2.2, "low_birth_weight": 1, "gestation_term": 1,
        "recent_weight_loss": 1, "mother_age": 21, "teenage_mother": 0, "mother_bmi": 17.5, "mother_anemia": 1,
        "mother_education": 0, "maternal_diet_score": 2, "iron_folic_intake": 0, "maternal_calorie_intake": 1400.0,
        "exclusive_bf": 0, "breastfeeding_duration": 4, "complementary_food_start_age": 4, "feeding_frequency": 2,
        "bottle_feeding": 0, "diet_grains_roots": 1, "diet_pulses_nuts": 0, "diet_dairy": 0, "diet_flesh_foods": 0,
        "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 0, "dietary_diversity_score": 1,
        "protein_intake_level": 0, "junk_food_frequency": 0, "micronutrient_supplements": 0,
        "water_source": 0, "water_treatment": 0, "sanitation_type": 1, "handwashing": 0, "open_defecation": 1,
        "household_income": 4000.0, "family_size": 6, "number_of_children": 3, "food_security": 0, "rural_urban": 1,
        "healthcare_access": 0, "recent_diarrhea": 1, "recent_fever": 1, "illness_days": 8, "vaccination_status": 0,
        "parasite_infection": 0, "illness_burden_score": 10, "maternal_risk_score": 4, "feeding_risk_score": 2,
        "socio_risk_score": 6, "calorie_per_meal": 700.0,
    }
]

if __name__ == "__main__":
    run_mid_range_tests(mid_risk_cases)
