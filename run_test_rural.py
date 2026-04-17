import pandas as pd
import joblib
import xgboost as xgb
import warnings

warnings.filterwarnings("ignore")

def run_tests(test_cases: list):
    print("Loading model and artifacts...")
    artifacts = joblib.load("malnutrition_model_artifacts.pkl")
    safed_enc = artifacts["encoders"]
    saved_feat = artifacts["feature_cols"]
    
    threshold = joblib.load("malnutrition_optimal_threshold.pkl")
    
    model = xgb.XGBClassifier()
    model.load_model("malnutrition_xgb_model.json")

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

rural_test_cases = [
    {
        "description": "RURAL 1: Severe Poverty & Infection Spiral (Open defecation, low diet, sick)",
        "child_age_months": 15, "gender": 1, "birth_weight": 2.4, "low_birth_weight": 1, "gestation_term": 0,
        "recent_weight_loss": 1, "mother_age": 22, "teenage_mother": 0, "mother_bmi": 17.5, "mother_anemia": 1,
        "mother_education": 0, "maternal_diet_score": 2, "iron_folic_intake": 0, "maternal_calorie_intake": 1400.0,
        "exclusive_bf": 0, "breastfeeding_duration": 10, "complementary_food_start_age": 8, "feeding_frequency": 2,
        "bottle_feeding": 0, "diet_grains_roots": 1, "diet_pulses_nuts": 0, "diet_dairy": 0, "diet_flesh_foods": 0,
        "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 0, "dietary_diversity_score": 1,
        "protein_intake_level": 0, "junk_food_frequency": 0, "micronutrient_supplements": 0,
        "water_source": 0, "water_treatment": 0, "sanitation_type": 0, "handwashing": 0, "open_defecation": 1,
        "household_income": 3000.0, "family_size": 7, "number_of_children": 4, "food_security": 0, "rural_urban": 1,
        "healthcare_access": 0, "recent_diarrhea": 1, "recent_fever": 1, "illness_days": 12, "vaccination_status": 0,
        "parasite_infection": 1, "illness_burden_score": 17, "maternal_risk_score": 5, "feeding_risk_score": 3,
        "socio_risk_score": 8, "calorie_per_meal": 700.0,
    },
    {
        "description": "RURAL 2: The 'Resilient Mother' (Low income but perfect hygiene and exclusive BF)",
        "child_age_months": 5, "gender": 0, "birth_weight": 3.0, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 0, "mother_age": 26, "teenage_mother": 0, "mother_bmi": 21.0, "mother_anemia": 0,
        "mother_education": 2, "maternal_diet_score": 5, "iron_folic_intake": 1, "maternal_calorie_intake": 1900.0,
        "exclusive_bf": 1, "breastfeeding_duration": 5, "complementary_food_start_age": 5, "feeding_frequency": 6,
        "bottle_feeding": 0, "diet_grains_roots": 0, "diet_pulses_nuts": 0, "diet_dairy": 0, "diet_flesh_foods": 0,
        "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 0, "dietary_diversity_score": 0,
        "protein_intake_level": 0, "junk_food_frequency": 0, "micronutrient_supplements": 1,
        "water_source": 1, "water_treatment": 1, "sanitation_type": 2, "handwashing": 1, "open_defecation": 0,
        "household_income": 4000.0, "family_size": 3, "number_of_children": 1, "food_security": 1, "rural_urban": 1,
        "healthcare_access": 1, "recent_diarrhea": 0, "recent_fever": 0, "illness_days": 0, "vaccination_status": 2,
        "parasite_infection": 0, "illness_burden_score": 0, "maternal_risk_score": 0, "feeding_risk_score": 0,
        "socio_risk_score": 1, "calorie_per_meal": 316.7,
    },
    {
        "description": "RURAL 3: Delayed Weaning Crisis (14mo child still exclusively breastfed, no solid foods)",
        "child_age_months": 14, "gender": 1, "birth_weight": 2.8, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 1, "mother_age": 24, "teenage_mother": 0, "mother_bmi": 19.0, "mother_anemia": 1,
        "mother_education": 0, "maternal_diet_score": 3, "iron_folic_intake": 0, "maternal_calorie_intake": 1600.0,
        "exclusive_bf": 0, "breastfeeding_duration": 14, "complementary_food_start_age": 14, "feeding_frequency": 2,
        "bottle_feeding": 0, "diet_grains_roots": 0, "diet_pulses_nuts": 0, "diet_dairy": 0, "diet_flesh_foods": 0,
        "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 0, "dietary_diversity_score": 0,
        "protein_intake_level": 0, "junk_food_frequency": 0, "micronutrient_supplements": 0,
        "water_source": 1, "water_treatment": 0, "sanitation_type": 1, "handwashing": 0, "open_defecation": 0,
        "household_income": 6000.0, "family_size": 5, "number_of_children": 3, "food_security": 1, "rural_urban": 1,
        "healthcare_access": 0, "recent_diarrhea": 0, "recent_fever": 1, "illness_days": 5, "vaccination_status": 1,
        "parasite_infection": 0, "illness_burden_score": 5, "maternal_risk_score": 2, "feeding_risk_score": 2,
        "socio_risk_score": 2, "calorie_per_meal": 800.0,
    },
    {
        "description": "RURAL 4: Teenage Mother Risk (17yo mother, low birth weight, preterm baby)",
        "child_age_months": 8, "gender": 0, "birth_weight": 1.9, "low_birth_weight": 1, "gestation_term": 1,
        "recent_weight_loss": 0, "mother_age": 17, "teenage_mother": 1, "mother_bmi": 18.0, "mother_anemia": 1,
        "mother_education": 0, "maternal_diet_score": 2, "iron_folic_intake": 0, "maternal_calorie_intake": 1500.0,
        "exclusive_bf": 0, "breastfeeding_duration": 2, "complementary_food_start_age": 5, "feeding_frequency": 3,
        "bottle_feeding": 1, "diet_grains_roots": 1, "diet_pulses_nuts": 0, "diet_dairy": 1, "diet_flesh_foods": 0,
        "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 0, "dietary_diversity_score": 2,
        "protein_intake_level": 0, "junk_food_frequency": 1, "micronutrient_supplements": 0,
        "water_source": 1, "water_treatment": 0, "sanitation_type": 1, "handwashing": 0, "open_defecation": 0,
        "household_income": 7000.0, "family_size": 6, "number_of_children": 1, "food_security": 1, "rural_urban": 1,
        "healthcare_access": 0, "recent_diarrhea": 1, "recent_fever": 1, "illness_days": 8, "vaccination_status": 0,
        "parasite_infection": 1, "illness_burden_score": 13, "maternal_risk_score": 4, "feeding_risk_score": 3,
        "socio_risk_score": 2, "calorie_per_meal": 500.0,
    },
    {
        "description": "RURAL 5: Average Rural Household (Moderate income, periodic illness, decent diet)",
        "child_age_months": 24, "gender": 1, "birth_weight": 2.8, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 0, "mother_age": 25, "teenage_mother": 0, "mother_bmi": 20.5, "mother_anemia": 0,
        "mother_education": 1, "maternal_diet_score": 4, "iron_folic_intake": 0, "maternal_calorie_intake": 1800.0,
        "exclusive_bf": 0, "breastfeeding_duration": 18, "complementary_food_start_age": 7, "feeding_frequency": 3,
        "bottle_feeding": 0, "diet_grains_roots": 1, "diet_pulses_nuts": 1, "diet_dairy": 1, "diet_flesh_foods": 0,
        "diet_eggs": 1, "diet_vitA_rich": 1, "diet_other_fruits_veg": 0, "dietary_diversity_score": 5,
        "protein_intake_level": 2, "junk_food_frequency": 0, "micronutrient_supplements": 1,
        "water_source": 2, "water_treatment": 0, "sanitation_type": 1, "handwashing": 1, "open_defecation": 0,
        "household_income": 12000.0, "family_size": 5, "number_of_children": 2, "food_security": 2, "rural_urban": 1,
        "healthcare_access": 1, "recent_diarrhea": 0, "recent_fever": 1, "illness_days": 3, "vaccination_status": 2,
        "parasite_infection": 0, "illness_burden_score": 3, "maternal_risk_score": 0, "feeding_risk_score": 0,
        "socio_risk_score": 0, "calorie_per_meal": 600.0,
    }
]

if __name__ == "__main__":
    run_tests(rural_test_cases)
