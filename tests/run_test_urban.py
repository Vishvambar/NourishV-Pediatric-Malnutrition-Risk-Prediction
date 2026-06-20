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

urban_test_cases = [
    {
        "description": "URBAN 1: The 'Urban Illusion' (Rich, good sanitation, but extreme junk food and no diversity)",
        "child_age_months": 20, "gender": 0, "birth_weight": 3.3, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 0, "mother_age": 30, "teenage_mother": 0, "mother_bmi": 27.0, "mother_anemia": 0,
        "mother_education": 3, "maternal_diet_score": 5, "iron_folic_intake": 1, "maternal_calorie_intake": 2400.0,
        "exclusive_bf": 0, "breastfeeding_duration": 6, "complementary_food_start_age": 5, "feeding_frequency": 4,
        "bottle_feeding": 1, "diet_grains_roots": 1, "diet_pulses_nuts": 0, "diet_dairy": 1, "diet_flesh_foods": 0,
        "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 0, "dietary_diversity_score": 2,
        "protein_intake_level": 0, "junk_food_frequency": 6, "micronutrient_supplements": 0,
        "water_source": 2, "water_treatment": 1, "sanitation_type": 2, "handwashing": 1, "open_defecation": 0,
        "household_income": 85000.0, "family_size": 3, "number_of_children": 1, "food_security": 2, "rural_urban": 0,
        "healthcare_access": 1, "recent_diarrhea": 0, "recent_fever": 1, "illness_days": 2, "vaccination_status": 2,
        "parasite_infection": 0, "illness_burden_score": 2, "maternal_risk_score": 0, "feeding_risk_score": 1,
        "socio_risk_score": 0, "calorie_per_meal": 600.0,
    },
    {
        "description": "URBAN 2: Urban Slum (High density, surface water in city, low income, open defecation)",
        "child_age_months": 15, "gender": 1, "birth_weight": 2.5, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 1, "mother_age": 24, "teenage_mother": 0, "mother_bmi": 18.5, "mother_anemia": 1,
        "mother_education": 1, "maternal_diet_score": 3, "iron_folic_intake": 0, "maternal_calorie_intake": 1500.0,
        "exclusive_bf": 0, "breastfeeding_duration": 8, "complementary_food_start_age": 7, "feeding_frequency": 3,
        "bottle_feeding": 1, "diet_grains_roots": 1, "diet_pulses_nuts": 1, "diet_dairy": 0, "diet_flesh_foods": 0,
        "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 1, "dietary_diversity_score": 3,
        "protein_intake_level": 1, "junk_food_frequency": 3, "micronutrient_supplements": 0,
        "water_source": 0, "water_treatment": 0, "sanitation_type": 0, "handwashing": 0, "open_defecation": 1,
        "household_income": 8000.0, "family_size": 6, "number_of_children": 3, "food_security": 0, "rural_urban": 0,
        "healthcare_access": 1, "recent_diarrhea": 1, "recent_fever": 1, "illness_days": 10, "vaccination_status": 1,
        "parasite_infection": 1, "illness_burden_score": 15, "maternal_risk_score": 3, "feeding_risk_score": 2,
        "socio_risk_score": 6, "calorie_per_meal": 500.0,
    },
    {
        "description": "URBAN 3: Perfect Urban Health (Upper middle class, textbook feeding, highly diverse diet)",
        "child_age_months": 24, "gender": 0, "birth_weight": 3.4, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 0, "mother_age": 32, "teenage_mother": 0, "mother_bmi": 23.0, "mother_anemia": 0,
        "mother_education": 3, "maternal_diet_score": 7, "iron_folic_intake": 1, "maternal_calorie_intake": 2200.0,
        "exclusive_bf": 0, "breastfeeding_duration": 18, "complementary_food_start_age": 6, "feeding_frequency": 5,
        "bottle_feeding": 0, "diet_grains_roots": 1, "diet_pulses_nuts": 1, "diet_dairy": 1, "diet_flesh_foods": 1,
        "diet_eggs": 1, "diet_vitA_rich": 1, "diet_other_fruits_veg": 1, "dietary_diversity_score": 7,
        "protein_intake_level": 2, "junk_food_frequency": 0, "micronutrient_supplements": 1,
        "water_source": 2, "water_treatment": 1, "sanitation_type": 2, "handwashing": 1, "open_defecation": 0,
        "household_income": 120000.0, "family_size": 4, "number_of_children": 2, "food_security": 2, "rural_urban": 0,
        "healthcare_access": 1, "recent_diarrhea": 0, "recent_fever": 0, "illness_days": 0, "vaccination_status": 2,
        "parasite_infection": 0, "illness_burden_score": 0, "maternal_risk_score": 0, "feeding_risk_score": 0,
        "socio_risk_score": 0, "calorie_per_meal": 440.0,
    },
    {
        "description": "URBAN 4: Infection Spiral (High income, but child hit by acute dengue and severe weight loss)",
        "child_age_months": 36, "gender": 1, "birth_weight": 3.1, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 1, "mother_age": 29, "teenage_mother": 0, "mother_bmi": 24.0, "mother_anemia": 0,
        "mother_education": 3, "maternal_diet_score": 5, "iron_folic_intake": 1, "maternal_calorie_intake": 2000.0,
        "exclusive_bf": 0, "breastfeeding_duration": 12, "complementary_food_start_age": 6, "feeding_frequency": 4,
        "bottle_feeding": 0, "diet_grains_roots": 1, "diet_pulses_nuts": 1, "diet_dairy": 1, "diet_flesh_foods": 0,
        "diet_eggs": 1, "diet_vitA_rich": 1, "diet_other_fruits_veg": 1, "dietary_diversity_score": 6,
        "protein_intake_level": 2, "junk_food_frequency": 1, "micronutrient_supplements": 1,
        "water_source": 2, "water_treatment": 1, "sanitation_type": 2, "handwashing": 1, "open_defecation": 0,
        "household_income": 65000.0, "family_size": 4, "number_of_children": 2, "food_security": 2, "rural_urban": 0,
        "healthcare_access": 1, "recent_diarrhea": 1, "recent_fever": 1, "illness_days": 13, "vaccination_status": 2,
        "parasite_infection": 0, "illness_burden_score": 15, "maternal_risk_score": 0, "feeding_risk_score": 0,
        "socio_risk_score": 0, "calorie_per_meal": 500.0,
    },
    {
        "description": "URBAN 5: Working Mother Early Weaning (Stopped BF at 2mo, high bottle feeding, bad water handling)",
        "child_age_months": 9, "gender": 0, "birth_weight": 2.9, "low_birth_weight": 0, "gestation_term": 0,
        "recent_weight_loss": 0, "mother_age": 28, "teenage_mother": 0, "mother_bmi": 21.5, "mother_anemia": 1,
        "mother_education": 2, "maternal_diet_score": 4, "iron_folic_intake": 0, "maternal_calorie_intake": 1700.0,
        "exclusive_bf": 0, "breastfeeding_duration": 2, "complementary_food_start_age": 4, "feeding_frequency": 3,
        "bottle_feeding": 1, "diet_grains_roots": 1, "diet_pulses_nuts": 0, "diet_dairy": 1, "diet_flesh_foods": 0,
        "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 0, "dietary_diversity_score": 2,
        "protein_intake_level": 0, "junk_food_frequency": 3, "micronutrient_supplements": 0,
        "water_source": 1, "water_treatment": 0, "sanitation_type": 1, "handwashing": 0, "open_defecation": 0,
        "household_income": 25000.0, "family_size": 4, "number_of_children": 1, "food_security": 1, "rural_urban": 0,
        "healthcare_access": 1, "recent_diarrhea": 1, "recent_fever": 1, "illness_days": 8, "vaccination_status": 1,
        "parasite_infection": 1, "illness_burden_score": 13, "maternal_risk_score": 1, "feeding_risk_score": 3,
        "socio_risk_score": 0, "calorie_per_meal": 566.7,
    }
]

if __name__ == "__main__":
    run_tests(urban_test_cases)
