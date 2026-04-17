import pandas as pd
import joblib
import xgboost as xgb
import copy
import json

artifacts = joblib.load("malnutrition_model_artifacts.pkl")
safed_enc = artifacts["encoders"]
saved_feat = artifacts["feature_cols"]
model = xgb.XGBClassifier()
model.load_model("malnutrition_xgb_model.json")

def get_prob(profile):
    row = {}
    for col in saved_feat:
        val = profile.get(col)
        if val is None:
            raise ValueError(f"Missing required feature: '{col}'")
        if col in safed_enc:
            row[col] = int(safed_enc[col].transform([val])[0])
        else:
            row[col] = val
    df_in = pd.DataFrame([row])[saved_feat]
    return float(model.predict_proba(df_in)[0][1])

base_profile = {
    "child_age_months": 24, "gender": 1, "birth_weight": 2.8, "low_birth_weight": 0, "gestation_term": 0,
    "recent_weight_loss": 0, "mother_age": 25, "teenage_mother": 0, "mother_bmi": 21.0, "mother_anemia": 0,
    "mother_education": 2, "maternal_diet_score": 4, "iron_folic_intake": 1, "maternal_calorie_intake": 2000.0,
    "exclusive_bf": 0, "breastfeeding_duration": 18, "complementary_food_start_age": 6, "feeding_frequency": 3,
    "bottle_feeding": 0, "diet_grains_roots": 1, "diet_pulses_nuts": 1, "diet_dairy": 1, "diet_flesh_foods": 0,
    "diet_eggs": 0, "diet_vitA_rich": 0, "diet_other_fruits_veg": 1, "dietary_diversity_score": 4,
    "protein_intake_level": 1, "junk_food_frequency": 1, "micronutrient_supplements": 1,
    "water_source": 1, "water_treatment": 1, "sanitation_type": 1, "handwashing": 1, "open_defecation": 0,
    "household_income": 15000.0, "family_size": 4, "number_of_children": 2, "food_security": 1, "rural_urban": 1,
    "healthcare_access": 1, "recent_diarrhea": 0, "recent_fever": 0, "illness_days": 0, "vaccination_status": 2,
    "parasite_infection": 0, "illness_burden_score": 0, "maternal_risk_score": 0, "feeding_risk_score": 0,
    "socio_risk_score": 0, "calorie_per_meal": 666.7,
}

targets = [0.50, 0.60, 0.70]
found_cases = []

# Iteratively adjust variables to hit exact target probabilities
for i, target in enumerate(targets):
    p = copy.deepcopy(base_profile)
    p["description"] = f"Mid Risk Case (Target {int(target*100)}%)"
    
    # Simple blind search algorithm modifying illness and economics
    best_p = None
    best_diff = 999
    
    for illness in range(0, 15):
        for income in [25000, 15000, 8000, 4000]:
            for diet in [5, 4, 3, 2]:
                for sf in [2, 1, 0]: # food security
                    for water in [2, 1, 0]:
                        temp_p = copy.deepcopy(p)
                        temp_p["illness_days"] = illness
                        temp_p["illness_burden_score"] = illness
                        temp_p["household_income"] = float(income)
                        temp_p["dietary_diversity_score"] = diet
                        temp_p["food_security"] = sf
                        temp_p["water_source"] = water
                        
                        prob = get_prob(temp_p)
                        diff = abs(prob - target)
                        if diff < best_diff:
                            best_diff = diff
                            best_p = copy.deepcopy(temp_p)
                            best_prob = prob
                        
                        if best_diff < 0.005:
                            break
                    if best_diff < 0.005: break
                if best_diff < 0.005: break
            if best_diff < 0.005: break
        if best_diff < 0.005: break

    print("=" * 80)
    print(f"Target: {int(target*100)}% => Achieved: {round(best_prob*100, 1)}%")
    print(f"Adjustments made: Illness: {best_p['illness_days']} days, Income: {best_p['household_income']}, Diet Diversity: {best_p['dietary_diversity_score']}, Food Sec: {best_p['food_security']}, Water: {best_p['water_source']}")
    found_cases.append(best_p)

# Save to a new python runnable script
out_content = f'''import joblib
import xgboost as xgb
import pandas as pd

def run_mid_tests():
    artifacts = joblib.load("malnutrition_model_artifacts.pkl")
    safed_enc = artifacts["encoders"]
    saved_feat = artifacts["feature_cols"]
    threshold = joblib.load("malnutrition_optimal_threshold.pkl")
    model = xgb.XGBClassifier()
    model.load_model("malnutrition_xgb_model.json")
    
    test_cases = {json.dumps(found_cases, indent=4)}
    
    for profile in test_cases:
        row = {{}}
        for col in saved_feat:
            val = profile.get(col)
            if col in safed_enc: row[col] = int(safed_enc[col].transform([val])[0])
            else: row[col] = val
        df_in = pd.DataFrame([row])[saved_feat]
        prob = float(model.predict_proba(df_in)[0][1])
        label = "HIGH RISK" if prob >= threshold else "LOW RISK"
        print("\\n" + "=" * 80)
        print(f"  Test Case: {{profile['description']}}")
        print("=" * 80)
        print(f"  ► Malnutrition Risk Forecast : {{round(prob * 100, 1)}}% ({{label}})")
        print("=" * 80)

if __name__ == "__main__":
    run_mid_tests()
'''
with open("run_test_mid_risk.py", "w") as f:
    f.write(out_content)
    
print("\\nGenerated run_test_mid_risk.py with precisely tuned test cases!")
