# 🍼 NourishV: Why We Build Tabular ML for Child Malnutrition (And Why We Export It As JSON)

As we developed the **NourishV Pediatric Malnutrition Risk Prediction** model, we faced a critical architectural decision: **How do we deploy a complex machine learning model to rural health workers (ASHAs) in areas with zero internet connectivity?** And crucially—why not just use smartphone cameras and an image-based AI?

Here is a deep dive into the architecture of NourishV, the clinical reasoning behind our tabular XGBoost approach, and the clever engineering trick we used to achieve 100% offline inference on mobile.

---

## 🚫 The Problem with Image-Based Models

A very common approach in modern HealthTech hackathons is to ask users to "take a picture of the child" and pass it through a Convolutional Neural Network (CNN) to detect malnutrition. 

We explicitly decided **against** an image-based approach for three major reasons:

1. **It's Too Late**: By the time malnutrition is visibly detectable in a photograph (Severe Acute Malnutrition marked by visibly thin limbs or swollen bellies), irreversible cognitive and physical damage may have already occurred. We want to predict **risk**, not just diagnose existing damage.
2. **Invisible Risk Factors**: You cannot photograph a mother's anemia. You cannot photograph whether a family drinks untreated surface water, or if a child's diet severely lacks protein. Malnutrition is socio-biological; its roots are invisible to a camera lens.
3. **Hardware & Lighting Bias**: Image models trained in well-lit conditions fail disproportionately on low-end smartphones with poor cameras, in dimly lit rural huts, and across varying skin pigmentations.

### 📊 The Solution: 51-Feature Clinical XGBoost
Instead, we built a **tabular XGBoost classifier** that ingests 51 carefully selected features anchored to NFHS-5 baselines. It analyzes the *environment, maternal health, and diet*—allowing us to detect complex anomalies like the **"Urban Illusion"** (wealthy households feeding children zero-diversity junk food) and the **"Infection Spiral"** (severe diarrhea blocking nutrient absorption).

---

## 🏗️ The Pure JSON Export Architecture

Using XGBoost in Python is easy. Running XGBoost on a Flutter mobile app in an offline rural village is incredibly hard.

Typical ML deployment requires server APIs or bundling heavy ONNX/TFLite C++ runtimes into the app (which drastically increases app size and drains battery). 

To solve this, we architected a **Zero-Dependency JSON Pipeline**.

### How it works:
Decision trees are essentially just nested `if/else` rules. Instead of exporting a binary model framework, we extract the internal XGBoost booster and serialize the entire ensemble of 600 decision trees into a pure `JSON` structure. 

```mermaid
graph TD
    subgraph Python Environment
        A[Synthetic Clinical Data] --> B{XGBoost Training}
        B -->|Train Trees| C[Extract Booster Structure]
        C -->|Serialize| D[xgboost_mobile_model.json]
    end

    subgraph Flutter Mobile App
        D --> E[Load JSON Offline]
        F[Input: 51 Features] --> G{Dart Inference Engine}
        E --> G
        G -.->|Traverse Trees| H[Sum Leaf Values]
        H --> I(Apply Sigmoid + Threshold)
        I --> J[HIGH / LOW RISK]
    end
```

### The result on mobile:
1. The Flutter app ships with a 10MB JSON file. No external ML libraries required.
2. We wrote a lightweight ~100-line Dart engine that walks the JSON tree structure based on the patient's inputs.
3. It sums the terminal leaf values, applies a base score, and runs a sigmoid activation.
4. **Result:** Instant, 100% offline, battery-efficient inference natively on the device.

---

## 📈 Frightening Facts We Integrated Into the Model

During model development, we integrated real-world realities that simple poverty models miss:

* **The Stunting Window:** 80% of stunting occurs before the age of 2, primarily triggered by the weaning transition. If our model detects a 9-month-old child transitioning to complementary foods but lacking dietary diversity, risk multipliers drastically increase.
* **The WASH Paradox:** Water, Sanitation, and Hygiene (WASH) are often more critical than caloric intake. In our model, surface water consumption combined with open defecation triggers a high-risk penalty, because environmental enteropathy physically prevents a child from absorbing nutrients—even if they eat enough food.
* **Maternal Correlation:** A mother’s BMI and anemia status are directly correlated with low birth weight and poor breast milk volume. Our XGBoost model heavily penalizes the risk score of an infant if the teenage mother is anemic, regardless of the household's income.

---

**NourishV** proves that sometimes the most cutting-edge solution isn't the heaviest neural network—it's understanding the clinical reality of an environment and writing clever, lightweight pipelines to get the math onto the devices of the people who actually need it.

---
_If you're interested in the code, check out the repository to see exactly how we dumped the trees into JSON and structured the test edge-cases._
