import os
import numpy as np
import pandas as pd

class ClinicalDataSynthesizer:
    """
    Generates high-fidelity, clinically realistic synthetic patient Electronic Health Record (EHR) data.
    The dataset includes demographics, vitals, and lab results, with correlations linking these
    vitals and labs to a primary diagnosis class and clinical outcomes (Mortality and Readmission).
    """

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        np.random.seed(self.random_seed)

    def generate_patient_batch(self, n_patients: int = 10000) -> pd.DataFrame:
        print(f"Synthesizing {n_patients} clinical patient records...")

        # 1. Demographics
        patient_ids = [f"PAT_{i:06d}" for i in range(1, n_patients + 1)]
        ages = np.random.randint(18, 90, size=n_patients)
        genders = np.random.choice(["M", "F"], size=n_patients, p=[0.51, 0.49])
        admission_types = np.random.choice(
            ["Emergency", "Urgent", "Elective"], 
            size=n_patients, 
            p=[0.45, 0.30, 0.25]
        )

        # 2. Assign Primary Diagnosis Classes (influences skewed distribution)
        # 0: General, 1: Cardiac, 2: Diabetic, 3: Respiratory
        diagnosis_probs = [0.40, 0.20, 0.25, 0.15]
        diag_classes = np.random.choice(
            [0, 1, 2, 3], 
            size=n_patients, 
            p=diagnosis_probs
        )
        diag_mapping = {0: "General", 1: "Cardiac", 2: "Diabetic", 3: "Respiratory"}
        primary_diagnoses = [diag_mapping[c] for c in diag_classes]

        # 3. Base Vitals and Lab metrics with diagnosis-specific skews
        heart_rate = np.zeros(n_patients)
        systolic_bp = np.zeros(n_patients)
        diastolic_bp = np.zeros(n_patients)
        respiratory_rate = np.zeros(n_patients)
        temperature = np.zeros(n_patients)
        oxygen_sat = np.zeros(n_patients)

        glucose = np.zeros(n_patients)
        creatinine = np.zeros(n_patients)
        wbc_count = np.zeros(n_patients)
        troponin = np.zeros(n_patients)

        for i in range(n_patients):
            dc = diag_classes[i]
            age = ages[i]

            # Base distributions modified by primary diagnosis class
            if dc == 0:  # General
                heart_rate[i] = np.random.normal(75, 10)
                systolic_bp[i] = np.random.normal(120, 12)
                diastolic_bp[i] = np.random.normal(80, 8)
                respiratory_rate[i] = np.random.normal(16, 3)
                temperature[i] = np.random.normal(37.0, 0.4)
                oxygen_sat[i] = np.random.normal(97.5, 1.2)
                
                glucose[i] = np.random.normal(100, 15)
                creatinine[i] = np.random.normal(0.9, 0.2)
                wbc_count[i] = np.random.normal(7.2, 1.8)
                troponin[i] = np.random.exponential(0.01)

            elif dc == 1:  # Cardiac
                # Tachycardia skew, higher BP or hypotension if severe, high troponin
                heart_rate[i] = np.random.normal(88, 15)
                systolic_bp[i] = np.random.normal(135, 20)  # hypertension skew
                diastolic_bp[i] = np.random.normal(88, 12)
                respiratory_rate[i] = np.random.normal(18, 4)
                temperature[i] = np.random.normal(36.9, 0.4)
                oxygen_sat[i] = np.random.normal(95.0, 2.5)  # slightly hypoxic
                
                glucose[i] = np.random.normal(110, 20)
                creatinine[i] = np.random.normal(1.2, 0.4)  # cardiorenal skew
                wbc_count[i] = np.random.normal(8.0, 2.5)
                # Elevated troponin is key clinical marker for myocardial injury
                troponin[i] = np.random.exponential(0.8) + np.random.choice([0.0, 1.5], p=[0.7, 0.3])

            elif dc == 2:  # Diabetic
                # Extremely high glucose, high BP
                heart_rate[i] = np.random.normal(78, 10)
                systolic_bp[i] = np.random.normal(130, 15)
                diastolic_bp[i] = np.random.normal(84, 10)
                respiratory_rate[i] = np.random.normal(16, 3)
                temperature[i] = np.random.normal(37.0, 0.4)
                oxygen_sat[i] = np.random.normal(97.0, 1.5)
                
                glucose[i] = np.random.normal(210, 60)  # Skewed glucose levels
                creatinine[i] = np.random.normal(1.4, 0.5)  # diabetic nephropathy
                wbc_count[i] = np.random.normal(7.8, 2.0)
                troponin[i] = np.random.exponential(0.02)

            elif dc == 3:  # Respiratory
                # High respiratory rate, severe hypoxia, fever if infectious
                heart_rate[i] = np.random.normal(92, 12)
                systolic_bp[i] = np.random.normal(122, 15)
                diastolic_bp[i] = np.random.normal(78, 10)
                respiratory_rate[i] = np.random.normal(24, 6)  # Tachypnea
                temperature[i] = np.random.normal(37.4, 0.8)  # Fever risk
                oxygen_sat[i] = np.random.normal(91.0, 4.0)  # Hypoxia skew
                
                glucose[i] = np.random.normal(115, 25)
                creatinine[i] = np.random.normal(0.9, 0.3)
                wbc_count[i] = np.random.normal(9.5, 3.5)  # High WBC from infection
                troponin[i] = np.random.exponential(0.03)

        # Clip values to realistic medical ranges
        heart_rate = np.clip(heart_rate, 40, 180)
        systolic_bp = np.clip(systolic_bp, 70, 220)
        diastolic_bp = np.clip(diastolic_bp, 40, 130)
        respiratory_rate = np.clip(respiratory_rate, 8, 50)
        temperature = np.clip(temperature, 35.0, 41.5)
        oxygen_sat = np.clip(oxygen_sat, 70.0, 100.0)
        glucose = np.clip(glucose, 40, 600)
        creatinine = np.clip(creatinine, 0.3, 10.0)
        wbc_count = np.clip(wbc_count, 1.0, 40.0)
        troponin = np.clip(troponin, 0.0, 25.0)

        # 4. Define Clinical Risk (Logit equations for outcome determination)
        # Mortality outcome probability
        mortality_logit = (
            0.04 * (ages - 60)
            + 0.05 * (heart_rate - 75)
            + 0.02 * (systolic_bp - 120) * (systolic_bp > 120)
            + 0.04 * (100 - systolic_bp) * (systolic_bp < 100) # hypotension risk
            + 0.25 * (20 - respiratory_rate) * (respiratory_rate < 12)
            + 0.15 * (respiratory_rate - 16) * (respiratory_rate > 16)
            + 0.60 * (37.0 - temperature) * (temperature < 36.0) # hypothermia
            + 0.40 * (temperature - 37.0) * (temperature > 38.5) # high fever
            + 0.35 * (95.0 - oxygen_sat) * (oxygen_sat < 95.0) # hypoxemia
            + 0.005 * (glucose - 140) * (glucose > 140)
            + 0.50 * (creatinine - 1.2) * (creatinine > 1.2) # renal failure
            + 0.12 * (wbc_count - 10.0) * (wbc_count > 10.0) # sepsis risk
            + 0.80 * troponin # myocardial infarction marker
            - 5.0 # intercept to make mortality rate realistic (~5-8%)
        )

        mortality_prob = 1 / (1 + np.exp(-mortality_logit))
        mortality = np.random.binomial(1, mortality_prob)

        # Readmission outcome probability (within 30 days)
        readmission_logit = (
            0.02 * (ages - 50)
            + 0.40 * (admission_types == "Emergency")
            + 0.20 * (admission_types == "Urgent")
            + 0.003 * (glucose - 120) * (glucose > 120)
            + 0.30 * (diag_classes == 2) # diabetics have higher readmission risk
            + 0.25 * (diag_classes == 1) # cardiac has high readmission risk
            + 0.35 * (creatinine - 1.0) * (creatinine > 1.0)
            + 0.10 * (wbc_count - 11.0) * (wbc_count > 11.0)
            + 0.80 * mortality # if dead, no readmission, but we handle that in final check
            - 2.0 # intercept for realistic readmission rate (~15-20%)
        )

        readmission_prob = 1 / (1 + np.exp(-readmission_logit))
        readmission = np.random.binomial(1, readmission_prob)
        # Patient who dies cannot be readmitted
        readmission[mortality == 1] = 0

        # Create DataFrame
        df = pd.DataFrame({
            "patient_id": patient_ids,
            "age": ages,
            "gender": genders,
            "admission_type": admission_types,
            "primary_diagnosis": primary_diagnoses,
            "heart_rate": np.round(heart_rate, 1),
            "systolic_bp": np.round(systolic_bp, 1),
            "diastolic_bp": np.round(diastolic_bp, 1),
            "respiratory_rate": np.round(respiratory_rate, 1),
            "temperature": np.round(temperature, 2),
            "oxygen_saturation": np.round(oxygen_sat, 1),
            "glucose": np.round(glucose, 1),
            "creatinine": np.round(creatinine, 2),
            "wbc_count": np.round(wbc_count, 2),
            "troponin": np.round(troponin, 4),
            "mortality": mortality,
            "readmission": readmission
        })

        return df

    def save_synthetic_data(self, df: pd.DataFrame, output_dir: str = "backend/data") -> str:
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, "synthetic_patients.csv")
        df.to_csv(file_path, index=False)
        print(f"Saved synthetic patient records to {file_path}")
        return file_path

if __name__ == "__main__":
    synthesizer = ClinicalDataSynthesizer(random_seed=42)
    df = synthesizer.generate_patient_batch(10000)
    synthesizer.save_synthetic_data(df)
    
    # Print Quick Diagnostic Reports
    print("\n--- CLINICAL OUTCOMES ---")
    print(f"Total Cohort Size: {len(df)}")
    print(f"Mortality Rate: {df['mortality'].mean():.2%}")
    print(f"30-day Readmission Rate: {df['readmission'].mean():.2%}")
    
    print("\n--- PRIMARY DIAGNOSIS SPLITS ---")
    print(df["primary_diagnosis"].value_counts(normalize=True))
    
    print("\n--- CLINICAL CORRELATIONS (MORTALITY) ---")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlations = df[numeric_cols].corr()["mortality"].sort_values(ascending=False)
    print(correlations)
