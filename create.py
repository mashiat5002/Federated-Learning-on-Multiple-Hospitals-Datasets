import pandas as pd
import numpy as np

# np.random.seed(42)
n = 40000

# Generate Patient IDs like AIZ0001, AIZ0002, ...
patient_ids = ['AIZ' + str(i).zfill(4) for i in range(1, n+1)]

# Numerical and categorical data
ages = np.random.randint(30, 80, n)
sex = np.random.choice(['Male', 'Female'], n)
cholesterol = np.random.randint(150, 360, n)

# Blood Pressure as Systolic/Diastolic
systolic = np.random.randint(90, 180, n)
diastolic = np.random.randint(60, 120, n)
blood_pressure = [f"{s}/{d}" for s, d in zip(systolic, diastolic)]

heart_rate = np.random.randint(60, 120, n)
diabetes = np.random.randint(0, 2, n)
family_history = np.random.randint(0, 2, n)
smoking = np.random.randint(0, 2, n)
obesity = np.random.randint(0, 2, n)
alcohol = np.random.randint(0, 2, n)
exercise_hours = np.random.uniform(0, 15, n).round(2)
diet = np.random.choice(['Average', 'Balanced', 'High Fat', 'Low Carb', 'Vegetarian'], n)
previous_heart = np.random.randint(0, 2, n)
medication = np.random.randint(0, 2, n)
stress = np.random.randint(1, 11, n)
sedentary_hours = np.random.uniform(0, 15, n).round(2)
income = np.random.randint(20000, 150000, n)
bmi = np.random.uniform(18.5, 40, n).round(2)
triglycerides = np.random.randint(50, 300, n)
physical_days = np.random.randint(0, 7, n)
sleep_hours = np.random.uniform(4, 10, n).round(2)
country = np.random.choice(['USA', 'UK', 'India', 'Germany', 'Brazil', 'Japan', 'Argentina'], n)
continent = np.random.choice(['North America', 'Europe', 'Asia', 'South America'], n)
hemisphere = np.random.choice(['Northern Hemisphere', 'Southern Hemisphere'], n)

# Combine into DataFrame
df = pd.DataFrame({
    'Patient ID': patient_ids,
    'Age': ages,
    'Sex': sex,
    'Cholesterol': cholesterol,
    'Blood Pressure': blood_pressure,
    'Heart Rate': heart_rate,
    'Diabetes': diabetes,
    'Family History': family_history,
    'Smoking': smoking,
    'Obesity': obesity,
    'Alcohol Consumption': alcohol,
    'Exercise Hours Per Week': exercise_hours,
    'Diet': diet,
    'Previous Heart Problems': previous_heart,
    'Medication Use': medication,
    'Stress Level': stress,
    'Sedentary Hours Per Day': sedentary_hours,
    'Income': income,
    'BMI': bmi,
    'Triglycerides': triglycerides,
    'Physical Activity Days Per Week': physical_days,
    'Sleep Hours Per Day': sleep_hours,
    'Country': country,
    'Continent': continent,
    'Hemisphere': hemisphere,
})

# Heart Attack Risk as binary
risk_score = (
    0.02*df['Age'] + 
    0.01*df['Cholesterol'] + 
    0.5*df['Diabetes'] + 
    0.3*df['Family History'] + 
    0.2*df['Smoking'] + 
    0.25*df['Obesity'] + 
    0.2*df['Previous Heart Problems'] + 
    0.1*df['Stress Level']
)
df['Heart Attack Risk'] = (risk_score > risk_score.median()).astype(int)

# Save CSV
df.to_csv('Heart_attack_dataset_set_D.csv', index=False)
print("CSV file created: Heart_attack_dataset_40k_realistic.csv")
