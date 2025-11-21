# preprocessing.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# Load dataset
data = pd.read_csv('../data/raw/hospital_raw_data.csv')

# 1. Handle missing values
imputer = SimpleImputer(strategy='median')
data[['age', 'blood_pressure', 'cholesterol']] = imputer.fit_transform(data[['age', 'blood_pressure', 'cholesterol']])

# 2. Encode categorical features
categorical_features = ['gender', 'diagnosis_code']
encoder = OneHotEncoder(drop='first', sparse=False)
encoded = pd.DataFrame(encoder.fit_transform(data[categorical_features]), columns=encoder.get_feature_names_out())
data = data.drop(categorical_features, axis=1)
data = pd.concat([data, encoded], axis=1)

# 3. Feature Scaling
scaler = StandardScaler()
numerical_features = ['age', 'blood_pressure', 'cholesterol', 'length_of_stay']
data[numerical_features] = scaler.fit_transform(data[numerical_features])

# 4. Split into features and target
X = data.drop('readmission', axis=1)
y = data['readmission']

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Save processed data
X_train.to_csv('../data/processed/X_train.csv', index=False)
X_test.to_csv('../data/processed/X_test.csv', index=False)
y_train.to_csv('../data/processed/y_train.csv', index=False)
y_test.to_csv('../data/processed/y_test.csv', index=False)

print("Data preprocessing completed.")
