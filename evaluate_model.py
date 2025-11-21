# evaluate_model.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import joblib

# Load model and test data
model = joblib.load('../models/readmission_model.pkl')
X_test = pd.read_csv('../data/processed/X_test.csv')
y_test = pd.read_csv('../data/processed/y_test.csv')

# Predict
y_pred = model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('../Part2_Case_Study/results/confusion_matrix.png')
plt.show()

# Classification Report
report = classification_report(y_test, y_pred)
with open('../Part2_Case_Study/results/metrics.txt', 'w') as f:
    f.write(report)

print("Evaluation completed. Metrics saved in results folder.")
