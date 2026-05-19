"""
================================================================================
ACADEMIC PROJECT: SIMPLE JLAM PREDICTIVE MODEL
OBJECTIVE: Train a basic Decision Tree classifier to predict user churn.
================================================================================
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("Starting simple machine learning application...")

# 1. LOAD DATA: Open the features file we made in the last step
df = pd.read_csv('data/ml_features.csv')

# 2. SELECT PREDICTORS: We only look at simple things for our prediction
# We drop identifying text like user_id and our final label 'is_churned'
X = df.drop(columns=['user_id', 'signup_date', 'is_churned'])
y = df['is_churned'] # This is what we want to predict (1 = Left App, 0 = Stayed)

# 3. SPLIT DATA: Save 30% of our data to test if the machine is accurate
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4. CHOOSE MODEL: We use a simple 'Decision Tree' (It works like a visual flow chart)
model = DecisionTreeClassifier(max_depth=3, random_state=42) # Max depth 3 keeps it simple
model.fit(X_train, y_train)

# 5. EVALUATE: Check the accuracy score
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 MODEL ACCURACY RESULTS: {accuracy * 100:.2f}%")

# 6. SAVE ARTIFACTS: Save the model file so our agent can use it later
joblib.dump(model, 'models/churn_model.pkl')
joblib.dump(list(X.columns), 'models/model_features.pkl')
print("✅ Saved machine learning model to models/churn_model.pkl")
