import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

print("Loading daily_user_states.csv...")
df = pd.read_csv('daily_user_states.csv')
df['date'] = pd.to_datetime(df['date'])

# Sort by user and date to ensure strictly sequential data
df = df.sort_values(by=['user_id', 'date'])

# 1. Component 2: Transition Prediction Modeling (Markov Chains)
print("\n--- Calculating Baseline Transition Probabilities (Markov Chain) ---")
# Shift segment by -1 to capture the 'next day' state for each user
df['next_day_segment'] = df.groupby('user_id')['Segment'].shift(-1)

# Drop the final observation day for each user since we cannot know their "next day"
transitions = df.dropna(subset=['next_day_segment']).copy()

# Calculate the transition matrix
transition_counts = transitions.groupby(['Segment', 'next_day_segment']).size().unstack(fill_value=0)
transition_probs = transition_counts.div(transition_counts.sum(axis=1), axis=0)

print("\nBaseline Transition Probability Matrix:")
print(transition_probs.round(3))

# 2. Component 2: Localized Churn-Risk Scores (XGBoost)
print("\n--- Training XGBoost for Localized Churn-Risk Scores ---")
# Define the churn event as transitioning into the "Drifting" segment
transitions['is_churn_risk'] = (transitions['next_day_segment'] == 'Drifting').astype(int)

# Select the engineered features
features = ['smoothed_logins', 'purchases', 'smoothed_spend', 'ticket_to_purchase_ratio']
X = transitions[features]
y = transitions['is_churn_risk']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the XGBoost Classifier
print("Fitting XGBoost model...")
model = xgb.XGBClassifier(eval_metric='logloss', random_state=42, use_label_encoder=False)
model.fit(X_train, y_train)

# Generate localized risk scores (the probability of moving to 'Drifting')
transitions['churn_risk_score'] = model.predict_proba(X)[:, 1]

# Output basic model performance
y_pred = model.predict(X_test)
print("\nXGBoost Model Performance (Predicting transition to 'Drifting'):")
print(classification_report(y_test, y_pred))

print("\nSample Output with Localized Churn-Risk Scores:")
print(transitions[['user_id', 'date', 'Segment', 'next_day_segment', 'churn_risk_score']].head(10))

# Save the scored dataset for Week 3's Point-in-Time (PIT) logic and Dashboard
transitions.to_csv('scored_transitions.csv', index=False)
print("\nSuccess! Saved localized scores to 'scored_transitions.csv'")
