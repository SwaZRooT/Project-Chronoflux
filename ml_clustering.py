import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("Loading synthetic_user_logs.csv...")
df = pd.read_csv('synthetic_user_logs.csv')
df['date'] = pd.to_datetime(df['date'])

# Sort for rolling calculations
df = df.sort_values(by=['user_id', 'date'])

# 1. Feature Engineering: 14-Day Rolling Windows & Anomaly Smoothing
print("Engineering time-windowed features and smoothing anomalies...")
# Smooth anomalies (e.g., Black Friday) by capping daily logins and spend to the 95th percentile
login_cap = df['logins'].quantile(0.95)
spend_cap = df['spend'].quantile(0.95)
df['smoothed_logins'] = df['logins'].clip(upper=login_cap)
df['smoothed_spend'] = df['spend'].clip(upper=spend_cap)

# Calculate 14-day rolling metrics per user
df.set_index('date', inplace=True)
rolling_df = df.groupby('user_id')[['smoothed_logins', 'purchases', 'smoothed_spend', 'support_tickets']].rolling('14D').sum().reset_index()

# Calculate specific features (e.g., Ratio of support tickets to purchases)
rolling_df['ticket_to_purchase_ratio'] = rolling_df['support_tickets'] / (rolling_df['purchases'] + 1) # +1 to avoid division by zero

# Determine user tenure (days since first log) to implement the "Discovery" routing
first_log_dates = df.groupby('user_id').apply(lambda x: x.index.min()).reset_index(name='first_log_date')
rolling_df = rolling_df.merge(first_log_dates, on='user_id')
rolling_df['tenure_days'] = (rolling_df['date'] - rolling_df['first_log_date']).dt.days

# 2. Introductory Routing Logic (Edge Case Handling)
print("Routing new users to 'Discovery' segment...")
discovery_mask = rolling_df['tenure_days'] < 14
discovery_users = rolling_df[discovery_mask].copy()
discovery_users['Segment'] = 'Discovery'

# Users ready for the ML Pipeline
ml_ready_users = rolling_df[~discovery_mask].copy()

# 3. Unsupervised Behavioral Clustering (K-Means)
print("Training K-Means model on mature users...")
features = ['smoothed_logins', 'purchases', 'smoothed_spend', 'ticket_to_purchase_ratio']
X = ml_ready_users[features]

# Select features
features = ['smoothed_logins', 'purchases', 'smoothed_spend', 'ticket_to_purchase_ratio']
X = ml_ready_users[features]

# Standardize the features first
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=features)

# FALLBACK STRATEGY: Apply custom business weights to guide the clustering
# For example: We want the model to heavily prioritize 'purchases' and 'smoothed_spend'
weights = {
    'smoothed_logins': 1.0,           # Baseline weight
    'purchases': 3.0,                 # 3x importance
    'smoothed_spend': 2.5,            # 2.5x importance
    'ticket_to_purchase_ratio': 1.5   # 1.5x importance
}

for feature, weight in weights.items():
    X_scaled[feature] = X_scaled[feature] * weight

# Now fit the K-Means model on the heavily weighted data
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
ml_ready_users['cluster_id'] = kmeans.fit_predict(X_scaled)

# Map numeric clusters to loyalty-native states
cluster_mapping = {
    0: 'Steady Scrollers',
    1: 'High-Value Sleepers',
    2: 'Engaged',
    3: 'Drifting'
}
ml_ready_users['Segment'] = ml_ready_users['cluster_id'].map(cluster_mapping)

# Combine the datasets back together
final_daily_states = pd.concat([discovery_users, ml_ready_users.drop(columns=['cluster_id'])])
final_daily_states = final_daily_states.sort_values(by=['user_id', 'date'])

print("\n--- Daily Segment Distribution ---")
print(final_daily_states['Segment'].value_counts())

# Save daily states for the Transition Prediction Modeling
final_daily_states.to_csv('daily_user_states.csv', index=False)
print("\nSuccess! Saved daily user states to 'daily_user_states.csv'")
