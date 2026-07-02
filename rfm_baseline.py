import pandas as pd
import datetime as dt

# 1. Load the synthetic data
print("Loading synthetic_user_logs.csv...")
df = pd.read_csv('synthetic_user_logs.csv')
df['date'] = pd.to_datetime(df['date'])

# 2. Set the "rear-view mirror" observation date to the end of the year
observation_date = df['date'].max() + dt.timedelta(days=1)

# 3. Filter for purchase events to calculate RFM
purchases_df = df[df['purchases'] > 0].copy()

# 4. Calculate Recency, Frequency, and Monetary values per user
rfm = purchases_df.groupby('user_id').agg({
    'date': lambda x: (observation_date - x.max()).days, # Recency: days since last purchase
    'purchases': 'sum',                                  # Frequency: total purchases
    'spend': 'sum'                                       # Monetary: total spend
}).reset_index()

rfm.rename(columns={'date': 'Recency', 'purchases': 'Frequency', 'spend': 'Monetary'}, inplace=True)

# Add back users with no purchases (assigning them default/worst-case values)
all_users = pd.DataFrame({'user_id': df['user_id'].unique()})
rfm = pd.merge(all_users, rfm, on='user_id', how='left').fillna({'Recency': 999, 'Frequency': 0, 'Monetary': 0})

# 5. Apply the Arbitrary, Static Thresholds (The "Illusion" of RFM)
def assign_rfm_segment(row):
    # Static, hardcoded thresholds that fail to capture behavioral nuances
    if row['Monetary'] > 500 and row['Frequency'] >= 5 and row['Recency'] <= 30:
        return 'VIP'
    elif row['Recency'] > 90:
        return 'Churned/At-Risk'
    elif row['Monetary'] > 200:
        return 'High Spender'
    else:
        return 'Standard'

rfm['Segment'] = rfm.apply(assign_rfm_segment, axis=1)

# 6. Display results
print("\n--- The Illusion of RFM: Static Segmentation Results ---")
print(rfm['Segment'].value_counts())
print("\nSample RFM Output:")
print(rfm.head())

# Save to CSV
rfm.to_csv('static_rfm_baseline.csv', index=False)
print("\nSuccess! Saved static baseline to 'static_rfm_baseline.csv'")
