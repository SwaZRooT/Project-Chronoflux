import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Configuration & Setup
np.random.seed(42)
num_users = 1000
start_date = pd.to_datetime('2023-01-01')
end_date = pd.to_datetime('2023-12-31')
date_range = pd.date_range(start=start_date, end=end_date)
num_days = len(date_range)

# Generate User Profiles with Staggered Sign-ups
users = pd.DataFrame({
    'user_id': range(1, num_users + 1),
    'signup_date': [start_date + timedelta(days=np.random.randint(0, num_days)) for _ in range(num_users)]
})

# Generate Daily Logs
logs = []
for index, user in users.iterrows():
    uid = user['user_id']
    signup = user['signup_date']
    
    active_dates = date_range[date_range >= signup]
    n_active = len(active_dates)
    
    if n_active == 0:
        continue
        
    logins = np.random.poisson(lam=1.5, size=n_active)
    page_views = logins * np.random.randint(1, 10, size=n_active)
    
    purchase_chance = np.random.rand(n_active)
    purchases = np.where(purchase_chance < 0.10, np.random.randint(1, 3, size=n_active), 0)
    
    spend = purchases * np.random.uniform(20.0, 150.0, size=n_active)
    tickets = np.where(np.random.rand(n_active) < 0.02, 1, 0)
    
    user_df = pd.DataFrame({
        'date': active_dates,
        'user_id': uid,
        'logins': logins,
        'page_views': page_views,
        'purchases': purchases,
        'spend': spend,
        'support_tickets': tickets
    })
    logs.append(user_df)

df_logs = pd.concat(logs, ignore_index=True)

# Inject Black Friday Anomalies
black_friday_start = pd.to_datetime('2023-11-24')
black_friday_end = pd.to_datetime('2023-11-27')
bf_mask = (df_logs['date'] >= black_friday_start) & (df_logs['date'] <= black_friday_end)

df_logs.loc[bf_mask, 'logins'] = df_logs.loc[bf_mask, 'logins'] * np.random.randint(3, 6, size=bf_mask.sum())
df_logs.loc[bf_mask, 'purchases'] = df_logs.loc[bf_mask, 'purchases'] + np.random.randint(1, 4, size=bf_mask.sum())
df_logs.loc[bf_mask, 'spend'] = df_logs.loc[bf_mask, 'spend'] * np.random.uniform(1.5, 3.0, size=bf_mask.sum())
df_logs['spend'] = df_logs['spend'].round(2)

# Save the dataset to a CSV file for the next step
df_logs.to_csv('synthetic_user_logs.csv', index=False)

print(f"Success! Generated {len(df_logs)} daily log records for {num_users} users.")
print("Saved to 'synthetic_user_logs.csv'")
