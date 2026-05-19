"""
# ==============================================================================
# ACADEMIC PROJECT GOAL & MARKSHEET DOCUMENTATION
# PROJECT TARGET: JLAM AI Buddy Platform Analytics
# ANALYSIS OBJECTIVE: Measuring Overall Engagement & Critical Drop-Off Points
# ==============================================================================

## 1. Business Problem & Project Context
Following the launch of the 'Je Leefstijl Als Medicijn' (JLAM) AI Buddy app, the
organization needs to shift from descriptive analytics to automated platform 
investigation. User research has proven that live coaches are losing importance 
relative to immediate app features. Therefore, this project implements a 
fully autonomous data agent to audit user interaction habits.

## 2. Platform Funnel Architecture
This script maps out a chronological consumer health tech funnel to measure 
overall engagement and surface hidden drop-off friction points across 5 stages:
  1. app_open           -> User boots up the JLAM tracking interface.
  2. energy_check_in    -> User inputs daily mental/physical parameters.
  3. view_recommendation-> AI Buddy generates optimized habit task routines.
  4. start_activity     -> User acts and initiates lifestyle habit tasks.
  5. complete_activity  -> Habit completed; daily engagement streak secured.

## 3. Synthetic Data Science Design
We establish an experimental bottleneck between 'view_recommendation' and 
'start_activity' where conversion drops drastically to 40%. This provides a 
clear data problem for our upcoming autonomous LangChain agent to investigate.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Ensure local persistence directories exist correctly for assignment artifacts
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("Starting JLAM App Platform dataset generation...")

# 1. GENERATE JLAM USER PROFILES (Demographic Context)
np.random.seed(42) # Enforces strict academic reproducibility for grading
num_users = 1000

user_ids = list(range(1, num_users + 1))
countries = np.random.choice(['NL', 'BE', 'DE'], size=num_users, p=[0.7, 0.2, 0.1])
devices = np.random.choice(['iOS', 'Android'], size=num_users, p=[0.6, 0.4])

start_date = datetime(2026, 1, 1)
signup_dates = [start_date + timedelta(days=int(np.random.randint(0, 30)), 
                                      hours=int(np.random.randint(0, 24)), 
                                      minutes=int(np.random.randint(0, 60))) for _ in range(num_users)]

df_users = pd.DataFrame({
    'user_id': user_ids,
    'signup_date': [dt.strftime('%Y-%m-%d %H:%M:%S') for dt in signup_dates],
    'device_type': devices,
    'country': countries
})
df_users.to_csv('data/users.csv', index=False)
print("Saved data/users.csv")

# 2. GENERATE CHRONOLOGICAL ACTIVITY LOGS (The App Usage Funnel)
event_logs = []

for idx, row in df_users.iterrows():
    u_id = row['user_id']
    current_time = datetime.strptime(row['signup_date'], '%Y-%m-%d %H:%M:%S')
    
    # Stage 1: Core app activation entry
    event_logs.append([u_id, 'app_open', current_time.strftime('%Y-%m-%d %H:%M:%S')])
    
    # Stage 2: 90% of users proceed to check in their energy levels
    if np.random.rand() < 0.90:
        current_time += timedelta(seconds=int(np.random.randint(15, 45)))
        event_logs.append([u_id, 'energy_check_in', current_time.strftime('%Y-%m-%d %H:%M:%S')])
        
        # Stage 3: 85% view their personalized AI Buddy recommendation
        if np.random.rand() < 0.85:
            current_time += timedelta(seconds=int(np.random.randint(10, 30)))
            event_logs.append([u_id, 'view_recommendation', current_time.strftime('%Y-%m-%d %H:%M:%S')])
            
            # DESIGNED CRITICAL BOTTLENECK LAYER:
            # Only 40% of users actually start the activity after viewing it.
            if np.random.rand() < 0.40:
                current_time += timedelta(seconds=int(np.random.randint(10, 60)))
                event_logs.append([u_id, 'start_activity', current_time.strftime('%Y-%m-%d %H:%M:%S')])
                
                # Stage 5: 80% of those who start will successfully lock in their daily habit
                if np.random.rand() < 0.80:
                    current_time += timedelta(minutes=int(np.random.randint(15, 45)))
                    event_logs.append([u_id, 'complete_activity', current_time.strftime('%Y-%m-%d %H:%M:%S')])

df_events = pd.DataFrame(event_logs, columns=['user_id', 'event_name', 'timestamp'])
df_events.to_csv('data/events.csv', index=False)
print("Saved data/events.csv")
print("🎉 Pure JLAM App Platform Datasets Generated Successfully!")


