"""
================================================================================
ACADEMIC PROJECT: JLAM FEATURE ENGINEERING PIPELINE
DOMAIN: Predictive Analytics & Behavioral Machine Learning Preprocessing

OBJECTIVE: Ingest raw structural user logs and programmatically synthesize 
mathematical feature matrices. This script handles data reshaping, numeric 
aggregation, and categorical one-hot encoding for model training.
================================================================================
"""

import os
import pandas as pd
import numpy as np

def prepare_jlam_ml_features():
    print("Executing JLAM behavioral feature engineering pipeline...")
    
    # 1. DATA INGESTION: Read raw local transactional files
    users = pd.read_csv('data/users.csv')
    events = pd.read_csv('data/events.csv')
    
    # 2. TARGET LABEL CREATION: Define Churn (1 if user failed to reach 'complete_activity', 0 if active)
    successful_users = events[events['event_name'] == 'complete_activity']['user_id'].unique()
    
    # 3. BEHAVIORAL FEATURE EXTRACTOR
    # Feature A: Total micro-interactions executed inside the application environment
    interaction_counts = events.groupby('user_id').size().reset_index(name='total_app_actions')
    
    # Feature B: In-app operational session duration (in seconds)
    events['timestamp'] = pd.to_datetime(events['timestamp'])
    session_times = events.groupby('user_id')['timestamp'].agg(['min', 'max']).reset_index()
    session_times['total_session_duration_sec'] = (session_times['max'] - session_times['min']).dt.total_seconds()
    
    # 4. RELATIONSHIP COMPOSITION: Merge engineered feature matrices back to user demographics
    ml_matrix = users.merge(interaction_counts, on='user_id', how='left')
    ml_matrix = ml_matrix.merge(session_times[['user_id', 'total_session_duration_sec']], on='user_id', how='left')
    
    # Apply binary matrix targeting rule
    ml_matrix['is_churned'] = ml_matrix['user_id'].apply(lambda uid: 0 if uid in successful_users else 1)
    
    # Handle mathematical nulls by backfilling zero variances
    ml_matrix['total_app_actions'] = ml_matrix['total_app_actions'].fillna(0)
    ml_matrix['total_session_duration_sec'] = ml_matrix['total_session_duration_sec'].fillna(0)
    
    # 5. PREPROCESSING: One-Hot Encode categorical metrics (device type and country codes)
    # This transforms semantic text fields into matrix columns (0 or 1) that ML algorithms can read.
    ml_matrix = pd.get_dummies(ml_matrix, columns=['device_type', 'country'], drop_first=True)
    
    # Ensure binary column maps match standard integer definitions for training engines
    bool_cols = ml_matrix.select_dtypes(include=['bool']).columns
    ml_matrix[bool_cols] = ml_matrix[bool_cols].astype(int)
    
    # 6. PERSISTENCE PERSIST: Save structured array matrix onto local storage disk
    ml_matrix.to_csv('data/ml_features.csv', index=False)
    print("✅ Feature matrix compiled successfully. Saved data/ml_features.csv")

if __name__ == "__main__":
    prepare_jlam_ml_features()
