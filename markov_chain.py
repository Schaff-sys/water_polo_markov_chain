import pandas as pd 
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os 
from pathlib import Path
from scipy import stats 
from io import BytesIO
import base64
from dash import Dash, dcc, html, Input, Output
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st




# Environment Setup
# -------------------
env_path = Path(__file__).resolve().parent / ".env"

print("Loading environment variables from:", env_path)
load_dotenv(dotenv_path=env_path, override=True)

db_user = os.getenv("db_user")
db_password = os.getenv("db_password")
db_host = os.getenv("db_host")
db_port = os.getenv("db_port")
db_name = os.getenv("db_name")

if not all([db_user, db_password, db_host, db_port, db_name]):
        raise ValueError("Variables de entorno incompletas.")

engine = create_engine(f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}")

## Loading and adjusting data
# Read the entire table into a DataFrame
df = pd.read_sql_query(text("SELECT * FROM mergeddatabasesall;"), con=engine)
 
df['event_type'] = ""

df.loc[(df['type']=='Turnover') & (df['turnover_type']=='Lost_Ball'), 'event_type'] = 'Lost_Ball'
df.loc[(df['type']=='Turnover') & (df['turnover_type']=='Clock_Expired'), 'event_type'] = 'Clock_Expired'
df.loc[(df['type']=='Turnover') & (df['turnover_type']=='Offensive_Foul'), 'event_type'] = 'Offensive_Foul'
df.loc[(df['type']=='Turnover') & (df['turnover_type']=='Ball_Under'), 'event_type'] = 'Ball_Under'
df.loc[(df['type']=='Swim_Off'), 'event_type'] = 'Swim_Off'
df.loc[(df['type']=='Exclusion') & (df['exclusion_type']=='Penalty'), 'event_type'] = 'Penalty_Foul'
df.loc[(df['type']=='Exclusion') & (df['exclusion_isDoubleExclusion']==True), 'event_type'] = 'Double_Exclusion'
df.loc[(df['type']=='Exclusion') & (df['exclusion_isPenaltyExclusion']==False) & (df['exclusion_isDoubleExclusion']==False) & (df['exclusion_type']!='Penalty'), 'event_type'] = 'Exclusion'
df.loc[(df['type']=='Shot') & (df['shot_isDirectFromFoul']==True) & (df['shot_isGoal']==True), 'event_type'] = '6_metre_goal'
df.loc[(df['type']=='Shot') & (df['shot_isDirectFromFoul']==True) & (df['shot_isGoal']==False), 'event_type'] = '6_metre_shot'
df.loc[(df['type']=='Shot') & (df['shot_isDirectFromFoul']==False) & (df['shot_isFastBreak']==False) & (df['shot_isGoal']==True), 'event_type'] = 'Goal'
df.loc[(df['type']=='Shot') & (df['shot_isDirectFromFoul']==False) & (df['shot_isFastBreak']==False) & (df['shot_isGoal']==False), 'event_type'] = 'Shot'
df.loc[(df['type']=='Shot') & (df['shot_isFastBreak']==True) & (df['shot_isGoal']==True), 'event_type'] = 'FastBreak_goal'
df.loc[(df['type']=='Shot') & (df['shot_isFastBreak']==True) & (df['shot_isGoal']==False), 'event_type'] = 'FastBreak_shot'
df.loc[(df['type']=='Shot') & (df['shot_type']=='Penalty') & (df['shot_isGoal']==True), 'event_type'] = 'Penalty_goal'
df.loc[(df['type']=='Shot') & (df['shot_type']=='Penalty') & (df['shot_isGoal']==False), 'event_type'] = 'Penalty_shot'
df.loc[(df['type']=='Timeout') | (df['type']=='Card'), 'event_type'] = 'other'



df = df[df['event_type'] != 'Penalty_Foul']

df = df[df['event_type'] != 'Double_Exclusion']
# Create a shifted column for previous event
df['prev_event_type'] = df['event_type'].shift(1)

df['team_id_last'] = df['team_id'].shift(1)

df['team_exchange'] = df['team_id'] != df['team_id_last']

df['period_shifted'] = df['period'].shift(1)

df['change_of_period'] = df['period'] != df['period_shifted']

events = df[['event_type', 'team_exchange', 'change_of_period']].reset_index(drop=True)

events['prev_event_type'] = events['event_type'].shift(1)

df['prev_event_type'] = df['event_type'].shift(1)

attack_ending_events = {
    '6_metre_goal',
    'Ball_Under',
    'Clock_Expired',
    'End_Attack',
    'FastBreak_goal',
    'Goal',
    'Lost_Ball',
    'Offensive_Foul',
    'Penalty_goal',
    'other'
}

# Define which events allow the attack to continue
attack_continuing_events = {
    '6_metre_shot',
    'FastBreak_shot',
    'Shot',
    'Swim_Off',
    'Exclusion',
    'Double_Exclusion',
    'Penalty_shot'
}

# Add the End_Attack pseudo-state
states = sorted(events['event_type'].unique().tolist() + ['End_Attack'])


# Add a pseudo-state for attack end
events['next_event_type'] = events['event_type'].shift(-1)

# Replace next_event_type with 'End_Attack' whenever the team changes
events['next_event_type'] = events.apply(
    lambda row: 'End_Attack' if row['team_exchange'] else row['next_event_type'], axis=1
)

# Update the list of states to include the new pseudo-state
states = sorted(events['event_type'].unique().tolist() + ['End_Attack'])



events['next_event_type_updates'] = events['next_event_type']

events.loc[events['next_event_type'] == 'Swim_Off', 'next_event_type_updates'] = 'End_Attack'
 
events.to_csv('check.csv', index=False)
# Initialize counts matrix
counts = pd.DataFrame(0, index=states, columns=states)



# Loop through events
for i in range(len(events) - 1):
    current_state = events.loc[i, 'event_type']

    # If this event ends the attack → force transition to End_Attack
    if current_state in attack_ending_events:
        counts.loc[current_state, 'End_Attack'] += 1

    # If this event can continue the attack → check if the next event is same team
    elif current_state in attack_continuing_events:
        next_state = events.loc[i, 'next_event_type_updates']
        team_changed = events.loc[i, 'team_exchange']

        if not team_changed and next_state in states:
            counts.loc[current_state, next_state] += 1
        else:
            counts.loc[current_state, 'End_Attack'] += 1

# Save raw counts
counts.to_csv('markov_transition_counts.csv')

# Normalize to get probabilities
transition_matrix = counts.div(counts.sum(axis=1), axis=0).fillna(0)
transition_matrix.to_csv('markov_transition_matrix.csv')


# Model which does not consider individual team possession

events2 = df[['event_type', 'team_exchange', 'change_of_period']].reset_index(drop=True)

events2['prev_event_type'] = events2['event_type'].shift(1)

attack_ending_events = {
    '6_metre_goal',
    'Ball_Under',
    'Clock_Expired',
    'End_Attack',
    'FastBreak_goal',
    'Goal',
    'Lost_Ball',
    'Offensive_Foul',
    'Penalty_goal',
    'other'
}

# Define which events allow the attack to continue
attack_continuing_events = {
    '6_metre_shot',
    'FastBreak_shot',
    'Shot',
    'Swim_Off',
    'Exclusion',
    'Double_Exclusion',
    'Penalty_shot'
}

# Add the End_Attack pseudo-state
states = sorted(events2['event_type'].unique().tolist() + ['End_Attack'])


# Add a pseudo-state for attack end
events2['next_event_type'] = events2['event_type'].shift(-1)

# Update the list of states to include the new pseudo-state
states = sorted(events2['event_type'].unique().tolist() + ['End_Attack'])



events2['next_event_type_updates'] = events2['next_event_type']

events2.loc[events2['next_event_type'] == 'Swim_Off', 'next_event_type_updates'] = 'End_Attack'

events2.to_csv('check.csv', index=False)
# Initialize counts matrix
counts2 = pd.DataFrame(0, index=states, columns=states)
# Loop through events
for i in range(len(events2) - 1):
    current_state = events2.loc[i, 'event_type']
    next_state = events2.loc[i, 'next_event_type_updates']

    # If this event ends the attack → force transition to End_Attack
    if current_state in attack_ending_events:
        counts2.loc[current_state, 'End_Attack'] += 1
    # Otherwise, just transition to the next event regardless of team
    elif current_state in attack_continuing_events:
        if next_state in states:
            counts2.loc[current_state, next_state] += 1
        else:
            counts2.loc[current_state, 'End_Attack'] += 1


# Save raw counts
counts2.to_csv('markov_transition_counts.csv')

# Normalize to get probabilities
transition_matrix = counts2.div(counts2.sum(axis=1), axis=0).fillna(0)
transition_matrix.to_csv('markov_transition_matrix_no_switching.csv')