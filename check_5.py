import pandas as pd 
df = pd.read_excel('train_data/data_1_with_time_features.xlsx') 
cols_to_keep = ['Date', 'Tout', 'Tin', 'RH', 'Load', 'Ts', 'Tr'] 
df = df[cols_to_keep] 
df['Date'] = pd.to_datetime(df['Date'], errors='coerce') 
df = df.dropna(subset=['Date']) 
df = df.sort_values('Date').drop_duplicates(subset=['Date']).set_index('Date') 
print('Data 1 info:', len(df)) 
df_5 = df.resample('5min').mean() 
print('Data 5 resampled len:', len(df_5)) 
