import pandas as pd
import numpy as np

def analyze(file_path):
    print(f"\nAnalyzing data: {file_path}")
    df = pd.read_excel(file_path)
    target = df.iloc[:, -1] # Assuming last column is target as in create_sequences 
    t_len = len(target)
    split_idx = int(t_len * 0.8)
    
    train_y = target.iloc[:split_idx]
    test_y = target.iloc[split_idx:]
    
    print(f"Overall Target - Mean: {target.mean():.2f}, Min: {target.min():.2f}, Max: {target.max():.2f}, Std: {target.std():.2f}, Zeros: {(target == 0).sum()}/{t_len}")
    print(f"Train Target   - Mean: {train_y.mean():.2f}, Min: {train_y.min():.2f}, Max: {train_y.max():.2f}, Std: {train_y.std():.2f}, Zeros: {(train_y == 0).sum()}/{len(train_y)}")
    print(f"Test Target    - Mean: {test_y.mean():.2f}, Min: {test_y.min():.2f}, Max: {test_y.max():.2f}, Std: {test_y.std():.2f}, Zeros: {(test_y == 0).sum()}/{len(test_y)}")

analyze('data_60.xlsx')
analyze('data_30.xlsx')
