import os
import glob
import pandas as pd

DATA_DIR = r"Đánh giá và xếp hạng xe hơi"

# Kiểm tra 1 file mẫu
files = glob.glob(os.path.join(DATA_DIR, "*.csv"))[:3]

for filepath in files:
    print(f"\n{'='*70}")
    print(f"File: {os.path.basename(filepath)}")
    print('='*70)
    
    try:
        df = pd.read_csv(filepath, encoding='utf-8-sig', nrows=10)
        print(f"Columns: {list(df.columns)}")
        print(f"\nFirst 5 rows:")
        print(df.head())
    except Exception as e:
        print(f"Error: {e}")
