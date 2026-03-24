import os
import glob
import pandas as pd

DATA_DIR = r"Đánh giá và xếp hạng xe hơi"
files = glob.glob(os.path.join(DATA_DIR, "*.csv"))[:1]

for filepath in files:
    df = pd.read_csv(filepath, encoding='utf-8-sig', nrows=20)
    
    print(f"File: {os.path.basename(filepath)}")
    print(f"\nSample reviews with ratings:\n")
    
    for idx, row in df.head(10).iterrows():
        rating = row.get('Rating', 'N/A')
        review = row.get('Review', 'N/A')
        
        if pd.notna(review) and len(str(review)) > 20:
            print(f"Rating: {rating} | Review: {str(review)[:100]}...")
            print()
