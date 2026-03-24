"""
Simple Flask web app để đánh giá sentiment của car reviews
"""
import os
import sys
import glob
import re
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score
import joblib

# Fix encoding cho Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')  # type: ignore
    sys.stderr.reconfigure(encoding='utf-8')  # type: ignore

warnings.filterwarnings('ignore')

# ===== CẤU HÌNH =====
# Lấy đường dẫn thư mục hiện tại
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Đánh giá và xếp hạng xe hơi")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_model.pkl")
RANDOM_STATE = 42
MAX_SAMPLES = 15000  # Tăng số lượng mẫu để model học tốt hơn
MAX_SAMPLES = 10000

# ===== HÀM TIỆN ÍCH =====
def normalize_text(s):
    """Chuẩn hóa text"""
    if not isinstance(s, str):
        s = "" if pd.isna(s) else str(s)
    s = s.lower()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def rating_to_sentiment(r):
    """Chuyển rating thành sentiment"""
    try:
        val = float(r)
        if val <= 2.0:
            return "negative"
        elif val >= 4.0:
            return "positive"
        else:
            return "neutral"
    except:
        return None

def load_sample_data():
    """Load một số file CSV làm mẫu"""
    files = glob.glob(os.path.join(DATA_DIR, "*.csv"))[:15]  # Tăng số file để có nhiều dữ liệu hơn
    
    print(f"Đang load {len(files)} CSV files...")
    
    all_data = []
    for filepath in files:
        try:
            df = None
            for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']:
                try:
                    df = pd.read_csv(filepath, encoding=encoding, on_bad_lines='skip', nrows=1000)  # Tăng số dòng mỗi file
                    break
                except:
                    continue
            
            if df is None or df.empty:
                continue
            
            text_col = None
            rating_col = None
            
            # Tìm cột Review chính xác (không phải Review_Date)
            for col in df.columns:
                col_lower = col.lower().strip()
                # Ưu tiên cột có tên chính xác 'review', 'text', 'comment'
                if text_col is None:
                    if col_lower in ['review', 'text', 'comment', 'content']:
                        text_col = col
                    elif 'review' in col_lower and 'date' not in col_lower and 'title' not in col_lower:
                        text_col = col
                
                if rating_col is None and any(x in col_lower for x in ['rating', 'star', 'score']):
                    rating_col = col
            
            # Nếu không tìm thấy, lấy cột text dài nhất
            if text_col is None:
                text_cols = df.select_dtypes(include=['object']).columns.tolist()
                if len(text_cols) > 0:
                    # Chọn cột có độ dài trung bình lớn nhất
                    text_col = max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())  # type: ignore
                else:
                    continue  # Skip file if no text columns found
            
            if rating_col and text_col:
                df['text_clean'] = df[text_col].apply(normalize_text)
                df['rating'] = pd.to_numeric(df[rating_col], errors='coerce')
                df['sentiment'] = df['rating'].apply(rating_to_sentiment)
                
                df = df[df['text_clean'].str.len() > 10]
                df = df.dropna(subset=['sentiment'])
                
                all_data.append(df[['text_clean', 'sentiment']].rename(columns={'text_clean': 'text'}))
                print(f"✓ Loaded {len(df)} records từ {os.path.basename(filepath)}")
        except Exception as e:
            print(f"✗ Lỗi: {os.path.basename(filepath)}")
            continue
    
    if not all_data:
        raise ValueError("Không load được dữ liệu!")
    
    combined = pd.concat(all_data, ignore_index=True)
    
    # Cân bằng dữ liệu - oversample các class thiểu số
    print("\n===== CÂN BẰNG DỮ LIỆU =====")
    sentiment_counts = combined['sentiment'].value_counts()
    max_count = min(sentiment_counts.max(), MAX_SAMPLES // 3)  # Giới hạn mỗi class
    
    balanced_data = []
    for sentiment in ['negative', 'neutral', 'positive']:
        subset = combined[combined['sentiment'] == sentiment]
        if len(subset) < max_count:
            # Oversample nếu ít
            subset = subset.sample(max_count, replace=True, random_state=RANDOM_STATE)
        else:
            # Undersample nếu nhiều
            subset = subset.sample(max_count, random_state=RANDOM_STATE)
        balanced_data.append(subset)
    
    combined = pd.concat(balanced_data, ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)
    
    print(f"Tổng sau cân bằng: {len(combined)} records")
    print(f"Phân bố:\n{combined['sentiment'].value_counts()}")
    
    return combined

def train_model(df):
    """Train model nhanh"""
    print("\n===== TRAINING MODEL =====")
    
    X = df['text']
    y = df['sentiment']
    
    # Debug: Kiểm tra dữ liệu trước khi train
    print(f"\n🔍 Kiểm tra dữ liệu train:")
    print(f"Sample texts (first 3):")
    for i, (text, sent) in enumerate(zip(X.head(3), y.head(3))):
        print(f"  [{sent}] {text[:80]}...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_features=50_000
        )),
        ('clf', LogisticRegression(
            max_iter=500,
            class_weight='balanced',
            random_state=RANDOM_STATE
        ))
    ])
    
    print("Đang training...")
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    print("\n===== KẾT QUẢ =====")
    print(classification_report(y_test, y_pred, digits=3))
    print(f"F1-macro: {f1_score(y_test, y_pred, average='macro'):.3f}")
    
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\n✓ Model saved: {MODEL_PATH}")
    
    return pipeline

def main():
    print("===== TRAINING SENTIMENT MODEL =====\n")
    
    # Kiểm tra và train lại nếu cần
    df = load_sample_data()
    model = train_model(df)
    print("\n✓ Hoàn tất!")

if __name__ == "__main__":
    main()
