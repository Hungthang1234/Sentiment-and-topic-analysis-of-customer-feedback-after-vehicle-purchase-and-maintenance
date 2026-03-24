"""
Training script với nhiều mô hình (từ notebook sentiment_&_topic_analysis_4.ipynb)
Bao gồm: TF-IDF + LinearSVC, TF-IDF + LogisticRegression
"""
import os
import sys
import glob
import re
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import joblib
from training_logger import save_training_log

# Fix encoding cho Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')  # type: ignore
    sys.stderr.reconfigure(encoding='utf-8')  # type: ignore

warnings.filterwarnings('ignore')

# ===== CẤU HÌNH =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Đánh giá và xếp hạng xe hơi")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RANDOM_STATE = 42
MAX_SAMPLES = 30000  # Tăng lên vì có nhiều dữ liệu hơn
USE_GROUP_SPLIT = False  # Tắt GroupSplit để có kết quả tốt hơn cho production
MAX_ROWS_PER_FILE = 2000  # Tăng số dòng đọc mỗi file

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

def extract_brand_from_filename(path: str) -> str:
    """Trích xuất tên hãng từ tên file"""
    base = os.path.splitext(os.path.basename(path))[0]
    base = re.sub(r'(?i)^scrap+p?ed?_?car?_?reviews?[_-]?', '', base)
    base = base.replace('Scraped_Car_Review_', '').replace('Scraped_Car_Reviews_', '')
    base = base.replace('Scrapped_Car_Reviews_', '').replace('Scrapped_Car_Review_', '')
    brand = re.sub(r'[_-]+', ' ', base).strip()
    return brand.title()

def load_sample_data():
    """Load dữ liệu từ CSV files"""
    patterns = [
        "Scraped_Car_Review_*.csv",
        "Scraped_Car_Reviews_*.csv",
        "Scrapped_Car_Review_*.csv",
        "Scrapped_Car_Reviews_*.csv"
    ]
    
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(DATA_DIR, pattern)))
    
    files = sorted(set(files))  # Load TẤT CẢ files
    
    print(f"Đang load {len(files)} CSV files...")
    
    all_data = []
    for filepath in files:
        try:
            df = None
            for encoding in ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']:
                try:
                    df = pd.read_csv(filepath, encoding=encoding, on_bad_lines='skip', nrows=MAX_ROWS_PER_FILE)
                    break
                except:
                    continue
            
            if df is None or df.empty:
                continue
            
            # Tìm cột text - ưu tiên cột 'Review' chính xác
            text_col = None
            rating_col = None
            
            for col in df.columns:
                col_lower = col.lower().strip()
                if text_col is None:
                    if col_lower in ['review', 'text', 'comment', 'content']:
                        text_col = col
                    elif 'review' in col_lower and 'date' not in col_lower and 'title' not in col_lower:
                        text_col = col
                
                if rating_col is None and any(x in col_lower for x in ['rating', 'star', 'score']):
                    rating_col = col
            
            if text_col is None:
                text_cols = df.select_dtypes(include=['object']).columns.tolist()
                if len(text_cols) > 0:
                    text_col = max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())  # type: ignore
            
            if text_col is None or rating_col is None:
                continue
            
            # Xử lý dữ liệu
            brand = extract_brand_from_filename(filepath)
            df['text_clean'] = df[text_col].apply(normalize_text)
            df['rating'] = pd.to_numeric(df[rating_col], errors='coerce')
            df['sentiment'] = df['rating'].apply(rating_to_sentiment)
            df['brand'] = brand
            
            # Lọc dữ liệu
            df = df[df['text_clean'].str.len() > 10]
            df = df.dropna(subset=['sentiment', 'brand'])
            
            all_data.append(df[['text_clean', 'sentiment', 'brand']].rename(columns={'text_clean': 'text'}))
            print(f"✓ Loaded {len(df)} records từ {os.path.basename(filepath)} (Brand: {brand})")
        except Exception as e:
            print(f"✗ Lỗi: {os.path.basename(filepath)} - {e}")
            continue
    
    if not all_data:
        raise ValueError("Không load được dữ liệu!")
    
    combined = pd.concat(all_data, ignore_index=True)
    
    # Cân bằng dữ liệu
    print("\n===== CÂN BẰNG DỮ LIỆU =====")
    sentiment_counts = combined['sentiment'].value_counts()
    max_count = min(sentiment_counts.max(), MAX_SAMPLES // 3)
    
    balanced_data = []
    for sentiment in ['negative', 'neutral', 'positive']:
        subset = combined[combined['sentiment'] == sentiment]
        if len(subset) < max_count:
            subset = subset.sample(max_count, replace=True, random_state=RANDOM_STATE)
        else:
            subset = subset.sample(max_count, random_state=RANDOM_STATE)
        balanced_data.append(subset)
    
    combined = pd.concat(balanced_data, ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)
    
    print(f"Tổng sau cân bằng: {len(combined)} records")
    print(f"Phân bố:\n{combined['sentiment'].value_counts()}")
    
    return combined

def train_models(df):
    """Train nhiều model và so sánh"""
    print(f"\n===== CHIA DỮ LIỆU ({'GroupSplit' if USE_GROUP_SPLIT else 'Stratified Split'}) =====")
    
    X_text = df['text'].values
    y_label = df['sentiment'].values
    g_brand = df['brand'].values
    
    if USE_GROUP_SPLIT:
        # GroupShuffleSplit để tránh data leakage giữa các hãng (cho research)
        from sklearn.model_selection import GroupShuffleSplit
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
        train_idx, test_idx = next(gss.split(X_text, y_label, groups=g_brand))
        
        train_brands = set(g_brand[train_idx])
        test_brands = set(g_brand[test_idx])
        overlap = train_brands & test_brands
        print(f"Brands in train: {len(train_brands)}, test: {len(test_brands)}, overlap: {len(overlap)}")
    else:
        # Stratified split thông thường (tốt hơn cho production)
        from sklearn.model_selection import train_test_split
        train_idx, test_idx = train_test_split(
            range(len(X_text)), 
            test_size=0.2, 
            random_state=RANDOM_STATE,
            stratify=y_label
        )
    
    X_train, X_test = X_text[train_idx], X_text[test_idx]
    y_train, y_test = y_label[train_idx], y_label[test_idx]
    
    print(f"Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    
    print("\n🔍 Kiểm tra dữ liệu train (3 mẫu đầu):")
    for i in range(min(3, len(X_train))):
        print(f"  [{y_train[i]}] {X_train[i][:80]}...")
    
    # ===== MODEL 1: TF-IDF + LinearSVC =====
    print("\n" + "="*70)
    print("MODEL 1: TF-IDF + LinearSVC")
    print("="*70)
    
    # Tính class weights
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    wmap = {c: w for c, w in zip(classes, weights)}
    sample_weights = np.array([wmap[s] for s in y_train])
    
    m1 = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=3,
            max_features=200_000
        )),
        ('clf', LinearSVC(random_state=RANDOM_STATE))
    ])
    
    print("Đang training LinearSVC...")
    m1.fit(X_train, y_train, clf__sample_weight=sample_weights)
    
    pred1 = m1.predict(X_test)
    print("\n📊 Kết quả Model 1:")
    print(classification_report(y_test, pred1, digits=4))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, pred1, labels=["negative", "neutral", "positive"]))
    print(f"\n✅ F1-Macro: {f1_score(y_test, pred1, average='macro'):.4f}")
    
    # Lưu model
    m1_path = os.path.join(MODEL_DIR, "m1_tfidf_linearsvc.pkl")
    joblib.dump(m1, m1_path)
    print(f"✓ Saved: {m1_path}")
    
    # ===== MODEL 2: TF-IDF + Logistic Regression =====
    print("\n" + "="*70)
    print("MODEL 2: TF-IDF + Logistic Regression")
    print("="*70)
    
    m2 = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=3,
            max_features=200_000
        )),
        ('clf', LogisticRegression(
            max_iter=500,
            solver='liblinear',
            class_weight='balanced',
            random_state=RANDOM_STATE
        ))
    ])
    
    print("Đang training Logistic Regression...")
    m2.fit(X_train, y_train)
    
    pred2 = m2.predict(X_test)
    print("\n📊 Kết quả Model 2:")
    print(classification_report(y_test, pred2, digits=4))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, pred2, labels=["negative", "neutral", "positive"]))
    print(f"\n✅ F1-Macro: {f1_score(y_test, pred2, average='macro'):.4f}")
    
    # Lưu model
    m2_path = os.path.join(MODEL_DIR, "m2_tfidf_logreg.pkl")
    joblib.dump(m2, m2_path)
    print(f"✓ Saved: {m2_path}")
    
    # Lưu model mặc định (LogReg vì thường tốt hơn và có probability)
    default_path = os.path.join(MODEL_DIR, "sentiment_model.pkl")
    joblib.dump(m2, default_path)
    print(f"✓ Saved default model: {default_path}")
    
    # ===== SO SÁNH =====
    print("\n" + "="*70)
    print("SO SÁNH CÁC MODEL")
    print("="*70)
    
    comparison = pd.DataFrame({
        'Model': ['LinearSVC', 'LogisticRegression'],
        'F1-Macro': [
            f1_score(y_test, pred1, average='macro'),
            f1_score(y_test, pred2, average='macro')
        ],
        'F1-Negative': [
            f1_score(y_test, pred1, labels=['negative'], average='macro'),
            f1_score(y_test, pred2, labels=['negative'], average='macro')
        ],
        'F1-Neutral': [
            f1_score(y_test, pred1, labels=['neutral'], average='macro'),
            f1_score(y_test, pred2, labels=['neutral'], average='macro')
        ],
        'F1-Positive': [
            f1_score(y_test, pred1, labels=['positive'], average='macro'),
            f1_score(y_test, pred2, labels=['positive'], average='macro')
        ]
    })
    
    print(comparison.to_string(index=False))
    
    # Lưu training log
    log_data = {
        'total_samples': len(df),
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'num_files': len(df['brand'].unique()),
        'brands': sorted(df['brand'].unique().tolist()),
        'class_distribution': {
            'negative': int((df['sentiment'] == 'negative').sum()),
            'neutral': int((df['sentiment'] == 'neutral').sum()),
            'positive': int((df['sentiment'] == 'positive').sum())
        },
        'models': {
            'LinearSVC': {
                'f1_macro': float(f1_score(y_test, pred1, average='macro')),
                'f1_negative': float(f1_score(y_test, pred1, labels=['negative'], average='macro')),
                'f1_neutral': float(f1_score(y_test, pred1, labels=['neutral'], average='macro')),
                'f1_positive': float(f1_score(y_test, pred1, labels=['positive'], average='macro'))
            },
            'LogisticRegression': {
                'f1_macro': float(f1_score(y_test, pred2, average='macro')),
                'f1_negative': float(f1_score(y_test, pred2, labels=['negative'], average='macro')),
                'f1_neutral': float(f1_score(y_test, pred2, labels=['neutral'], average='macro')),
                'f1_positive': float(f1_score(y_test, pred2, labels=['positive'], average='macro'))
            }
        },
        'config': {
            'max_features': 200000,
            'ngram_range': '(1, 2)',
            'use_group_split': USE_GROUP_SPLIT,
            'random_state': RANDOM_STATE
        }
    }
    
    save_training_log(log_data)
    
    return m2  # Trả về model tốt nhất

def main():
    print("="*70)
    print("TRAINING SENTIMENT MODELS (Multi-Model Approach)")
    print("="*70)
    print()
    
    # Tạo thư mục models nếu chưa có
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Load dữ liệu
    df = load_sample_data()
    
    # Train models
    best_model = train_models(df)
    
    print("\n" + "="*70)
    print("✅ HOÀN TẤT!")
    print("="*70)
    print(f"\nCác model đã được lưu tại: {MODEL_DIR}")
    print("  - m1_tfidf_linearsvc.pkl")
    print("  - m2_tfidf_logreg.pkl")
    print("  - sentiment_model.pkl (default)")
    print("\nSử dụng: python chatbox_server.py để chạy web interface")

if __name__ == "__main__":
    main()
