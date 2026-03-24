"""
View training history
"""
from training_logger import get_training_history, get_latest_training_info
import json

print("\n" + "="*70)
print("TRAINING HISTORY")
print("="*70 + "\n")

history = get_training_history()

if not history:
    print("Chưa có lịch sử training nào.")
else:
    print(f"Tổng số lần training: {len(history)}\n")
    
    for i, log in enumerate(reversed(history), 1):
        print(f"{'='*70}")
        print(f"Training #{len(history) - i + 1} - {log.get('timestamp', 'N/A')}")
        print(f"{'='*70}")
        print(f"  Tổng samples:    {log.get('total_samples', 0):,}")
        print(f"  Train/Test:      {log.get('train_samples', 0):,} / {log.get('test_samples', 0):,}")
        print(f"  Số hãng xe:      {log.get('num_files', 0)}")
        
        if 'models' in log:
            print(f"\n  Model Performance:")
            for model_name, metrics in log['models'].items():
                print(f"    {model_name}:")
                print(f"      F1-Macro:    {metrics.get('f1_macro', 0)*100:.2f}%")
                print(f"      F1-Negative: {metrics.get('f1_negative', 0)*100:.2f}%")
                print(f"      F1-Neutral:  {metrics.get('f1_neutral', 0)*100:.2f}%")
                print(f"      F1-Positive: {metrics.get('f1_positive', 0)*100:.2f}%")
        print()

print("\n" + "="*70)
print("LATEST TRAINING INFO")
print("="*70 + "\n")

latest = get_latest_training_info()
if latest:
    print(json.dumps(latest, indent=2, ensure_ascii=False))
else:
    print("Không có thông tin training gần nhất.")
