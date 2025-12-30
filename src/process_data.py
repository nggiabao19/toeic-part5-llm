import json
import random
import os
from sklearn.model_selection import train_test_split

# Cấu hình đường dẫn
INPUT_FILE = "data/raw/generated_toeic_data.json"
OUTPUT_DIR = "data/processed"
TRAIN_FILE = os.path.join(OUTPUT_DIR, "train.jsonl")
VAL_FILE = os.path.join(OUTPUT_DIR, "val.jsonl")

def load_data(filepath):
    if not os.path.exists(filepath):
        print(f"Lỗi: Không tìm thấy file {filepath}")
        return []
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_to_jsonl(data, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        for entry in data:
            json.dump(entry, f, ensure_ascii=False)
            f.write('\n')
    print(f"Đã lưu {len(data)} mẫu vào {filepath}")

def main():
    # 1. Tạo thư mục output nếu chưa có
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 2. Load dữ liệu thô
    print("Đang đọc dữ liệu thô...")
    raw_data = load_data(INPUT_FILE)
    print(f"Tổng số mẫu dữ liệu: {len(raw_data)}")

    if len(raw_data) == 0:
        return

    # 3. Xáo trộn dữ liệu (Shuffle) để model không học theo thứ tự chủ đề
    random.shuffle(raw_data)

    # 4. Chia tập Train (90%) và Val (10%)
    # Nếu dữ liệu ít (<100 mẫu), ta có thể fix cứng số lượng val
    test_size = 0.1 if len(raw_data) > 50 else 0.2
    train_data, val_data = train_test_split(raw_data, test_size=test_size, random_state=42)

    # 5. Lưu file JSONL
    save_to_jsonl(train_data, TRAIN_FILE)
    save_to_jsonl(val_data, VAL_FILE)
    
    print("\nHoàn tất xử lý dữ liệu!")

if __name__ == "__main__":
    main()
