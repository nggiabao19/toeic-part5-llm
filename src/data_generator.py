import os
import json
import random
import time
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm

# Load API Key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Cấu hình
OUTPUT_FILE = "data/raw/generated_toeic_data.json"
TOTAL_SAMPLES_NEEDED = 1000  # Bạn có thể tăng số này lên (vd: 500, 1000) sau khi test chạy ổn
BATCH_SIZE = 5 # Số câu hỏi sinh ra trong 1 lần gọi API

# Danh sách chủ điểm ngữ pháp để data đa dạng
TOPICS = [
    "Subject-Verb Agreement", "Verb Tenses (Past, Present, Future)", 
    "Gerunds vs Infinitives", "Prepositions (in, on, at, by...)", 
    "Pronouns (reflexive, relative)", "Adjectives vs Adverbs",
    "Conjunctions", "Conditionals (If types)", "Vocabulary (Business context)"
]

SYSTEM_PROMPT = """Bạn là chuyên gia luyện thi TOEIC hơn 10 năm kinh nghiệm. 
Nhiệm vụ của bạn là tạo ra dữ liệu huấn luyện chất lượng cao cho mô hình AI.
Dữ liệu đầu ra PHẢI LÀ MỘT JSON ARRAY hợp lệ."""

def generate_batch(topic):
    user_prompt = f"""
    Hãy tạo {BATCH_SIZE} câu hỏi trắc nghiệm TOEIC Part 5 (Incomplete Sentences) về chủ đề: "{topic}".
    
    Yêu cầu cấu trúc JSON cho mỗi câu hỏi (BẮT BUỘC):
    {{
        "instruction": "Analyze the following TOEIC Part 5 question and provide the answer, translation, explanation, and common mistakes for Vietnamese learners.",
        "input": "Câu hỏi tiếng Anh điền vào chỗ trống...\\n(A) ...\\n(B) ...\\n(C) ...\\n(D) ...",
        "output": "Format output này như một đoạn văn bản Markdown:\\n**Đáp án đúng:** ...\\n**Dịch nghĩa:** ...\\n**Giải thích:** ...\\n**Lỗi sai thường gặp của người Việt:** (Giải thích rõ tại sao người Việt hay sai câu này, ví dụ do thói quen dịch word-by-word hay nhầm lẫn cấu trúc nào đó)."
    }}
    
    Chỉ trả về JSON Array, không có text nào khác.
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini", # Hoặc gpt-3.5-turbo, gpt-4 tùy ngân sách của bạn
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7
        )
        
        content = response.choices[0].message.content.strip()
        # Xử lý trường hợp GPT trả về dính markdown ```json
        if content.startswith("```json"):
            content = content.replace("```json", "").replace("```", "")
        
        return json.loads(content)
    except Exception as e:
        print(f"\nLỗi khi gọi API: {e}")
        return []

def main():
    existing_data = []
    
    # Kiểm tra nếu file đã tồn tại thì load dữ liệu cũ lên để chèn thêm
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            try:
                existing_data = json.load(f)
            except:
                existing_data = []
    
    print(f"Đang bắt đầu sinh dữ liệu... Mục tiêu: {TOTAL_SAMPLES_NEEDED} mẫu.")
    
    # Thanh tiến trình
    pbar = tqdm(total=TOTAL_SAMPLES_NEEDED, initial=len(existing_data))
    
    while len(existing_data) < TOTAL_SAMPLES_NEEDED:
        topic = random.choice(TOPICS)
        batch_data = generate_batch(topic)
        
        if batch_data:
            existing_data.extend(batch_data)
            pbar.update(len(batch_data))
            
            # Lưu liên tục để tránh mất dữ liệu nếu crash
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(existing_data, f, ensure_ascii=False, indent=2)
        
        time.sleep(1) # Nghỉ 1s để tránh hit rate limit
        
    pbar.close()
    print(f"\nHoàn tất! Dữ liệu đã lưu tại: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
