import os
import csv
import json
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME", "mimo-v2-flash")

if not API_KEY or not BASE_URL:
    raise ValueError("Укажите API_KEY и BASE_URL в .env")

# Клиент OpenAI-совместимый
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

SYSTEM_PROMPT = """Ты — ассистент для анализа текстов. 
Верни ТОЛЬКО валидный JSON объект без markdown, пояснений или дополнительных символов.
Строгий формат:
{"sentiment": "positive|negative|neutral", "topic": "краткая тема"}
"""

def run_pipeline(input_csv: str, output_json: str):
    results = []
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            review_id = row["id"]
            text = row["text"]
            print(f"Обработка ID {review_id}...")
            
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": text}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_tokens=256,
                    timeout=30
                )
                
                raw = response.choices[0].message.content
                if "```" in raw:
                    raw = raw.split("```json")[-1].split("```")[0].strip()
                
                parsed = json.loads(raw)
                results.append({
                    "id": int(review_id),
                    "text": text,
                    "sentiment": parsed.get("sentiment", "unknown"),
                    "topic": parsed.get("topic", "unknown")
                })
                
            except json.JSONDecodeError as e:
                print(f"Ошибка парсинга JSON (ID {review_id}): {e}")
                results.append({"id": int(review_id), "text": text, "error": "Invalid JSON"})
            except Exception as e:
                print(f"Ошибка API (ID {review_id}): {e}")
                results.append({"id": int(review_id), "text": text, "error": str(e)})
            
            time.sleep(0.5)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"✅ Готово. Сохранено в {output_json}")

if __name__ == "__main__":
    run_pipeline("input.csv", "output.json")