import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("YANDEX_API_KEY")
FOLDER_ID = os.getenv("YANDEX_FOLDER_ID")

if not API_KEY or not FOLDER_ID:
    raise ValueError("Не заданы YANDEX_API_KEY или YANDEX_FOLDER_ID в переменных окружения.")

# Подключение к OpenAI-совместимому API Yandex AI Studio
client = OpenAI(
    api_key=API_KEY,
    base_url="https://ai.api.cloud.yandex.net/v1",
    project=FOLDER_ID,
)

# URI модели Alice AI LLM (для более быстрых задач можно заменить на aliceai-llm-flash)
MODEL_URI = f"gpt://{FOLDER_ID}/aliceai-llm"


def load_system_prompt(file_path: str = "system_prompt.txt") -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл системного промпта не найден: {file_path}")
    return path.read_text(encoding="utf-8").strip()


class AliceAssistant:
    def __init__(self, system_prompt: str, max_history: int = 20):
        self.system_message = {"role": "system", "content": system_prompt}
        self.history = []
        self.max_history = max_history

    def ask(self, user_text: str) -> str:
        self.history.append({"role": "user", "content": user_text})

        # Системный промпт всегда передаётся первым сообщением
        messages = [self.system_message] + self.history[-self.max_history:]

        response = client.chat.completions.create(
            model=MODEL_URI,
            messages=messages,
            temperature=0.4,
            max_tokens=2000,
        )

        reply = response.choices[0].message.content
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def reset(self):
        self.history.clear()


if __name__ == "__main__":
    prompt = load_system_prompt()
    bot = AliceAssistant(system_prompt=prompt)
    print("Ассистент Alice AI запущен. Введите 'exit' для выхода или 'reset' для сброса диалога.\n")

    while True:
        user_input = input("Вы: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "exit":
            break
        if user_input.lower() == "reset":
            bot.reset()
            print("Контекст диалога очищен.\n")
            continue

        answer = bot.ask(user_input)
        print(f"\nАссистент: {answer}\n")
