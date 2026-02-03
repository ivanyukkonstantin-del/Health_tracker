import base64
import logging
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from prompt import SYSTEM_PROMPT

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN is required. Set it in .env")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is required. Set it in .env")

client = OpenAI(api_key=OPENAI_API_KEY)


@dataclass
class UserMemory:
    history: Deque[Dict[str, str]] = field(default_factory=lambda: deque(maxlen=20))


USER_MEMORY: Dict[int, UserMemory] = {}


def get_user_memory(user_id: int) -> UserMemory:
    if user_id not in USER_MEMORY:
        USER_MEMORY[user_id] = UserMemory()
    return USER_MEMORY[user_id]


def build_messages(history: Deque[Dict[str, str]]) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(list(history))
    return messages


def store_exchange(user_id: int, user_text: str, assistant_text: str) -> None:
    memory = get_user_memory(user_id)
    memory.history.append({"role": "user", "content": user_text})
    memory.history.append({"role": "assistant", "content": assistant_text})


def build_user_content(text: str, image_base64: Optional[str]) -> Dict[str, object]:
    if image_base64:
        return {
            "role": "user",
            "content": [
                {"type": "input_text", "text": text or "Фото еды без описания."},
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{image_base64}",
                },
            ],
        }
    return {"role": "user", "content": text}


def call_openai(messages: List[Dict[str, object]]) -> str:
    response = client.responses.create(
        model=OPENAI_MODEL,
        input=messages,
        temperature=0.4,
    )
    return response.output_text.strip()


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Привет! Отправь фото еды или текст (сон/тренировки/питание), и я дам рекомендации."
    )


async def review(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    memory = get_user_memory(user_id)
    if not memory.history:
        await update.message.reply_text(
            "Пока нет данных для обзора. Пришли несколько приёмов пищи или заметки."
        )
        return

    messages = build_messages(memory.history)
    messages.append(
        {
            "role": "user",
            "content": "Сделай обзор по правилам: 3 сильные стороны, 3 ошибки, 2 действия на неделю, 1 метрика-привычка.",
        }
    )

    try:
        answer = call_openai(messages)
    except Exception as exc:  # pragma: no cover - простая обработка ошибок
        logger.exception("OpenAI error")
        await update.message.reply_text(
            "Не удалось получить ответ от модели. Попробуй ещё раз через минуту."
        )
        return

    await update.message.reply_text(answer)
    store_exchange(user_id, "Запрос обзора", answer)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    text = update.message.text
    memory = get_user_memory(user_id)

    messages = build_messages(memory.history)
    messages.append({"role": "user", "content": text})

    try:
        answer = call_openai(messages)
    except Exception:
        logger.exception("OpenAI error")
        await update.message.reply_text(
            "Не удалось получить ответ от модели. Попробуй ещё раз через минуту."
        )
        return

    await update.message.reply_text(answer)
    store_exchange(user_id, text, answer)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    caption = update.message.caption or ""

    photo = update.message.photo[-1]
    file = await context.bot.get_file(photo.file_id)
    photo_bytes = await file.download_as_bytearray()
    image_base64 = base64.b64encode(photo_bytes).decode("utf-8")

    memory = get_user_memory(user_id)
    messages: List[Dict[str, object]] = build_messages(memory.history)
    messages.append(build_user_content(caption, image_base64))

    try:
        answer = call_openai(messages)
    except Exception:
        logger.exception("OpenAI error")
        await update.message.reply_text(
            "Не удалось получить ответ от модели. Попробуй ещё раз через минуту."
        )
        return

    await update.message.reply_text(answer)
    store_exchange(user_id, caption or "Фото еды", answer)


def main() -> None:
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("review", review))
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    application.run_polling()


if __name__ == "__main__":
    main()
