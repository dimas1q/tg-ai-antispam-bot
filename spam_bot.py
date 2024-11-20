import nest_asyncio
import logging
import aiofiles
import re
import os
from dotenv import load_dotenv
load_dotenv()
MAX_EMOJIS = int(os.getenv("MAX_EMOJIS"))
BOT_TOKEN = os.getenv("BOT_TOKEN")
MODEL_NAME = os.getenv("MODEL_NAME")
BANNED_WORDS_FILE_PATH = os.getenv("BANNED_WORDS_FILE_PATH")
OFFENSIVE_WORDS_FILE_PATH = os.getenv("OFFENSIVE_WORDS_FILE_PATH")
import emoji
import asyncio
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# Применение nest_asyncio для работы с асинхронностью в уже запущенном цикле событий
nest_asyncio.apply()

# Настройка логирования
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # Формат вывода сообщения
    level=logging.INFO  # Уровень логирования
)
logging.getLogger("httpx").setLevel(logging.WARNING)

# Загрузка модели Hugging Face для русского языка
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# Пайплайн для классификации текста
spam_detector = pipeline("text-classification", model=model, tokenizer=tokenizer, framework="pt")

# Команда /start
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Я бот для борьбы со спамом на русском языке! Добавьте меня в чат и дайте права администратора."
    )

# Асинхронная загрузка слов из файлов
async def load_words_async(file_path: str):
    words = []
    async with aiofiles.open(file_path, mode='r', encoding='utf-8') as f:
        async for line in f:
            words.append(line.strip().lower())
    return words

# Загрузка слов для фильтрации
banned_words = asyncio.run(load_words_async(BANNED_WORDS_FILE_PATH))
offensive_words = asyncio.run(load_words_async(OFFENSIVE_WORDS_FILE_PATH))

# Функция для подсчета эмодзи в тексте
def count_emojis(text: str) -> int:
    return sum(1 for char in text if char in emoji.EMOJI_DATA)

# Создание комбинированного регулярного выражения для поиска запрещенных слов
def create_combined_pattern(words):
    escaped_words = [re.escape(word) for word in words]
    combined_pattern = r'(?:' + '|'.join(escaped_words) + r')'
    return re.compile(combined_pattern, re.IGNORECASE)

# Создаем паттерны для поиска запрещенных и оскорбительных слов
banned_pattern = create_combined_pattern(banned_words)
offensive_pattern = create_combined_pattern(offensive_words)

# Функция для перезагрузки списков слов
async def reload_words(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global banned_words, banned_pattern, offensive_words, offensive_pattern
    banned_words = await load_words_async("banned_words.txt")
    offensive_words = await load_words_async("offensive_words.txt")
    banned_pattern = create_combined_pattern(banned_words)
    offensive_pattern = create_combined_pattern(offensive_words)
    logging.info("Списки слов обновлены.")
    await update.message.reply_text("Списки запрещённых и оскорбительных слов обновлены.")

# Функция для проверки наличия оскорбительных слов
def contains_offensive_words(text: str) -> bool:
    return bool(offensive_pattern.search(text))

# Функция для проверки наличия запрещенных слов
def contains_banned_words(text: str) -> bool:
    return bool(banned_pattern.search(text))

# Обработка сообщений
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    
    if not update.message.text:
        logging.info("Получено пустое сообщение, пропускаю его.")
        return
    
    message_text = update.message.text
    user_id = update.message.from_user.id
    chat_id = update.message.chat_id
    logging.info(f"Получено сообщение от {update.message.from_user.first_name}: {message_text}")

    emoji_count = count_emojis(message_text)
    if emoji_count > MAX_EMOJIS:  # Переменная из .env
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"Пользователь {update.message.from_user.first_name} написал сообщение с чрезмерным количеством смайликов."
        )
        return
    
    if contains_banned_words(message_text.lower()):
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"Пользователь {update.message.from_user.first_name} написал сообщение с запрещённым словом."
        )
        return
    
    if contains_offensive_words(message_text.lower()):
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"Пользователь {update.message.from_user.first_name} написал оскорбительное сообщение."
        )
        return
    
    # Анализ текста с помощью модели
    try:
        result = spam_detector(message_text)
        label = result[0]["label"]
        score = result[0]["score"]
        logging.info(f"Message: {message_text}, Label: {label}, Score: {score}")
    except Exception as e:
        logging.error(f"Ошибка при анализе сообщения с помощью модели: {e}")
        return
    
    # Проверка на спам
    if label == "NEGATIVE" and score > 0.76:  # Порог уверенности
        # Удалить сообщение или заблокировать пользователя (при необходимости)
        # await context.bot.delete_message(chat_id=chat_id, message_id=update.message.message_id)
        # await context.bot.ban_chat_member(chat_id=chat_id, user_id=user_id)

        await context.bot.send_message(
            chat_id=chat_id,
            text=f"Пользователь {update.message.from_user.first_name} написал спам и был заблокирован."
        )

# Основная функция для запуска бота
async def main():
    application = Application.builder().token(BOT_TOKEN).build()

    # Хендлеры
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_handler(CommandHandler("reload_words", reload_words))

    # Запуск бота
    await application.run_polling()

if __name__ == "__main__":
    asyncio.run(main())
