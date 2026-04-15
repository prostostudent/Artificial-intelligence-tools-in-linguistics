import requests
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, CommandHandler, filters, ContextTypes
import asyncio
import signal
import os

TOKEN = "7563177691:AAErS7l6CTFdIkn-g-S4zXmOLDVThk1N0q8"

user_histories = {}
active_users = set()
all_users = set()  # користувачі з файлу

USERS_LOG = "users.log"

# --- Завантаження користувачів з лог-файлу ---
if os.path.exists(USERS_LOG):
    with open(USERS_LOG, "r") as f:
        for line in f:
            uid = line.strip()
            if uid:
                all_users.add(int(uid))

# --- Запит до Mistral ---
def ask_mistral(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "mistral", "prompt": prompt, "stream": False}
    )
    return response.json()["response"]

# --- Команди ---
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.message.from_user.id
    active_users.add(user_id)

    # Додаємо користувача до логу, якщо його там немає
    if user_id not in all_users:
        all_users.add(user_id)
        with open(USERS_LOG, "a") as f:
            f.write(f"{user_id}\n")

    await update.message.reply_text(
        "Привіт! Я чат-бот на базі Mistral 🤖\n"
        "/start для того щоб почати\n"
        "/clear щоби очистити історію розмови"
    )

async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.message.from_user.id
    user_histories[user_id] = []
    await update.message.reply_text("Історію очищено 🧹")

# --- Обробка повідомлень ---
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.message.from_user.id
    active_users.add(user_id)
    text = update.message.text

    if text.startswith("/") and text not in ["/start", "/clear"]:
        return

    if user_id not in user_histories:
        user_histories[user_id] = []

    user_histories[user_id].append(f"Користувач: {text}")
    history_text = "\n".join(user_histories[user_id][-20:])
    prompt = f"Ти корисний асистент. Відповідай українською.\n\n{history_text}\nАсистент:"
    answer = ask_mistral(prompt)
    user_histories[user_id].append(f"Асистент: {answer}")
    await update.message.reply_text(answer)

# --- Повідомлення всім користувачам ---
async def notify_users(bot, message):
    for uid in all_users:
        try:
            await bot.send_message(chat_id=uid, text=message)
        except:
            pass

# --- Завершення бота ---
async def shutdown(app):
    print("Бот на технічному обслуговуванні ⚠️")
    await notify_users(app.bot, "Бот на технічному обслуговуванні ⚠️")
    await app.stop()

# --- Відправка повідомлення про відновлення роботи ---
async def send_startup_message(app):
    if all_users:
        await notify_users(app.bot, "Бот відновив роботу ✅")

# --- Створення бота ---
app = ApplicationBuilder().token(TOKEN).post_init(send_startup_message).build()
app.add_handler(CommandHandler("start", start))
app.add_handler(CommandHandler("clear", clear))
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

# --- Ctrl+C ---
signal.signal(signal.SIGINT, lambda s, f: asyncio.create_task(shutdown(app)))
signal.signal(signal.SIGTERM, lambda s, f: asyncio.create_task(shutdown(app)))

print("Бот запущений ✅")

# --- Запуск бота ---
app.run_polling()