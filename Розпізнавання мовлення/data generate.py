import os
from gtts import gTTS
import random
import numpy as np
from pydub import AudioSegment

# =========================
# CONFIG
# =========================
OUTPUT_DIR = "data"
SAMPLES_PER_WORD = 40

WORDS = [
    "alpha","bravo","charlie","delta","echo","foxtrot","golf",
    "hotel","india","juliett","kilo","lima","mike","november",
    "oscar","papa","quebec","romeo","sierra","tango","uniform",
    "victor","whiskey","xray","yankee","zulu",
    "zero","one","two","three","four","five","six","seven","eight","nine"
]

# =========================
# GENERATE DATASET
# =========================
for word in WORDS:
    folder = os.path.join(OUTPUT_DIR, word)
    os.makedirs(folder, exist_ok=True)

    for i in range(SAMPLES_PER_WORD):
        # 1. Генерація mp3
        tts = gTTS(text=word, lang='en')
        temp_mp3 = os.path.join(folder, f"{word}_{i}.mp3")
        tts.save(temp_mp3)

        # 2. Завантаження як AudioSegment
        sound = AudioSegment.from_mp3(temp_mp3)

        # =========================
        # 🔥 AUGMENTATION
        # =========================

        # 1) Зміна швидкості
        speed = random.uniform(1, 2)
        sound = sound.speedup(playback_speed=speed)

        # 2) Додавання шуму
        samples = np.array(sound.get_array_of_samples()).astype(np.float32)

        noise = np.random.normal(0, 300, samples.shape)
        samples = samples + noise

        # нормалізація (щоб не було overflow)
        samples = np.clip(samples, -32768, 32767)

        # назад у AudioSegment
        noisy_sound = AudioSegment(
            samples.astype(np.int16).tobytes(),
            frame_rate=sound.frame_rate,
            sample_width=2,
            channels=sound.channels
        )

        # =========================
        # 3. Збереження в WAV
        # =========================
        wav_path = os.path.join(folder, f"{word}_{i}.wav")
        noisy_sound.export(wav_path, format="wav")

        # видаляємо mp3
        os.remove(temp_mp3)

        print(f"Saved: {wav_path}")