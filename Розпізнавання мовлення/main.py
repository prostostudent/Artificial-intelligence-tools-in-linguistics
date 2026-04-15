import os
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import sounddevice as sd
from scipy.io.wavfile import write
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

# =========================
# CONFIG
# =========================
SAMPLE_RATE = 16000
DURATION = 1
DATASET_PATH = "data"

WORDS = [
    "alpha","bravo","charlie","delta","echo","foxtrot","golf",
    "hotel","india","juliett","kilo","lima","mike","november",
    "oscar","papa","quebec","romeo","sierra","tango","uniform",
    "victor","whiskey","xray","yankee","zulu",
    "zero","one","two","three","four","five","six","seven","eight","nine"
]

labels = {word: i for i, word in enumerate(WORDS)}
reverse_labels = {i: word for word, i in labels.items()}

# NATO → symbol mapping
mapping = {w: chr(ord('A') + i) for i, w in enumerate(WORDS[:26])}
for i, w in enumerate(WORDS[26:]):
    mapping[w] = str(i)

# =========================
# FEATURE EXTRACTION
# =========================
def extract_features(audio):
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=13).T

    MAX_LEN = 100

    if len(mfcc) < MAX_LEN:
        pad = np.zeros((MAX_LEN - len(mfcc), 13))
        mfcc = np.vstack([mfcc, pad])
    else:
        mfcc = mfcc[:MAX_LEN]

    return mfcc.flatten()

# =========================
# LOAD DATA
# =========================
def load_dataset():
    X, y = [], []

    for word in WORDS:
        folder = os.path.join(DATASET_PATH, word)
        if not os.path.exists(folder):
            continue

        for file in os.listdir(folder):
            path = os.path.join(folder, file)
            try:
                audio, _ = librosa.load(path, sr=SAMPLE_RATE)
                features = extract_features(audio)
                X.append(features)
                y.append(labels[word])
            except:
                pass

    return np.array(X), np.array(y)

# =========================
# MODEL
# =========================
class SpeechModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# =========================
# TRAINING
# =========================
def train_model(model, loader, epochs=20):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.00001)

    losses = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for x, y in loader:
            out = model(x)
            loss = criterion(out, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}")

    return losses

# =========================
# PREDICT SINGLE WORD
# =========================
def predict_word(model, features, mean, std):
    features = (features - mean) / (std + 1e-8)
    tensor = torch.tensor(features, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        out = model(tensor)
        pred = torch.argmax(out).item()

    word = reverse_labels[pred]
    return word

# =========================
# SEQUENCE PREDICTION (KEY PART)
# =========================
def predict_sequence(model, file_path, mean, std):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    step = SAMPLE_RATE  # 1 sec segments
    result = []

    for i in range(0, len(audio), step):
        chunk = audio[i:i+step]

        if len(chunk) < step * 0.5:
            continue

        features = extract_features(chunk)
        word = predict_word(model, features, mean, std)
        symbol = mapping[word]

        result.append(symbol)

    return "".join(result)

# =========================
# RECORD AUDIO
# =========================
def record_audio(filename="input.wav"):
    print("Recording...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE),
                   samplerate=SAMPLE_RATE,
                   channels=1)
    sd.wait()
    write(filename, SAMPLE_RATE, audio)
    print("Saved as", filename)
    return filename

# =========================
# MAIN
# =========================
if __name__ == "__main__":

    print("Loading dataset...")
    X, y = load_dataset()

    # normalization
    mean = np.mean(X)
    std = np.std(X)
    X = (X - mean) / (std + 1e-8)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long)
        ),
        batch_size=32,
        shuffle=True
    )

    print("Training model...")
    model = SpeechModel(X.shape[1], len(WORDS))

    losses = train_model(model, train_loader, epochs=600)

    plt.plot(losses)
    plt.title("Loss")
    plt.show()

    # =========================
    # INTERACTIVE MODE
    # =========================
    while True:
        cmd = input("\n1 - file, exit - quit: ")

        if cmd.lower() == "exit":
            break

        elif cmd == "1":
            file = input("Enter file path: ")
            if not os.path.exists(file):
                print("File not found")
                continue
        else:
            continue

        result = predict_sequence(model, file, mean, std)
        print("Recognized sequence:", result)