import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import cv2
import os
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# =========================
# 1. Dataset
# =========================
class OCRDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        # Масштабуємо до (32 висота, змінна ширина, max 128)
        h, w = img.shape
        new_w = int(w * 32 / h)
        new_w = min(new_w, 128)
        img = cv2.resize(img, (new_w, 32))
        # Якщо ширина менше 128, доповнюємо білим фоном
        if new_w < 128:
            pad = np.ones((32, 128), dtype=np.uint8) * 255
            pad[:, :new_w] = img
            img = pad
        img = img / 255.0

        if self.transform:
            img = self.transform(img)

        label = self.labels[idx]
        return img, label

# =========================
# 2. Vocabulary
# =========================
chars = "abcdefghijklmnopqrstuvwxyz0123456789"
char_to_idx = {c: i + 1 for i, c in enumerate(chars)}  # 0 = blank
idx_to_char = {i: c for c, i in char_to_idx.items()}

def encode(text):
    return [char_to_idx[c] for c in text]

# =========================
# 3. CRNN Model
# =========================
class CRNN(nn.Module):
    def __init__(self, num_classes):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.rnn = nn.LSTM(64 * 8, 128, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        b, c, h, w = x.size()
        x = x.permute(0, 3, 1, 2)  # b, w, c, h
        x = x.view(b, w, c * h)
        x, _ = self.rnn(x)
        x = self.fc(x)
        return x

# =========================
# 4. Data Preparation
# =========================
image_dir = "data/images"
labels_file = "data/labels.txt"

image_paths = []
labels = []

with open(labels_file, "r") as f:
    for line in f:
        img, text = line.strip().split()
        image_paths.append(os.path.join(image_dir, img))
        labels.append(text)

train_x, test_x, train_y, test_y = train_test_split(image_paths, labels, test_size=0.2)
train_x, val_x, train_y, val_y = train_test_split(train_x, train_y, test_size=0.1)

transform = transforms.Compose([transforms.ToTensor()])

train_dataset = OCRDataset(train_x, train_y, transform)
val_dataset = OCRDataset(val_x, val_y, transform)
test_dataset = OCRDataset(test_x, test_y, transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)

# =========================
# 5. Training
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CRNN(num_classes=len(chars)+1).to(device)
criterion = nn.CTCLoss(blank=0)
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_epoch(loader):
    model.train()
    total_loss = 0
    for imgs, texts in loader:
        imgs = imgs.float().to(device)
        targets = []
        lengths = []
        for t in texts:
            enc = encode(t)
            targets.extend(enc)
            lengths.append(len(enc))
        targets = torch.tensor(targets).to(device)
        lengths = torch.tensor(lengths)
        outputs = model(imgs).log_softmax(2)
        input_lengths = torch.full((outputs.size(0),), outputs.size(1), dtype=torch.long)
        loss = criterion(outputs.permute(1,0,2), targets, input_lengths, lengths)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# =========================
# 6. Training Loop + Graph
# =========================
EPOCHS = 10
loss_history = []
for epoch in range(EPOCHS):
    loss = train_epoch(train_loader)
    loss_history.append(loss)
    print(f"Epoch {epoch+1}: Loss = {loss:.4f}")

plt.figure()
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss vs Epoch")
plt.grid()
plt.show()

# =========================
# 7. Decode
# =========================
def decode(output):
    pred = output.argmax(2)
    result = []
    for p in pred:
        chars_list = []
        prev = -1
        for i in p:
            if i != prev and i != 0:
                chars_list.append(idx_to_char.get(i.item(), ''))
            prev = i
        result.append(''.join(chars_list))
    return result

# =========================
# 8. Evaluation
# =========================
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for imgs, texts in test_loader:
        imgs = imgs.float().to(device)
        outputs = model(imgs)
        preds = decode(outputs)
        for p, t in zip(preds, texts):
            if p == t:
                correct += 1
            total += 1
print(f"Accuracy: {correct/total:.4f}")

# =========================
# 9. Predict custom image (будь-який формат)
# =========================
def predict_image(image_path):
    model.eval()
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    new_w = int(w * 32 / h)
    new_w = min(new_w, 128)
    img = cv2.resize(img, (new_w, 32))
    if new_w < 128:
        pad = np.ones((32, 128), dtype=np.uint8) * 255
        pad[:, :new_w] = img
        img = pad
    img = img / 255.0
    img = torch.tensor(img).unsqueeze(0).unsqueeze(0).float().to(device)
    with torch.no_grad():
        output = model(img)
        pred = decode(output)[0]
    return pred

# =========================
# 10. User input
# =========================
while True:
    image_path = input("Введи шлях до зображення (або 'exit'): ")
    if image_path.lower() == "exit":
        break
    if os.path.exists(image_path):
        result = predict_image(image_path)
        print("Розпізнаний текст:", result)
    else:
        print("Файл не знайдено!")