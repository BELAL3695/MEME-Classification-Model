import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from torchvision import transforms
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

class MemeDataset(Dataset):
    def __init__(self, data, img_dir, transform=None):  
        self.data = data.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):  
        return len(self.data)

    def __getitem__(self, idx):  
        img_path = os.path.join(self.img_dir, self.data.iloc[idx, 0])
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            return self.__getitem__((idx + 1) % len(self.data))

        label_text = str(self.data.iloc[idx, 3]).strip().lower().replace(" ", "")
        label = 1 if label_text == "vulgar" else 0

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)

class MemeCNN(nn.Module):
    def __init__(self):  
        super(MemeCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 16 * 16, 128)  
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))  
        x = self.pool(torch.relu(self.conv2(x)))  
        x = x.view(x.size(0), -1)  
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)  
        return x.squeeze()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

data = pd.read_csv("C:/Users/91829/Desktop/PROJECT/memes.csv")
train_data, test_data = train_test_split(data, test_size=0.3, random_state=42)

IMG_DIR = "C:/Users/91829/Desktop/PROJECT/memes"

train_dataset = MemeDataset(train_data, img_dir=IMG_DIR, transform=transform)
test_dataset  = MemeDataset(test_data,  img_dir=IMG_DIR, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

model = MemeCNN().to(device)
pos_weight = torch.tensor([2.0]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 20
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}")

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).float().cpu()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

print("\nTest Classification Report:\n", classification_report(all_labels, all_preds))