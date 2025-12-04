import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from torchinfo import summary
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, recall_score, precision_score, accuracy_score, ConfusionMatrixDisplay
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print (DEVICE)

# Data folder path
data_dir = 'C:/Users/prinz/Desktop/NN_skuska/mnist_png/train'

# Transformations for data
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Data loading
dataset = datasets.ImageFolder(root=data_dir, transform=transform)

# Output of data information
print("Number of samples:", len(dataset))
print("Classes:", dataset.classes)
label_count = {label: 0 for label in range(len(dataset.classes))}
for i in range(len(dataset)):
    _, label = dataset[i]
    label_count[label] += 1
print("Label distribution:", label_count)

# Separation of data into training, validation and test samples
train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Definition of neural network architecture
class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, len(dataset.classes))  # Number of classes

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = NeuralNetwork().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def calculate_accuracy(loader, model):
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in loader:
            outputs = model(X_batch)
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
    return correct / total

# Model training and validation
num_epochs = 5
train_loss, val_loss = [], []
train_accuracy, val_accuracy = [], []

for epoch in range(num_epochs):
    model.train()
    epoch_train_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch.to(DEVICE))
        loss = criterion(outputs, y_batch.to(DEVICE))
        loss.backward()
        optimizer.step()
        epoch_train_loss += loss.item()
    
    train_loss.append(epoch_train_loss / len(train_loader))
    train_acc = calculate_accuracy(train_loader, model)
    train_accuracy.append(train_acc)
    
    model.eval()
    epoch_val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            outputs = model(X_batch.to(DEVICE))
            loss = criterion(outputs, y_batch.to(DEVICE))
            epoch_val_loss += loss.item()
            
    val_loss.append(epoch_val_loss / len(val_loader))
    val_acc = calculate_accuracy(val_loader, model)
    val_accuracy.append(val_acc)
    
    print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss[-1]:.4f}, Val Loss: {val_loss[-1]:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')

# Visualization of the training and validation process
plt.figure(figsize=(10, 5))
plt.plot(range(num_epochs), train_loss, label='Train Loss')
plt.plot(range(num_epochs), val_loss, label='Val Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(range(num_epochs), train_accuracy, label='Train Accuracy')
plt.plot(range(num_epochs), val_accuracy, label='Val Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Model testing and evaluation
model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch)
        _, preds = torch.max(outputs, 1)
        all_preds.append(preds)
        all_labels.append(y_batch)

all_preds = torch.cat(all_preds)
all_labels = torch.cat(all_labels)

conf_matrix = confusion_matrix(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, average='weighted')
recall = recall_score(all_labels, all_preds, average='weighted')
precision = precision_score(all_labels, all_preds, average='weighted')
accuracy = accuracy_score(all_labels, all_preds)
ConfusionMatrixDisplay()
print(f'Confusion Matrix:\n{conf_matrix}')
print(f'F1 Score: {f1:.4f}')
print(f'Recall: {recall:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Accuracy: {accuracy:.4f}')
