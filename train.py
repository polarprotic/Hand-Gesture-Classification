import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

# 1. Image Pre-processing (Optimized)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(15), 
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 2. Load your images from the folders
dataset = datasets.ImageFolder('dataset', transform=transform)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

print(f"Classes found: {dataset.classes}")
num_classes = len(dataset.classes) # Automatically counts your folders!

# --- CHANGED: 3. Load EfficientNet-B0 ---
print("Loading EfficientNet-B0 Architecture...")
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

# Freeze the model so we only train the final layer
for param in model.parameters():
    param.requires_grad = False

# Update the final layer to recognize our categories
# EfficientNet conveniently uses 'classifier[1]' just like MobileNet!
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

# 4. Define how the AI learns (WEIGHT BALANCING)
# N = 439, F = 530, B = 694
class_weights = torch.tensor([1.0/654, 1.0/599, 1.0/775], dtype=torch.float)

# We pass these weights to the Loss function (the Grader)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.classifier[1].parameters(), lr=0.001)

# 5. The Training Loop
print("Starting gesture training...")
model.train()

epochs = 5 # Set to 5 for a quick test, bump to 20 for real gameplay!
for epoch in range(epochs): 
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    
    # Lists to hold data for the confusion matrix
    all_labels = []
    all_preds = []

    for inputs, labels in dataloader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        
        # Calculate Accuracy
        _, predicted = torch.max(outputs, 1)
        total_predictions += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()
        
        # If it's the final round, save the answers for the confusion matrix
        if epoch == epochs - 1:
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
    
    # Print the accuracy at the end of the epoch
    epoch_accuracy = 100 * correct_predictions / total_predictions
    print(f"Epoch {epoch+1:02d} | Loss: {running_loss/len(dataloader):.4f} | Accuracy: {epoch_accuracy:.2f}%")

# 6. Save the knowledge
torch.save(model.state_dict(), 'gesture_model.pth')
print("✅ Done! 'gesture_model.pth' has been created.")

# 7. Generate the Confusion Matrix
print("Generating Confusion Matrix graph...")
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
# Draw a heatmap using seaborn
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=dataset.classes, 
            yticklabels=dataset.classes)
plt.xlabel('Predicted by AI')
plt.ylabel('Actual Gesture')
plt.title('AI Gesture Confusion Matrix (Final Epoch)')
plt.tight_layout()

# Save the graph as a picture in your folder
plt.savefig('confusion_matrix.png')
print("📊 Graph saved! Open 'confusion_matrix.png' in your folder to see the results.")