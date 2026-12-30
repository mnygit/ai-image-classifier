import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.model_selection import train_test_split
from pathlib import Path

# Dataset paths
project_path = Path(__file__).resolve().parent
training_data_path = project_path / "data" / "train"

# Original training dataset
training_dataset = datasets.ImageFolder(training_data_path)

# Split training data into training and validation sets
training_indices, validation_indices = train_test_split(
    range(len(training_dataset)),
    test_size=0.2,
    random_state=42,
    stratify=training_dataset.targets
)

# Image transformations
image_transform = transforms.ToTensor()

# Load the training dataset
transformed_dataset = datasets.ImageFolder(
    training_data_path,
    transform=image_transform
)

# Training and validation subsets
training_set = torch.utils.data.Subset(transformed_dataset, training_indices)
validation_set = torch.utils.data.Subset(transformed_dataset, validation_indices)

# Training and validation DataLoaders
training_loader = DataLoader(training_set, batch_size=64, shuffle=True)
validation_loader = DataLoader(validation_set, batch_size=64, shuffle=False)

# Define the tuned CNN model
class TunedCNN(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()    
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 2)
        )

    def forward(self, image):
        image = self.features(image)
        image = self.classifier(image)
        return image


# Initialize the Tuned CNN model
tuned_model = TunedCNN()

# Define the loss function
loss_function = nn.CrossEntropyLoss()

# Define the optimizer
tuned_optimizer = optim.Adam(tuned_model.parameters(), lr=0.001)

# Training loop for the Tuned CNN model
for epoch in range(5):
    tuned_model.train()
    total_loss = 0

    for image_batch, label_batch in training_loader:
        tuned_optimizer.zero_grad()

        output = tuned_model(image_batch)
        loss = loss_function(output, label_batch)

        loss.backward()
        tuned_optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(training_loader)
    print(f"Epoch {epoch + 1}, Loss: {average_loss:.4f}")

# Evaluate model on the validation set
tuned_model.eval()
total_loss = 0

with torch.no_grad():
    for image_batch, label_batch in validation_loader:
        output = tuned_model(image_batch)
        loss = loss_function(output, label_batch)
        total_loss += loss.item()

tuned_validation_loss = total_loss / len(validation_loader)

print(f"Validation loss: {tuned_validation_loss:.4f}")

# Save the trained model
model_path = project_path / "models" / "model.pth"
torch.save(tuned_model.state_dict(), model_path)

print(f"Model saved to: {model_path}")