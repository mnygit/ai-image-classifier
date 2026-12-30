import torch
import torch.nn as nn

from torchvision import transforms
from PIL import Image
from pathlib import Path

# Project and model paths
project_path = Path(__file__).resolve().parent
model_path = project_path / "models" / "model.pth"

# The tuned CNN model class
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

# Initialize the model
tuned_model = TunedCNN()

# Load the saved model weights
tuned_model.load_state_dict(torch.load(model_path, map_location="cpu"))

# Set model to evaluation
tuned_model.eval()

# Image transformation
image_transform = transforms.ToTensor()

# Create prediction function
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = image_transform(image).unsqueeze(0)

    with torch.no_grad():
        output = tuned_model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = output.argmax(dim=1).item()

    class_names = ["FAKE", "REAL"]
    prediction = class_names[predicted_class]
    confidence = probabilities[0, predicted_class].item()

    return prediction, confidence 

if __name__ == "__main__":
    image_path = input("Enter the image path: ")

    prediction, confidence = predict_image(image_path)

    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.2%}")