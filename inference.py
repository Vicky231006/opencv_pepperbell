import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

CLASS_NAMES = ['Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy']
WEIGHTS_PATH = "crop_mobilenetv3.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.mobilenet_v3_large()
num_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(num_features, len(CLASS_NAMES))

model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model = model.to(device)
model.eval() 

inference_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_crop_health(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Image path '{image_path}' not found.")
        return

    image = Image.open(image_path).convert('RGB')
    input_tensor = inference_transforms(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, class_idx = torch.max(probabilities, 0)
        
    predicted_class = CLASS_NAMES[class_idx.item()]
    print(f"\n--- Inference Report ---")
    print(f"Target Image: {os.path.basename(image_path)}")
    print(f"Predicted Condition: {predicted_class}")
    print(f"Confidence Score: {confidence.item() * 100:.2f}%")

if __name__ == '__main__':
    # Test it by feeding it a random image path from your validation split directory
    sample_image = "/content/dataset_split/val/Pepper__bell___healthy/0379e766-3bb9-4d00-8600-7d818a4b2ebf___JR_HL 7769.JPG" 
    
    # Run a test execution
    predict_crop_health(sample_image)