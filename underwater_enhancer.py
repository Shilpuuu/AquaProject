import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from efficientnet_pytorch import EfficientNet
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

class WaterTypeClassifier:
    def __init__(self):
        self.water_types = ['clear', 'turbid', 'murky', 'deep']
        self.model = EfficientNet.from_pretrained('b0', num_classes=len(self.water_types))
    
    def classify_water_type(self, image):
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        input_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            outputs = self.model(input_tensor)
            _, predicted = torch.max(outputs, 1)
        
        return self.water_types[predicted.item()]

class UnderwaterImageEnhancer:
    def __init__(self):
        self.water_classifier = WaterTypeClassifier()
    
    def enhance_image(self, image_path):
        # Read image
        original_image = cv2.imread(image_path)
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        
        # Classify water type
        water_type = self.water_classifier.classify_water_type(original_image)
        
        # Basic enhancement techniques
        if water_type == 'clear':
            enhanced = self._enhance_clear_water(original_image)
        elif water_type == 'turbid':
            enhanced = self._enhance_turbid_water(original_image)
        elif water_type == 'murky':
            enhanced = self._enhance_murky_water(original_image)
        else:
            enhanced = self._enhance_deep_water(original_image)
        
        return enhanced, water_type
    
    def _enhance_clear_water(self, image):
        # Light color correction
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    
    def _enhance_turbid_water(self, image):
        # Dehazing
        return np.clip(image * 1.2 + 20, 0, 255).astype(np.uint8)
    
    def _enhance_murky_water(self, image):
        # Color balance
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        s = np.clip(s * 1.5, 0, 255).astype(np.uint8)
        v = np.clip(v * 1.3, 0, 255).astype(np.uint8)
        enhanced_hsv = cv2.merge([h, s, v])
        return cv2.cvtColor(enhanced_hsv, cv2.COLOR_HSV2RGB)
    
    def _enhance_deep_water(self, image):
        # Extreme color restoration
        return np.clip(image * 1.5 + 50, 0, 255).astype(np.uint8)

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Underwater Image Enhancement')
    parser.add_argument('image_path', type=str, help='Path to underwater image')
    args = parser.parse_args()
    
    enhancer = UnderwaterImageEnhancer()
    enhanced_image, water_type = enhancer.enhance_image(args.image_path)
    
    # Visualize results
    plt.figure(figsize=(12,5))
    plt.subplot(121)
    plt.title('Original Image')
    plt.imshow(cv2.cvtColor(cv2.imread(args.image_path), cv2.COLOR_BGR2RGB))
    plt.subplot(122)
    plt.title(f'Enhanced Image (Water Type: {water_type})')
    plt.imshow(enhanced_image)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
