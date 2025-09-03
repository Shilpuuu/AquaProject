import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision import transforms
import cv2
import logging
import numpy as np

class WaterTypeClassifier:
    def __init__(self):
        """Initialize water type classifier using EfficientNet"""
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s: %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Load pre-trained EfficientNet
        self.model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.model.eval()
        
        # Define water types
        self.water_types = ['clear', 'murky', 'turbid', 'default']
        
        # Modify classifier layer
        num_ftrs = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(num_ftrs, len(self.water_types))
        
        # Load pre-trained weights
        try:
            checkpoint_path = os.path.join('models', 'water_type_classifier.pth')
            if os.path.exists(checkpoint_path):
                self.model.load_state_dict(torch.load(checkpoint_path))
                self.logger.info("Water type classifier loaded successfully")
            else:
                self.logger.warning("Water type classifier weights not found. Using default model.")
        except Exception as e:
            self.logger.warning(f"Failed to load water type classifier weights: {e}")
            
        # Transform pipeline
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224, 224)),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def classify_water_type(self, image):
        """Classify the type of water in the image"""
        try:
            # Convert to RGB if needed
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Apply transforms
            input_tensor = self.transform(image)
            input_batch = input_tensor.unsqueeze(0)
            
            # Move to GPU if available
            if torch.cuda.is_available():
                input_batch = input_batch.to('cuda')
                self.model = self.model.to('cuda')
            
            # Get predictions
            with torch.no_grad():
                output = self.model(input_batch)
            
            # Convert to probabilities
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            
            # Get top predictions
            top_prob, top_idx = torch.topk(probabilities, 3)
            top_prob = top_prob.cpu().numpy()
            top_idx = top_idx.cpu().numpy()
            
            # Prepare results
            results = []
            for prob, idx in zip(top_prob, top_idx):
                results.append({
                    'type': self.water_types[idx],
                    'confidence': float(prob)
                })
            
            return results
            
        except Exception as e:
            self.logger.error(f"Classification error: {e}")
            return [{'type': 'default', 'confidence': 1.0}]  # Default fallback
