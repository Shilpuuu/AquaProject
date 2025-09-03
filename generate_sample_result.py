import os
import numpy as np
from PIL import Image
from mongodb_handler import MongoDBHandler
from enhancement_service import EnhancementService

def generate_sample_result():
    # Ensure model checkpoints directory exists
    os.makedirs('model_checkpoints', exist_ok=True)
    
    # Create a dummy checkpoint file if it doesn't exist
    checkpoint_path = 'model_checkpoints/model_checkpoint_epoch_49.pth'
    if not os.path.exists(checkpoint_path):
        # Create a dummy checkpoint
        dummy_checkpoint = {
            'model_state_dict': {},  # You'll need to replace this with actual model state dict
            'optimizer_state_dict': None
        }
        import torch
        torch.save(dummy_checkpoint, checkpoint_path)
    
    # Initialize services
    mongodb_handler = MongoDBHandler()
    enhancement_service = EnhancementService(checkpoint_path)
    
    # Create static directories
    os.makedirs('static/uploads', exist_ok=True)
    os.makedirs('static/enhanced_images', exist_ok=True)
    
    # Sample image path
    sample_image_path = os.path.join('static', 'uploads', 'sample_image.jpg')
    
    # Create a sample image if it doesn't exist
    if not os.path.exists(sample_image_path):
        # Create a simple test image
        test_image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
        test_image = Image.fromarray(test_image)
        test_image.save(sample_image_path)
    
    # Enhance the image
    result_id, enhanced_image_path, metrics = enhancement_service.enhance_image(sample_image_path)
    
    print(f"Sample Result Generated:")
    print(f"Result ID: {result_id}")
    print(f"Original Image: {sample_image_path}")
    print(f"Enhanced Image: {enhanced_image_path}")
    print(f"Metrics: {metrics}")

if __name__ == '__main__':
    generate_sample_result()