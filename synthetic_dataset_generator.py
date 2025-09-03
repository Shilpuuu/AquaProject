# synthetic_dataset_generator.py
import os
import numpy as np
import cv2

def generate_synthetic_underwater_images(num_images=100, output_dir='dataset'):
    """
    Generate synthetic underwater and clear image pairs
    """
    # Create output directories
    clear_dir = os.path.join(output_dir, 'clear')
    underwater_dir = os.path.join(output_dir, 'underwater')
    
    # Ensure directories exist
    os.makedirs(clear_dir, exist_ok=True)
    os.makedirs(underwater_dir, exist_ok=True)
    
    # Generate image pairs
    for i in range(num_images):
        # Create random synthetic image
        clear_image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
        
        # Simulate underwater effect
        underwater_image = clear_image.astype(np.float32)
        
        # Blue color shift (typical underwater effect)
        underwater_image[:,:,0] = underwater_image[:,:,0] * 0.7  # Reduce red
        underwater_image[:,:,1] = underwater_image[:,:,1] * 0.7  # Reduce green
        underwater_image[:,:,2] = underwater_image[:,:,2] * 1.3  # Enhance blue
        
        # Add noise
        noise = np.random.normal(0, 25, underwater_image.shape).astype(np.float32)
        underwater_image += noise
        
        # Clip and convert
        underwater_image = np.clip(underwater_image, 0, 255).astype(np.uint8)
        
        # Save images
        cv2.imwrite(os.path.join(clear_dir, f'clear_image_{i}.png'), clear_image)
        cv2.imwrite(os.path.join(underwater_dir, f'underwater_image_{i}.png'), underwater_image)
    
    print(f"Generated {num_images} synthetic image pairs")

# Main execution
if __name__ == "__main__":
    generate_synthetic_underwater_images()
