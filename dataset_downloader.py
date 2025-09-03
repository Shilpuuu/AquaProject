import os
import numpy as np
import cv2
import albumentations as A

class SyntheticUnderwaterDataset:
    def __init__(self, base_dir='uieb_dataset'):
        self.base_dir = base_dir
        self.clear_dir = os.path.join(base_dir, 'clear')
        self.underwater_dir = os.path.join(base_dir, 'underwater')
        
        # Create directories
        os.makedirs(self.clear_dir, exist_ok=True)
        os.makedirs(self.underwater_dir, exist_ok=True)
    
    def generate_synthetic_images(self, num_images=50):
        """
        Generate synthetic underwater images
        """
        # Color transformations to simulate underwater conditions
        underwater_transform = A.Compose([
            # Color space modifications
            A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.5),
            
            # Simulate water color absorption
            A.ColorJitter(
                brightness=0.2, 
                contrast=0.2, 
                saturation=0.2, 
                hue=0.1, 
                p=0.5
            ),
            
            # Add underwater noise
            A.GaussNoise(var_limit=(10, 50), p=0.3),
            
            # Light scattering effect
            A.RandomFog(
                fog_coef_lower=0.1, 
                fog_coef_upper=0.3, 
                alpha_coef=0.1, 
                p=0.2
            )
        ])
        
        # Generate images
        for i in range(num_images):
            # Create synthetic base image
            image = np.random.randint(
                0, 255, 
                (480, 640, 3), 
                dtype=np.uint8
            )
            
            # Apply underwater transformations
            underwater_image = underwater_transform(image=image)['image']
            
            # Save images
            cv2.imwrite(
                os.path.join(self.clear_dir, f'clear_image_{i}.jpg'), 
                image
            )
            cv2.imwrite(
                os.path.join(self.underwater_dir, f'underwater_image_{i}.jpg'), 
                underwater_image
            )
    
    def create_metadata(self):
        """
        Create a metadata CSV for the dataset
        """
        import pandas as pd
        
        metadata = []
        
        # Collect metadata for underwater images
        for img in os.listdir(self.underwater_dir):
            image_path = os.path.join(self.underwater_dir, img)
            image = cv2.imread(image_path)
            
            metadata.append({
                'filename': img,
                'width': image.shape[1],
                'height': image.shape[0],
                'mean_brightness': np.mean(image),
                'std_brightness': np.std(image)
            })
        
        # Save metadata
        df = pd.DataFrame(metadata)
        df.to_csv(os.path.join(self.base_dir, 'dataset_metadata.csv'), index=False)

def main():
    # Create synthetic dataset
    dataset_creator = SyntheticUnderwaterDataset()
    
    # Generate images
    dataset_creator.generate_synthetic_images(num_images=100)
    
    # Create metadata
    dataset_creator.create_metadata()
    
    print("Synthetic underwater dataset created successfully!")

if __name__ == "__main__":
    main()
