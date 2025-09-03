import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
import numpy as np
import cv2
import matplotlib.pyplot as plt

class UnderwaterDataset(Dataset):
    def __init__(self, clear_images, underwater_images, transform=None):
        self.clear_images = clear_images
        self.underwater_images = underwater_images
        self.transform = transform
    
    def __len__(self):
        return len(self.clear_images)
    
    def __getitem__(self, idx):
        # Load images
        clear_img = cv2.imread(self.clear_images[idx])
        underwater_img = cv2.imread(self.underwater_images[idx])
        
        # Convert BGR to RGB
        clear_img = cv2.cvtColor(clear_img, cv2.COLOR_BGR2RGB)
        underwater_img = cv2.cvtColor(underwater_img, cv2.COLOR_BGR2RGB)
        
        # Apply transformations
        if self.transform:
            transformed = self.transform(image=underwater_img, mask=clear_img)
            underwater_img = transformed['image']
            clear_img = transformed['mask']
        
        # Convert to tensor
        clear_img = torch.from_numpy(clear_img).permute(2, 0, 1).float() / 255.0
        underwater_img = torch.from_numpy(underwater_img).permute(2, 0, 1).float() / 255.0
        
        return underwater_img, clear_img

class DatasetPreprocessor:
    def __init__(self, config=None, dataset_path='dataset'):
        self.config = config or {
            'batch_size': 32,
            'num_workers': 4
        }
        
        # Dataset path configuration
        self.dataset_path = dataset_path
        
        # Supported image extensions
        self.image_extensions = [
            '*.jpg', '*.jpeg', '*.png', '*.bmp', 
            '*.tif', '*.tiff', '*.webp', '*.gif'
        ]
        
        # Data augmentation
        self.transform = A.Compose([
            A.RandomCrop(height=256, width=256),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
        ])
    
    def _get_image_paths(self, image_type):
        """
        Get image paths with comprehensive support for multiple formats
        """
        # Construct full path
        full_path = os.path.join(self.dataset_path, image_type)
        
        # Validate directory exists
        if not os.path.exists(full_path):
            print(f"❌ Directory not found: {full_path}")
            print("Create a 'dataset' folder with 'clear' and 'underwater' subfolders")
            return []
        
        # Find image paths with multiple extensions
        image_paths = []
        for ext in self.image_extensions:
            image_paths.extend(sorted(glob.glob(os.path.join(full_path, ext))))
        
        # Diagnostic information
        print(f"🔍 Found {len(image_paths)} {image_type} images in {full_path}")
        
        return image_paths
    
    def validate_images(self, image_paths):
        """
        Comprehensive image validation
        """
        valid_images = []
        for img_path in image_paths:
            try:
                # Read image
                img = cv2.imread(img_path)
                
                # Check if image is loaded
                if img is None:
                    print(f"❌ Cannot read image: {img_path}")
                    continue
                
                # Basic image checks
                height, width, channels = img.shape
                
                # Validate image dimensions and channels
                if height < 100 or width < 100:
                    print(f"⚠️ Small image: {img_path} (Size: {width}x{height})")
                    continue
                
                if channels != 3:
                    print(f"⚠️ Invalid channels in {img_path}")
                    continue
                
                valid_images.append(img_path)
            
            except Exception as e:
                print(f"❌ Error processing {img_path}: {e}")
        
        return valid_images
    
    def create_dataloaders(self):
        # Load and validate image paths
        clear_images = self._get_image_paths('clear')
        underwater_images = self._get_image_paths('underwater')
        
        # Validate images
        clear_images = self.validate_images(clear_images)
        underwater_images = self.validate_images(underwater_images)
        
        # Validate dataset
        if not clear_images or not underwater_images:
            raise ValueError("""
            ❌ No valid images found in dataset!
            
            Dataset Structure Required:
            dataset/
            ├── clear/
            │   ├── image1.jpg
            │   └── image2.png
            └── underwater/
                ├── image1.jpeg
                └── image2.bmp
            
            Supported Formats:
            - JPG/JPEG
            - PNG
            - BMP
            - TIFF
            - WebP
            - GIF
            """)
        
        # Ensure equal number of images
        min_length = min(len(clear_images), len(underwater_images))
        clear_images = clear_images[:min_length]
        underwater_images = underwater_images[:min_length]
        
        # Split dataset
        train_size = int(0.8 * min_length)
        train_clear = clear_images[:train_size]
        train_underwater = underwater_images[:train_size]
        
        val_clear = clear_images[train_size:]
        val_underwater = underwater_images[train_size:]
        
        # Create datasets
        train_dataset = UnderwaterDataset(
            train_clear, 
            train_underwater, 
            transform=self.transform
        )
        
        val_dataset = UnderwaterDataset(
            val_clear, 
            val_underwater
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=self.config['num_workers'],
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=self.config['num_workers'],
            pin_memory=True
        )
        
        return train_loader, val_loader, None

def visualize_dataset(train_loader):
    """
    Visualize dataset samples
    """
    plt.figure(figsize=(15, 5))
    
    for batch_idx, (underwater, clear) in enumerate(train_loader):
        if batch_idx >= 3:  # Show first 3 batches
            break
        
        for i in range(min(4, underwater.shape[0])):
            plt.subplot(3, 8, batch_idx * 8 + i + 1)
            plt.imshow(underwater[i].permute(1, 2, 0))
            plt.title(f'Underwater {batch_idx}-{i}')
            plt.axis('off')
            
            plt.subplot(3, 8, batch_idx * 8 + i + 5)
            plt.imshow(clear[i].permute(1, 2, 0))
            plt.title(f'Clear {batch_idx}-{i}')
            plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_samples.png')
    print("📊 Dataset sample visualization saved as 'dataset_samples.png'")

def validate_dataset(preprocessor):
    try:
        train_loader, val_loader, _ = preprocessor.create_dataloaders()
        
        print("\n🔍 Dataset Validation:")
        print(f"Training Batches: {len(train_loader)}")
        print(f"Validation Batches: {len(val_loader)}")
        
        # Visualize dataset
        visualize_dataset(train_loader)
        
        # Sample batch inspection
        for underwater, clear in train_loader:
            print("Sample Batch Shape:")
            print(f"Underwater Images: {underwater.shape}")
            print(f"Clear Images: {clear.shape}")
            break
    
    except Exception as e:
        print(f"❌ Dataset Validation Failed: {e}")

if __name__ == "__main__":
    preprocessor = DatasetPreprocessor()
    validate_dataset(preprocessor)
