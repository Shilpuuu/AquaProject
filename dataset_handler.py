import os
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import requests
import zipfile

class UIEBDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = [f for f in os.listdir(root_dir) if f.endswith(('.jpg', '.png'))]
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.images[idx])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = self.transform(image=image)['image']
        
        return image

def download_uieb_dataset(download_dir):
    """
    Download and extract UIEB dataset
    """
    os.makedirs(download_dir, exist_ok=True)
    dataset_url = "https://github.com/Li-Chongyi/Dataset_UIEB/raw/master/UIEB.zip"
    zip_path = os.path.join(download_dir, 'UIEB.zip')
    
    # Download dataset
    if not os.path.exists(zip_path):
        print("Downloading UIEB Dataset...")
        response = requests.get(dataset_url, stream=True)
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    
    # Extract dataset
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(download_dir)
    
    print("Dataset downloaded and extracted successfully!")

def main():
    download_dir = os.path.join(os.path.dirname(__file__), 'data')
    download_uieb_dataset(download_dir)

if __name__ == "__main__":
    main()
