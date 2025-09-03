import torch
import os
import numpy as np
from dataset_preprocessor import DatasetPreprocessor
from model_trainer import UnderwaterEnhancementModel
import matplotlib.pyplot as plt

def load_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    
    model = UnderwaterEnhancementModel()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # Set to evaluation mode
    
    print("Checkpoint Details:")
    print(f"Epoch: {checkpoint['epoch']}")
    print(f"Train Loss: {checkpoint['train_loss']}")
    print(f"Validation Loss: {checkpoint['val_loss']}")
    
    return model

def test_model_inference(model, train_loader, val_loader):
    """
    Test model on a few sample images
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Prefer validation loader, fallback to training loader
    test_loader = val_loader or train_loader
    
    if test_loader is None:
        print("No data loader available for testing!")
        return
    
    # Select a few random images to visualize
    with torch.no_grad():
        for underwater, clear in test_loader:
            underwater = underwater.to(device)
            clear = clear.to(device)
            
            # Model inference
            enhanced = model(underwater)
            
            # Convert tensors to numpy for visualization
            underwater_np = underwater.cpu().numpy()
            clear_np = clear.cpu().numpy()
            enhanced_np = enhanced.cpu().numpy()
            
            # Visualize results
            plt.figure(figsize=(15, 5))
            for i in range(min(3, len(underwater))):
                plt.subplot(3, 3, i*3 + 1)
                plt.title('Underwater Image')
                plt.imshow(np.transpose(underwater_np[i], (1, 2, 0)))
                
                plt.subplot(3, 3, i*3 + 2)
                plt.title('Enhanced Image')
                plt.imshow(np.transpose(enhanced_np[i], (1, 2, 0)))
                
                plt.subplot(3, 3, i*3 + 3)
                plt.title('Ground Truth')
                plt.imshow(np.transpose(clear_np[i], (1, 2, 0)))
            
            plt.tight_layout()
            plt.savefig('model_inference_results.png')
            plt.close()
            
            break  # Just process first batch

def main():
    # Path to your checkpoint
    checkpoint_path = r'model_checkpoints\model_checkpoint_epoch_49.pth'
    
    # Load the model
    loaded_model = load_checkpoint(checkpoint_path)
    
    # Prepare dataset
    preprocessor = DatasetPreprocessor()
    train_loader, val_loader, test_loader = preprocessor.create_dataloaders()
    
    # Diagnostic print
    print(f"Train Loader: {train_loader}")
    print(f"Val Loader: {val_loader}")
    print(f"Test Loader: {test_loader}")
    
    # Test model inference
    test_model_inference(loaded_model, train_loader, val_loader)
    
    print("Inference complete. Check 'model_inference_results.png'")

if __name__ == "__main__":
    main()