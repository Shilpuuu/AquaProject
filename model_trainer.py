import os
import torch
import torch.nn as nn
import torch.optim as optim
import sys

# Diagnostic Wandb import
try:
    import wandb
    print(f"Wandb imported successfully")
except ImportError:
    print("Wandb is not installed. Install it using: pip install wandb")
    wandb = None

from tqdm import tqdm
import numpy as np

from dataset_preprocessor import DatasetPreprocessor

class UnderwaterEnhancementModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, kernel_size=2, stride=2),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class ModelTrainer:
    def __init__(self, config=None):
        self.config = config or {
            'learning_rate': 1e-3,
            'epochs': 50,
            'batch_size': 32,
            'project': 'underwater-image-enhancement',
            'entity': 'shilparao1707-institution'
        }
        
        # Use a simple, local directory for checkpoints
        self.checkpoint_dir = 'model_checkpoints'
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Device selection with more robust error handling
        self.device = self._get_device()
        
        # Model, loss, and optimizer initialization
        self.model = UnderwaterEnhancementModel().to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config['learning_rate']
        )
        
        # Wandb initialization
        self.wandb_enabled = self._init_wandb()

    def _get_device(self):
        """
        Intelligent and robust device selection
        """
        try:
            if torch.cuda.is_available():
                print("CUDA GPU Available. Using CUDA.")
                return torch.device('cuda')
            elif torch.backends.mps.is_available():
                print("Apple Silicon GPU Available. Using MPS.")
                return torch.device('mps')
            else:
                print("No GPU Available. Using CPU.")
                return torch.device('cpu')
        except Exception as e:
            print(f"Device Selection Error: {e}")
            return torch.device('cpu')

    def _init_wandb(self):
        """
        Robust Wandb initialization with comprehensive error handling
        """
        if wandb is None:
            print("❌ Wandb is not installed. Logging will be disabled.")
            return False
        
        try:
            # Initialize wandb with minimal configuration
            run = wandb.init(
                project=self.config['project'],
                entity=self.config['entity'],
                config=self.config,
                name=f"underwater-enhancement-{self.device}",
                mode="offline"  # Fallback to offline mode
            )
            
            # Minimal model watching
            if run:
                wandb.watch(self.model, log_freq=10)
                return True
            else:
                print("❌ Wandb initialization failed")
                return False
        
        except Exception as e:
            print(f"❌ Wandb Initialization Error: {e}")
            print(f"Python sys.path: {sys.path}")
            return False

    def train_epoch(self, train_loader):
        """
        Single training epoch with comprehensive tracking
        """
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(train_loader, desc="Training", unit="batch")
        
        for underwater, clear in progress_bar:
            # Move data to device with error handling
            try:
                underwater = underwater.to(self.device)
                clear = clear.to(self.device)
                
                self.optimizer.zero_grad()
                enhanced = self.model(underwater)
                loss = self.criterion(enhanced, clear)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': loss.item()})
                
                if self.wandb_enabled:
                    try:
                        wandb.log({'batch_loss': loss.item()})
                    except:
                        pass
            
            except Exception as e:
                print(f"Training Batch Error: {e}")
                continue
        
        return total_loss / len(train_loader)

    def validate(self, val_loader):
        """
        Validation loop with error handling
        """
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for underwater, clear in val_loader:
                try:
                    underwater = underwater.to(self.device)
                    clear = clear.to(self.device)
                    
                    enhanced = self.model(underwater)
                    loss = self.criterion(enhanced, clear)
                    total_loss += loss.item()
                
                except Exception as e:
                    print(f"Validation Batch Error: {e}")
                    continue
        
        return total_loss / len(val_loader)

    def save_checkpoint(self, epoch, train_loss, val_loss):
        """
        Checkpoint saving method with comprehensive error handling
        """
        try:
            # Ensure absolute path is used
            base_dir = os.path.abspath(os.getcwd())
            checkpoint_dir = os.path.join(base_dir, 'model_checkpoints')
            
            # Create directory if it doesn't exist
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            # Generate checkpoint filename
            checkpoint_filename = f'model_checkpoint_epoch_{epoch}.pth'
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_filename)
            
            # Prepare checkpoint dictionary
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': self.config
            }
            
            # Verbose logging
            print(f"Attempting to save checkpoint to: {checkpoint_path}")
            
            # Save checkpoint
            torch.save(checkpoint, checkpoint_path)
            print(f"✅ Checkpoint successfully saved: {checkpoint_filename}")
            
            # Log to wandb
            if self.wandb_enabled:
                try:
                    wandb.save(checkpoint_path)
                    print("✅ Checkpoint logged to Wandb")
                except Exception as wandb_error:
                    print(f"❌ Wandb logging failed: {wandb_error}")
            
            return checkpoint_path
        
        except Exception as e:
            print(f"❌ Checkpoint Saving Error: {e}")
            import traceback
            traceback.print_exc()
            return None

    def train(self, train_loader, val_loader):
        """
        Main training loop with comprehensive tracking
        """
        print("Starting Model Training")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.config['epochs']):
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}")
            
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            if self.wandb_enabled:
                try:
                    wandb.log({
                        'epoch': epoch,
                        'train_loss': train_loss,
                        'val_loss': val_loss
                    })
                except:
                    pass
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, train_loss, val_loss)
            
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Validation Loss: {val_loss:.4f}")
        
        if self.wandb_enabled:
            try:
                wandb.finish()
            except:
                pass

def main():
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    
    preprocessor = DatasetPreprocessor()
    train_loader, val_loader, _ = preprocessor.create_dataloaders()
    
    trainer = ModelTrainer()
    trainer.train(train_loader, val_loader)

if __name__ == "__main__":
    main()