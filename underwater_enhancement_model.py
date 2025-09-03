import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16, VGG16_Weights

class UnderwaterImageEnhancementModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Encoder (Feature Extraction)
        vgg = vgg16(weights=VGG16_Weights.DEFAULT)
        self.encoder = nn.Sequential(*list(vgg.features.children())[:-1])
        
        # Freeze encoder weights
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        # Decoder (Image Restoration)
        self.decoder = nn.Sequential(
            # Upsampling and reconstruction layers
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Tanh()  # Normalize output to [-1, 1]
        )
    
    def forward(self, x):
        # Extract features
        features = self.encoder(x)
        
        # Reconstruct image
        enhanced_image = self.decoder(features)
        
        return enhanced_image

class LossFunction(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Perceptual loss using pre-trained VGG
        vgg = vgg16(weights=VGG16_Weights.DEFAULT).features
        self.vgg_layers = vgg[:16]  # Use first 16 layers for feature extraction
        
        # Freeze VGG layers
        for param in self.vgg_layers.parameters():
            param.requires_grad = False
    
    def forward(self, enhanced_image, original_image):
        # Compute perceptual loss
        enhanced_features = self.vgg_layers(enhanced_image)
        original_features = self.vgg_layers(original_image)
        
        # Perceptual loss
        perceptual_loss = F.mse_loss(enhanced_features, original_features)
        
        # Pixel-wise loss
        pixel_loss = F.l1_loss(enhanced_image, original_image)
        
        # Combined loss
        total_loss = perceptual_loss + 0.1 * pixel_loss
        
        return total_loss

def main():
    # Model initialization
    model = UnderwaterImageEnhancementModel()
    loss_fn = LossFunction()
    
    # Sample input
    x = torch.randn(1, 3, 224, 224)
    
    # Forward pass
    output = model(x)
    print("Model Output Shape:", output.shape)

if __name__ == "__main__":
    main()
