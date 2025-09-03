import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

class DatasetExplorer:
    def __init__(self, dataset_path='uieb_dataset'):
        """
        Initialize dataset explorer
        
        Args:
            dataset_path (str): Path to the synthetic underwater dataset
        """
        self.dataset_path = dataset_path
        self.clear_dir = os.path.join(dataset_path, 'clear')
        self.underwater_dir = os.path.join(dataset_path, 'underwater')
        self.metadata_path = os.path.join(dataset_path, 'dataset_metadata.csv')
    
    def visualize_image_pairs(self, num_samples=5):
        """
        Visualize clear and corresponding underwater image pairs
        
        Args:
            num_samples (int): Number of image pairs to display
        """
        clear_images = os.listdir(self.clear_dir)
        underwater_images = os.listdir(self.underwater_dir)
        
        plt.figure(figsize=(15, 5*num_samples))
        
        for i in range(min(num_samples, len(clear_images))):
            # Read images
            clear_img = cv2.imread(os.path.join(self.clear_dir, clear_images[i]))
            underwater_img = cv2.imread(os.path.join(self.underwater_dir, underwater_images[i]))
            
            # Convert BGR to RGB
            clear_img = cv2.cvtColor(clear_img, cv2.COLOR_BGR2RGB)
            underwater_img = cv2.cvtColor(underwater_img, cv2.COLOR_BGR2RGB)
            
            # Plot
            plt.subplot(num_samples, 2, 2*i+1)
            plt.title(f'Clear Image {i+1}')
            plt.imshow(clear_img)
            plt.axis('off')
            
            plt.subplot(num_samples, 2, 2*i+2)
            plt.title(f'Underwater Image {i+1}')
            plt.imshow(underwater_img)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('image_pairs.png')
        plt.close()
    
    def analyze_dataset_statistics(self):
        """
        Comprehensive dataset statistical analysis
        """
        # Read metadata
        df = pd.read_csv(self.metadata_path)
        
        # Basic statistics
        print("Dataset Statistics:")
        print("-" * 30)
        print(f"Total Images: {len(df)}")
        
        # Brightness analysis
        print("\nBrightness Statistics:")
        brightness_stats = df[['mean_brightness', 'std_brightness']].describe()
        print(brightness_stats)
        
        # Visualization of brightness distribution
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        sns.histplot(df['mean_brightness'], kde=True)
        plt.title('Mean Brightness Distribution')
        plt.xlabel('Mean Brightness')
        
        plt.subplot(1, 2, 2)
        sns.histplot(df['std_brightness'], kde=True)
        plt.title('Brightness Variation Distribution')
        plt.xlabel('Brightness Standard Deviation')
        
        plt.tight_layout()
        plt.savefig('brightness_distribution.png')
        plt.close()
    
    def color_analysis(self):
        """
        Analyze color characteristics of images
        """
        def compute_color_stats(image_dir):
            color_stats = []
            for img_name in os.listdir(image_dir):
                img_path = os.path.join(image_dir, img_name)
                img = cv2.imread(img_path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                color_stats.append({
                    'filename': img_name,
                    'mean_red': np.mean(img_rgb[:,:,0]),
                    'mean_green': np.mean(img_rgb[:,:,1]),
                    'mean_blue': np.mean(img_rgb[:,:,2])
                })
            
            return pd.DataFrame(color_stats)
        
        # Analyze clear and underwater images
        clear_color_stats = compute_color_stats(self.clear_dir)
        underwater_color_stats = compute_color_stats(self.underwater_dir)
        
        # Visualize color distributions
        plt.figure(figsize=(15, 5))
        
        color_channels = ['mean_red', 'mean_green', 'mean_blue']
        titles = ['Red Channel', 'Green Channel', 'Blue Channel']
        
        for i, (channel, title) in enumerate(zip(color_channels, titles), 1):
            plt.subplot(1, 3, i)
            sns.boxplot(
                data=[clear_color_stats[channel], underwater_color_stats[channel]],
                orient='h',
                palette=['blue', 'green']
            )
            plt.title(f'{title} Distribution')
            plt.xlabel('Pixel Intensity')
        
        plt.tight_layout()
        plt.savefig('color_distribution.png')
        plt.close()
    
    def generate_report(self):
        """
        Generate comprehensive dataset report
        """
        # Create report directory
        os.makedirs('dataset_report', exist_ok=True)
        
        # Redirect stdout to file
        with open('dataset_report/dataset_analysis.txt', 'w') as f:
            # Capture print statements
            import sys
            original_stdout = sys.stdout
            sys.stdout = f
            
            # Run analyses
            self.analyze_dataset_statistics()
            sys.stdout = original_stdout
        
        # Generate visualizations
        self.visualize_image_pairs()
        self.color_analysis()
        
        print("Dataset report generated successfully!")

def main():
    # Initialize explorer
    explorer = DatasetExplorer()
    
    # Generate comprehensive report
    explorer.generate_report()

if __name__ == "__main__":
    main()
