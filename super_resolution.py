import os
import cv2
import numpy as np
import logging

class SimpleSuperResolution:
    def __init__(self):
        """Initialize super-resolution enhancement"""
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s: %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Initialize ESRGAN model
        try:
            model_path = "models/ESRGAN_x4.pb"
            if os.path.exists(model_path):
                self.model = cv2.dnn_superres.DnnSuperResImpl_create()
                self.model.readModel(model_path)
                self.model.setModel("ESRGAN", 4)
                self.logger.info("ESRGAN model loaded successfully")
            else:
                self.logger.warning("ESRGAN model not found. Using OpenCV interpolation as fallback")
                self.model = None
        except Exception as e:
            self.logger.warning(f"Failed to load ESRGAN model: {e}")
            self.model = None

    def enhance(self, image):
        """Enhance image using super-resolution"""
        try:
            if self.model is None:
                # Fallback to OpenCV interpolation
                self.logger.warning("Using OpenCV interpolation as fallback")
                height, width = image.shape[:2]
                result = cv2.resize(image, (width * 4, height * 4), interpolation=cv2.INTER_CUBIC)
            else:
                # Use ESRGAN for enhancement
                result = self.model.upsample(image)
            
            return result
        except Exception as e:
            self.logger.error(f"Enhancement error: {e}")
            return image  # Return original if enhancement fails
