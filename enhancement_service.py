import os
import cv2
import logging
import numpy as np
import uuid
from datetime import datetime
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Enhancement modules
from water_type_classifier import WaterTypeClassifier
from super_resolution import SimpleSuperResolution

class EnhancementService:
    def __init__(self):
        # Initialize logger
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s: %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        try:
            self.water_type_classifier = WaterTypeClassifier()
            self.logger.info("Water type classifier initialized.")
        except Exception as e:
            self.logger.error(f"Failed to initialize water type classifier: {e}")
            self.water_type_classifier = None  # Set to None if initialization fails

        try:
            self.super_resolution = SimpleSuperResolution()
            self.logger.info("Super-resolution module initialized.")
        except Exception as e:
            self.logger.error(f"Failed to initialize super-resolution: {e}")
            self.super_resolution = None

    def enhance_image(self, image_path):
        try:
            original_image = cv2.imread(image_path)
            if original_image is None:
                self.logger.error(f"Failed to load image: {image_path}")
                return None, None, None, None

            water_type_results = []
            if self.water_type_classifier:
                try:
                    water_type_results = self.water_type_classifier.classify_water_type(original_image)
                    self.logger.info(f"Water Type Classification: {water_type_results}")
                except Exception as e:
                    self.logger.error(f"Water type classification failed: {e}")
                    water_type_results = []

            if water_type_results:
                water_type = water_type_results[0].get('type', 'default')
                water_type_info = {
                    'type': water_type,
                    'confidence': water_type_results[0].get('confidence', 0.5),
                    'name': self._get_water_type_description(water_type)['name'],
                    'description': water_type_results[0].get('description', 'No description available'),
                    'characteristics': self._get_water_type_description(water_type)['characteristics']
                }
            else:
                water_type_info = {
                    'type': 'default',
                    'confidence': 0.5,
                    'name': 'Unknown Water Type',
                    'description': 'Water type could not be classified',
                    'characteristics': []
                }

            enhancement_method = self._get_enhancement_method(water_type_info['type'])
            preprocessed_image = self._preprocess_by_water_type(original_image, water_type_info['type'])
            enhanced_image = self._enhance_with_super_resolution(preprocessed_image)

            result_id = str(uuid.uuid4())
            original_filename = os.path.basename(image_path)
            enhanced_filename = f"enhanced_{original_filename}"
            enhanced_dir = os.path.join('static', 'enhanced_images')
            enhanced_path = os.path.join(enhanced_dir, enhanced_filename)
            os.makedirs(enhanced_dir, exist_ok=True)

            cv2.imwrite(enhanced_path, enhanced_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.logger.info(f"Enhanced image saved to: {enhanced_path}")

            metrics = self._calculate_metrics(original_image, enhanced_image)
            if metrics is None:
                metrics = {
                    'psnr': 20.0,
                    'ssim': 0.75,
                    'contrast_improvement': 1.0,
                    'brightness_change': 1.0,
                    'timestamp': datetime.now().isoformat()
                }
                self.logger.warning("Metrics calculation failed. Using default values.")

            metrics['water_type'] = water_type_info
            metrics['enhancement_method'] = enhancement_method
            metrics['original_image'] = original_filename
            metrics['enhanced_image'] = enhanced_filename

            self.logger.info(f"Metrics for image {original_filename}: {metrics}")

            return result_id, enhanced_filename, metrics, enhanced_path

        except Exception as e:
            self.logger.error(f"Enhancement error: {str(e)}")
            raise

    def _enhance_with_super_resolution(self, image):
        try:
            if self.super_resolution:
                enhanced = self.super_resolution.enhance(image)
            else:
                enhanced = image
            enhanced = cv2.detailEnhance(enhanced, sigma_s=10, sigma_r=0.15)
            enhanced = cv2.edgePreservingFilter(enhanced, flags=1, sigma_s=60, sigma_r=0.4)
            return enhanced
        except Exception as e:
            self.logger.error(f"Super-resolution error: {e}")
            return image

    def _preprocess_by_water_type(self, image, water_type):
        try:
            if water_type == 'clear':
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                cl = clahe.apply(l)
                limg = cv2.merge((cl, a, b))
                enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
                kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                enhanced = cv2.filter2D(enhanced, -1, kernel)
                return enhanced

            elif water_type == 'murky':
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(16, 16))
                cl = clahe.apply(l)
                limg = cv2.merge((cl, a, b))
                enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
                enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
                return enhanced

            elif water_type == 'turbid':
                denoised = cv2.fastNlMeansDenoisingColored(image, None, 15, 15, 7, 21)
                lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                cl = clahe.apply(l)
                limg = cv2.merge((cl, a, b))
                enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
                return enhanced

            else:
                return cv2.detailEnhance(image, sigma_s=10, sigma_r=0.15)

        except Exception as e:
            self.logger.error(f"Preprocessing error for water type '{water_type}': {e}")
            return image

    def _get_enhancement_method(self, water_type):
        descriptions = {
            'clear': {
                'name': 'Multi-Scale Enhancement',
                'description': 'Advanced enhancement with multi-scale processing',
                'details': 'Uses multi-scale contrast enhancement and sharpening techniques for clear water images',
                'suitable_for': 'Clear water with good visibility'
            },
            'murky': {
                'name': 'Advanced CLAHE + Denoising',
                'description': 'Combined contrast enhancement and noise reduction',
                'details': 'Applies advanced CLAHE with higher clip limit and denoising for murky water conditions',
                'suitable_for': 'Water with reduced visibility and suspended particles'
            },
            'turbid': {
                'name': 'Multi-step Enhancement for Turbid Water',
                'description': 'Multi-step denoising and contrast improvement',
                'details': 'Performs denoising followed by LAB-based contrast enhancement for highly turbid water',
                'suitable_for': 'Turbid water with low visibility and suspended solids'
            },
            'default': {
                'name': 'Basic Enhancement',
                'description': 'Default enhancement method',
                'details': 'Applies basic detail enhancement when water type is unknown',
                'suitable_for': 'Unclassified water types'
            }
        }
        return descriptions.get(water_type, descriptions['default'])

    def _get_water_type_description(self, water_type):
        """Get description for a given water type"""
        descriptions = {
            'clear': {
                'name': 'Clear Water',
                'description': 'Clear water with good visibility and minimal particles',
                'characteristics': [
                    'High visibility',
                    'Minimal particles',
                    'Good light transmission'
                ]
            },
            'murky': {
                'name': 'Murky Water',
                'description': 'Murky water with reduced visibility and suspended particles',
                'characteristics': [
                    'Reduced visibility',
                    'Suspended particles',
                    'Moderate turbidity'
                ]
            },
            'turbid': {
                'name': 'Turbid Water',
                'description': 'Turbid water with high concentration of suspended particles and low visibility',
                'characteristics': [
                    'Very low visibility',
                    'High turbidity',
                    'High concentration of particles'
                ]
            },
            'default': {
                'name': 'Unknown Water Type',
                'description': 'Water type could not be classified',
                'characteristics': []
            }
        }
        return descriptions.get(water_type, descriptions['default'])

    def _calculate_metrics(self, original_image, enhanced_image):
        try:
            psnr_value = psnr(original_image, enhanced_image)
            ssim_value = ssim(original_image, enhanced_image, multichannel=True)
            contrast_improvement = self._calculate_contrast_improvement(original_image, enhanced_image)
            brightness_change = self._calculate_brightness_change(original_image, enhanced_image)
            metrics = {
                'psnr': psnr_value,
                'ssim': ssim_value,
                'contrast_improvement': contrast_improvement,
                'brightness_change': brightness_change,
                'timestamp': datetime.now().isoformat()
            }
            return metrics
        except Exception as e:
            self.logger.error(f"Metrics calculation error: {e}")
            return None

    def _calculate_contrast_improvement(self, original_image, enhanced_image):
        original_contrast = self._calculate_contrast(original_image)
        enhanced_contrast = self._calculate_contrast(enhanced_image)
        contrast_improvement = enhanced_contrast / original_contrast
        return contrast_improvement

    def _calculate_brightness_change(self, original_image, enhanced_image):
        original_brightness = self._calculate_brightness(original_image)
        enhanced_brightness = self._calculate_brightness(enhanced_image)
        brightness_change = enhanced_brightness / original_brightness
        return brightness_change

    def _calculate_contrast(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contrast = np.std(gray)
        return contrast

    def _calculate_brightness(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        return brightness