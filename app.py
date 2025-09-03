from flask import Flask, render_template, request, redirect, url_for, jsonify
import os
import logging
from werkzeug.utils import secure_filename
import uuid
from datetime import datetime

# Simplified imports
from enhancement_service import EnhancementService
from mongodb_handler import MongoDBHandler

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='flask_app_debug.log',
    filemode='w'
)

app = Flask(__name__)

# Configuration
project_root = os.path.dirname(os.path.abspath(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(project_root, 'static', 'uploads')
app.config['ENHANCED_FOLDER'] = os.path.join(project_root, 'static', 'enhanced_images')
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'tiff', 'bmp', 'gif'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize services
try:
    # Ensure directories exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['ENHANCED_FOLDER'], exist_ok=True)
    os.makedirs(os.path.join(project_root, 'model_checkpoints'), exist_ok=True)
    os.makedirs('static/uploads', exist_ok=True)
    os.makedirs('static/enhanced_images', exist_ok=True)
    os.makedirs('model_checkpoints', exist_ok=True)
    
    # Initialize services
    enhancement_service = EnhancementService()
    mongodb_handler = MongoDBHandler()
    
except Exception as init_error:
    logging.error(f"Initialization Error: {init_error}")
    raise

def allowed_file(filename):
    """Check if file has an allowed extension"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """Render the main upload page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Ensure all required directories exist
            required_dirs = [
                app.config['UPLOAD_FOLDER'],
                app.config['ENHANCED_FOLDER']
            ]
            for dir_path in required_dirs:
                try:
                    os.makedirs(dir_path, exist_ok=True)
                    logging.info(f"Created directory: {dir_path}")
                except Exception as dir_error:
                    logging.error(f"Failed to create directory {dir_path}: {dir_error}")
                    return jsonify({
                        'error': f'Failed to create directory: {dir_path}',
                        'details': str(dir_error)
                    }), 500
            
            # Save the file
            try:
                file.save(filepath)
                logging.info(f"File saved successfully: {filepath}")
            except Exception as save_error:
                logging.error(f"Failed to save file: {save_error}")
                return jsonify({
                    'error': 'Failed to save uploaded file',
                    'details': str(save_error)
                }), 500
            
            # Check if file exists and is readable
            if not os.path.exists(filepath):
                return jsonify({'error': f'File not saved: {filepath}'}), 500
            
            # Check if file can be read by OpenCV
            try:
                import cv2
                image = cv2.imread(filepath)
                if image is None:
                    return jsonify({'error': 'Failed to read image with OpenCV'}), 500
            except Exception as cv_error:
                logging.error(f"OpenCV error: {cv_error}")
                return jsonify({'error': 'Failed to process image'}), 500
            
            try:
                # Enhance the image
                result_id, enhanced_filename, metrics, enhanced_path = enhancement_service.enhance_image(filepath)
                
                if result_id is None or enhanced_filename is None:
                    return jsonify({'error': 'Image enhancement failed'}), 500
                    
                # Save to MongoDB
                result_data = {
                    '_id': result_id,
                    'original_path': filepath,
                    'enhanced_path': enhanced_path,
                    'timestamp': datetime.now().isoformat(),
                    'metrics': metrics
                }
                mongodb_handler.insert_one(result_data)
                
                # Get relative paths for template
                original_rel_path = os.path.relpath(filepath, os.path.join('static', 'uploads'))
                enhanced_rel_path = os.path.relpath(enhanced_path, os.path.join('static', 'enhanced_images'))
                
                # Render results template
                return render_template('results.html',
                    original=original_rel_path,
                    enhanced=enhanced_rel_path,
                    metrics=metrics
                )
                
            except Exception as e:
                logging.error(f"Enhancement Error: {str(e)}")
                # Generate a unique result ID even on error
                result_id = str(uuid.uuid4())
                return jsonify({
                    'error': 'Image enhancement failed',
                    'details': str(e),
                    'result_id': result_id
                }), 500
        
        return jsonify({'error': 'Invalid file type'}), 400
        
    except Exception as e:
        logging.error(f"Upload Error: {str(e)}")
        return jsonify({
            'error': 'Server error',
            'details': str(e)
        }), 500

if __name__ == '__main__':
    print("🌊 AquaVision Underwater Image Enhancement 🌊")
    print("-------------------------------------------")
    print("Open your web browser and navigate to:")
    print("http://127.0.0.1:5000/")
    print("\nTo stop the server, press Ctrl+C")
    app.run(debug=True, use_reloader=False)