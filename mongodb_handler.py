import os
import json
import logging
import uuid
from datetime import datetime

# Global MongoDB Availability Flag
MONGODB_AVAILABLE = False

try:
    from pymongo import MongoClient
    MONGODB_AVAILABLE = True
except ImportError:
    MongoClient = None

# Global MongoDB Availability Flag
MONGODB_AVAILABLE = False

try:
    from pymongo import MongoClient
    MONGODB_AVAILABLE = True
except ImportError:
    MongoClient = None

class MongoDBHandler:
    def __init__(self, connection_string=None, database_name='aquavision'):
        # Configure logging
        logging.basicConfig(
            level=logging.INFO, 
            format='%(asctime)s - %(levelname)s: %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Default connection string
        if connection_string is None:
            connection_string = 'mongodb://localhost:27017/'
        
        # JSON storage path as fallback
        project_root = os.path.abspath(os.path.dirname(__file__))
        self.json_storage_path = os.path.join(
            project_root, 
            'data',
            'enhancement_results.json'
        )
        
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(self.json_storage_path), exist_ok=True)
        
        # Initialize empty JSON file if it doesn't exist
        if not os.path.exists(self.json_storage_path):
            with open(self.json_storage_path, 'w') as f:
                json.dump([], f)
        
        self.logger.info(f"JSON storage initialized at: {self.json_storage_path}")
        
        # MongoDB connection
        try:
            self.client = MongoClient(connection_string, serverSelectionTimeoutMS=2000)
            self.db = self.client[database_name]
            self.collection = self.db['enhancement_results']
            
            # Test connection
            self.client.server_info()
            self.logger.info("✅ MongoDB connection established")
            
        except Exception as mongo_error:
            self.logger.error(f"MongoDB connection failed: {mongo_error}")
            self.collection = None
            self.logger.warning("MongoDB not available, using JSON storage")
    
    def insert_one(self, result_data):
        """
        Insert result data with fallback to JSON
        
        Args:
            result_data (dict): Enhancement result to store
        """
        try:
            # Try MongoDB first
            if self.collection is not None:
                try:
                    # Check if document exists first
                    existing = self.collection.find_one({'_id': result_data['_id']})
                    if existing:
                        # Update existing document instead of inserting
                        self.collection.update_one(
                            {'_id': result_data['_id']},
                            {'$set': result_data}
                        )
                        self.logger.info(f"✅ Updated existing document in MongoDB: {result_data['_id']}")
                    else:
                        self.collection.insert_one(result_data)
                        self.logger.info(f"✅ Inserted new document in MongoDB: {result_data['_id']}")
                    return
                except Exception as mongo_error:
                    self.logger.error(f"MongoDB storage error: {mongo_error}")
                    # Fallback to JSON storage on any MongoDB error
            
            # Fallback to JSON storage
            self._save_to_json(result_data)
            self.logger.info(f"✅ Result saved to JSON: {result_data['_id']}")
            
        except Exception as e:
            self.logger.error(f"Result storage error: {e}")
            raise Exception(f"Failed to save result: {str(e)}")
    
    def get_enhancement_result(self, result_id):
        """
        Retrieve enhancement result
        
        Args:
            result_id (str): Unique result identifier
        
        Returns:
            dict: Enhancement result or None
        """
        try:
            # Try MongoDB first
            if self.collection is not None:
                try:
                    result = self.collection.find_one({'_id': result_id})
                    if result:
                        self.logger.info(f"Found result in MongoDB: {result_id}")
                        return result
                except Exception as mongo_error:
                    self.logger.error(f"MongoDB retrieval error: {mongo_error}")
            
            # Fallback to JSON
            result = self._get_result_from_json(result_id)
            if result:
                self.logger.info(f"Found result in JSON: {result_id}")
            else:
                self.logger.warning(f"Result not found: {result_id}")
            return result
            
        except Exception as e:
            self.logger.error(f"Result retrieval error: {e}")
            raise
    
    def _save_to_json(self, result_data):
        """
        Save result to JSON file
        
        Args:
            result_data (dict): Result to save
        """
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(self.json_storage_path), exist_ok=True)
            
            # Read existing results or create new list
            results = []
            if os.path.exists(self.json_storage_path):
                try:
                    with open(self.json_storage_path, 'r') as f:
                        results = json.load(f)
                except json.JSONDecodeError:
                    self.logger.warning("Invalid JSON file, creating new")
                    results = []
            
            # Add new result
            results.append(result_data)
            
            # Write back to file
            with open(self.json_storage_path, 'w') as f:
                json.dump(results, f, indent=4)
            
            self.logger.info(f"Result saved to JSON: {result_data['_id']}")
            
        except Exception as e:
            self.logger.error(f"JSON storage error: {e}")
            raise
    
    def _get_result_from_json(self, result_id):
        """
        Retrieve result from JSON file
        
        Args:
            result_id (str): Result identifier
        
        Returns:
            dict: Result or None
        """
        try:
            # Ensure file exists
            if not os.path.exists(self.json_storage_path):
                # Prepare result data with default values
                result_data = {
                    '_id': result_id,
                    'original_path': '',
                    'enhanced_path': '',
                    'timestamp': datetime.now().isoformat(),
                    'metrics': {'psnr': 0.0, 'ssim': 0.0}
                }
                
                # Log result data
                self.logger.info(f"Result data: {json.dumps(result_data, indent=2)}")
                
                # Save to JSON
                self._save_to_json(result_data)
                return result_data
            
            # Read results
            with open(self.json_storage_path, 'r') as f:
                results = json.load(f)
            
            # Find matching result
            for result in results:
                if result.get('_id') == result_id:
                    self.logger.info(f"Found result in JSON: {result_id}")
                    return result
            
            self.logger.warning(f"Result not found in JSON: {result_id}")
            return None
            
        except Exception as e:
            self.logger.error(f"JSON retrieval error: {e}")
            return None

# Utility function to check MongoDB availability
def is_mongodb_available():
    global MONGODB_AVAILABLE
    return MONGODB_AVAILABLE