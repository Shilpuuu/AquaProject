import os
from mongodb_handler import MongoClient, ObjectId
from mongodb_handler import MongoDBHandler
import logging
import json

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='mongodb_test.log',
    filemode='w'
)

def test_mongodb_operations():
    print("🧪 Starting MongoDB Interaction Test")
    
    # Create MongoDBHandler instance
    handler = MongoDBHandler()
    
    # Verify database and collection
    print(f"Database Name: {handler.db.name}")
    print(f"Collection Name: {handler.collection.name}")
    
    # Simulate an enhancement result
    test_image_path = os.path.join(os.path.dirname(__file__), 'test_image.jpg')
    
    # Create a test image if it doesn't exist
    if not os.path.exists(test_image_path):
        # Create a dummy file for testing
        with open(test_image_path, 'wb') as f:
            f.write(b'dummy image data')
    
    # Test saving enhancement result
    print("\n📸 Testing save_enhancement_result...")
    metrics = {
        'psnr': 35.5,  # Peak Signal-to-Noise Ratio
        'ssim': 0.95   # Structural Similarity Index
    }
    
    result_id = handler.save_enhancement_result(
        original_image_path=test_image_path, 
        enhanced_image_filename='enhanced_test_image.jpg', 
        metrics=metrics
    )
    
    print(f"✅ Result ID: {result_id}")
    
    # Detailed MongoDB query debugging
    print("\n🔍 Direct MongoDB Query Debugging...")
    try:
        # Direct query using PyMongo
        direct_result = handler.collection.find_one({'_id': result_id})
        print("Direct MongoDB Query Result:")
        print(json.dumps(direct_result, default=str))
    except Exception as e:
        print(f"Error in direct query: {e}")
    
    # Test retrieving enhancement result
    print("\n🔍 Testing get_enhancement_result...")
    retrieved_result = handler.get_enhancement_result(result_id)
    
    # Detailed debugging
    print("\nDebugging Information:")
    print(f"Result ID: {result_id}")
    print(f"Retrieved Result: {retrieved_result}")
    print(f"Storage Method: {handler.storage_method}")
    print(f"Connection Diagnostics: {handler.connection_diagnostics}")
    
    if retrieved_result is None:
        print("❌ Failed to retrieve enhancement result")
        
        # Print out all results in the collection for debugging
        try:
            print("\nAll results in collection:")
            for doc in handler.collection.find():
                print(json.dumps(doc, default=str))
        except Exception as e:
            print(f"Error querying collection: {e}")
    else:
        print("\nRetrieved Result Details:")
        print(f"Original Image: {retrieved_result.get('original_image')}")
        print(f"Enhanced Image: {retrieved_result.get('enhanced_image')}")
        print(f"Metrics: {retrieved_result.get('metrics')}")
        
        # Validate retrieved result
        assert retrieved_result is not None, "Failed to retrieve enhancement result"
        assert retrieved_result.get('metrics') == metrics, "Retrieved metrics do not match"
    
    print("\n🎉 MongoDB Test Completed!")

if __name__ == '__main__':
    test_mongodb_operations()