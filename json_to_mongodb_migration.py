import os
import json
import logging
from mongodb_handler import MongoDBHandler
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='migration_debug.log',
    filemode='w'
)

def migrate_json_to_mongodb():
    """
    Migrate existing JSON enhancement results to MongoDB
    """
    # Print system diagnostic information
    print(f"Current Working Directory: {os.getcwd()}")
    print(f"Script Location: {os.path.dirname(os.path.abspath(__file__))}")
    print(f"User Home Directory: {os.path.expanduser('~')}")

    # Initialize MongoDB Handler
    mongodb_handler = MongoDBHandler()
    
    # Use predefined JSON storage path
    json_storage_path = mongodb_handler.json_storage_path
    
    # Additional file path debugging
    print(f"JSON Storage Path: {json_storage_path}")
    print(f"JSON File Exists: {os.path.exists(json_storage_path)}")

    try:
        # Check if JSON file exists
        if not os.path.exists(json_storage_path):
            print(f"❌ No JSON storage file found at {json_storage_path}")
            logging.warning(f"No JSON storage file found at {json_storage_path}")
            return 0
        
        # Read existing JSON results
        with open(json_storage_path, 'r') as f:
            try:
                existing_results = json.load(f)
                print(f"📊 Total results in JSON file: {len(existing_results)}")
                logging.info(f"Total results in JSON file: {len(existing_results)}")
            except json.JSONDecodeError:
                print("❌ Invalid JSON file format")
                logging.error("Invalid JSON file format")
                return 0
        
        # Track migration statistics
        migrated_count = 0
        failed_count = 0
        
        # Migrate each result
        for result in existing_results:
            try:
                # Print details of each result for debugging
                print(f"🔍 Processing result: {result}")
                
                # Ensure all required fields are present
                if not all(key in result for key in ['original_image', 'enhanced_image', 'metrics']):
                    print(f"⚠️ Skipping incomplete result: {result}")
                    logging.warning(f"Skipping incomplete result: {result}")
                    failed_count += 1
                    continue
                
                # Save to MongoDB
                result_id = mongodb_handler.save_enhancement_result(
                    result['original_image'], 
                    result['enhanced_image'], 
                    result.get('metrics', {'psnr': 0.0, 'ssim': 0.0})
                )
                
                if result_id:
                    migrated_count += 1
                    print(f"✅ Migrated result: {result_id}")
                    logging.info(f"Migrated result: {result_id}")
                else:
                    failed_count += 1
                    print(f"❌ Failed to migrate result: {result}")
                    logging.warning(f"Failed to migrate result: {result}")
            
            except Exception as e:
                print(f"❌ Error migrating individual result: {e}")
                logging.error(f"Error migrating individual result: {e}")
                failed_count += 1
        
        # Log migration summary
        print(f"🏁 Migration Complete - Migrated: {migrated_count}, Failed: {failed_count}")
        logging.info(f"Migration Complete - Migrated: {migrated_count}, Failed: {failed_count}")
        
        # Optional: Backup or remove the original JSON file
        if migrated_count > 0:
            backup_path = f'{json_storage_path}.backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
            os.rename(json_storage_path, backup_path)
            print(f"💾 Original JSON file backed up to {backup_path}")
            logging.info(f"Original JSON file backed up to {backup_path}")
        
        return migrated_count
    
    except Exception as migration_error:
        print(f"❌ Migration Error: {migration_error}")
        logging.error(f"Migration Error: {migration_error}")
        return 0

def main():
    print("🔄 Starting JSON to MongoDB Migration")
    migrated_count = migrate_json_to_mongodb()
    print(f"✅ Migration Complete. {migrated_count} results migrated.")

if __name__ == '__main__':
    main()