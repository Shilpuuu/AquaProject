import os
import sys

def configure_mongodb_path():
    # MongoDB installation path
    mongodb_bin_path = r'C:\Program Files\MongoDB\Server\8.0\bin'
    
    # Check if path exists
    if not os.path.exists(mongodb_bin_path):
        print(f"❌ MongoDB path not found: {mongodb_bin_path}")
        return False
    
    # Add to system PATH
    current_path = os.environ.get('PATH', '')
    if mongodb_bin_path not in current_path:
        os.environ['PATH'] = mongodb_bin_path + os.pathsep + current_path
        print(f"✅ Added MongoDB bin path: {mongodb_bin_path}")
    
    # Verify MongoDB commands
    try:
        import subprocess
        result = subprocess.run(['mongod', '--version'], capture_output=True, text=True)
        print("MongoDB Version:")
        print(result.stdout)
        return True
    except Exception as e:
        print(f"❌ Error running MongoDB commands: {e}")
        return False

if __name__ == '__main__':
    success = configure_mongodb_path()
    sys.exit(0 if success else 1)
