import sys
import platform
import subprocess
import os

def check_mongodb_installation():
    print("🔍 MongoDB Installation Diagnostics")
    print("=" * 40)
    
    # System Information
    print("System Information:")
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"Python Version: {sys.version}")
    
    # Potential MongoDB installation paths
    potential_paths = [
        r'C:\Program Files\MongoDB\Server',
        r'C:\MongoDB\bin',
        r'C:\Program Files\MongoDB\Tools',
    ]
    
    mongodb_paths = []
    
    print("\n🔎 Searching for MongoDB installation...")
    for base_path in potential_paths:
        if os.path.exists(base_path):
            print(f"Found potential MongoDB directory: {base_path}")
            mongodb_paths.append(base_path)
            
            # List subdirectories (potential versions)
            try:
                versions = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
                print("  Versions found:", versions)
            except Exception as e:
                print(f"  Error listing versions: {e}")
    
    # Check PATH environment variable
    print("\n🌐 PATH Environment Variable:")
    path_dirs = os.environ.get('PATH', '').split(os.pathsep)
    mongodb_path_entries = [p for p in path_dirs if 'mongodb' in p.lower()]
    
    if mongodb_path_entries:
        print("MongoDB-related PATH entries:")
        for entry in mongodb_path_entries:
            print(f"  - {entry}")
    else:
        print("No MongoDB-related entries found in PATH")
    
    # Try to run MongoDB commands
    print("\n🖥️ Attempting to run MongoDB commands:")
    commands_to_try = ['mongo --version', 'mongod --version']
    
    for cmd in commands_to_try:
        try:
            print(f"\nRunning: {cmd}")
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
        except Exception as e:
            print(f"Error running {cmd}: {e}")

if __name__ == '__main__':
    check_mongodb_installation()
