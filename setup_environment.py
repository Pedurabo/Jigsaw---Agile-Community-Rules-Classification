#!/usr/bin/env python3
"""
Setup script for Jigsaw Rules Classification Competition
This script helps you set up your environment and check if everything is ready.
"""

import os
import sys
import subprocess
import importlib

def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 7:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True
    else:
        print(f"⚠ Python {version.major}.{version.minor}.{version.micro} might have compatibility issues")
        print("   Recommended: Python 3.7+")
        return False

def check_required_packages():
    """Check if required packages are installed"""
    print("\n📦 Checking required packages...")
    
    required_packages = [
        'pandas',
        'numpy', 
        'sklearn',
        'matplotlib',
        'seaborn',
        'nltk',
        'jupyter'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✓ {package} is installed")
        except ImportError:
            print(f"✗ {package} is missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠ Missing packages: {', '.join(missing_packages)}")
        print("   Run: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All required packages are installed!")
        return True

def check_data_files():
    """Check if data files are present"""
    print("\n📁 Checking data files...")
    
    required_files = ['dev.csv', 'test.csv']
    missing_files = []
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file} found")
        else:
            print(f"✗ {file} missing")
            missing_files.append(file)
    
    if missing_files:
        print(f"\n⚠ Missing data files: {', '.join(missing_files)}")
        print("   Please download from Kaggle competition page:")
        print("   https://kaggle.com/competitions/jigsaw-agile-community-rules")
        return False
    else:
        print("\n✓ All data files are present!")
        return True

def check_notebook():
    """Check if the main notebook exists"""
    print("\n📓 Checking notebook...")
    
    if os.path.exists('jigsaw_rules_classification_starter.ipynb'):
        print("✓ Main notebook found")
        return True
    else:
        print("✗ Main notebook missing")
        return False

def install_packages():
    """Install required packages"""
    print("\n🔧 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("✓ Packages installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("✗ Failed to install packages")
        return False

def download_nltk_data():
    """Download required NLTK data"""
    print("\n📚 Downloading NLTK data...")
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("✓ NLTK data downloaded!")
        return True
    except Exception as e:
        print(f"⚠ NLTK data download failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 Jigsaw Rules Classification - Environment Setup")
    print("=" * 50)
    
    # Check Python version
    python_ok = check_python_version()
    
    # Check packages
    packages_ok = check_required_packages()
    
    # Check data files
    data_ok = check_data_files()
    
    # Check notebook
    notebook_ok = check_notebook()
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 SETUP SUMMARY")
    print("=" * 50)
    
    if python_ok:
        print("✓ Python version: OK")
    else:
        print("⚠ Python version: Needs attention")
    
    if packages_ok:
        print("✓ Required packages: OK")
    else:
        print("⚠ Required packages: Missing")
        print("   Run: pip install -r requirements.txt")
    
    if data_ok:
        print("✓ Data files: OK")
    else:
        print("⚠ Data files: Missing")
        print("   Download from Kaggle competition page")
    
    if notebook_ok:
        print("✓ Notebook: OK")
    else:
        print("⚠ Notebook: Missing")
    
    # Offer to install packages if missing
    if not packages_ok:
        print("\n🔧 Would you like to install missing packages? (y/n): ", end="")
        response = input().lower().strip()
        if response in ['y', 'yes']:
            install_packages()
            download_nltk_data()
    
    # Final instructions
    print("\n" + "=" * 50)
    if all([python_ok, packages_ok, data_ok, notebook_ok]):
        print("🎉 Everything is ready!")
        print("\nNext steps:")
        print("1. Run: jupyter notebook jigsaw_rules_classification_starter.ipynb")
        print("2. Execute all cells in the notebook")
        print("3. Check the generated submission.csv file")
    else:
        print("⚠ Some issues need to be resolved before starting")
        print("\nPlease fix the issues above and run this script again")
    
    print("\nGood luck with the competition! 🚀")

if __name__ == "__main__":
    main() 