"""
Dataset Download Helper
Downloads IFEPI from Zenodo and Kaggle pain datasets.

Usage:
    python scripts/download_dataset.py --source ifepi
    python scripts/download_dataset.py --source kaggle
    python scripts/download_dataset.py --source all
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
import requests
from tqdm import tqdm


def download_file(url: str, dest_path: str, desc: str = "Downloading"):
    """Download a file with progress bar."""
    response = requests.get(url, stream=True)
    total = int(response.headers.get('content-length', 0))
    
    Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(dest_path, 'wb') as f, tqdm(
        desc=desc, total=total, unit='B', unit_scale=True
    ) as pbar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            pbar.update(len(chunk))
    
    print(f"  Saved: {dest_path}")


def download_ifepi(data_dir: str = "data/raw/ifepi"):
    """Download IFEPI dataset from Zenodo."""
    print("\n" + "=" * 50)
    print("Downloading IFEPI Dataset from Zenodo")
    print("=" * 50)
    
    base_url = "https://zenodo.org/records/14011791/files"
    files = {
        "No_Pain.rar": f"{base_url}/No_Pain.rar?download=1",
        "Mild.rar": f"{base_url}/Mild.rar?download=1",
        "Moderate.rar": f"{base_url}/Moderate.rar?download=1",
        "Severe.rar": f"{base_url}/Severe.rar?download=1",
    }
    
    output_dir = Path(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for filename, url in files.items():
        dest = output_dir / filename
        if dest.exists():
            print(f"  {filename} already exists, skipping.")
            continue
        download_file(url, str(dest), desc=f"  {filename}")
    
    # Extract RAR files
    print("\nExtracting RAR files...")
    try:
        import rarfile
        for rar_file in output_dir.glob("*.rar"):
            print(f"  Extracting {rar_file.name}...")
            with rarfile.RarFile(str(rar_file)) as rf:
                rf.extractall(str(output_dir))
        print("Extraction complete!")
    except ImportError:
        print("  Warning: 'rarfile' not installed. Install it with: pip install rarfile")
        print("  You also need 'unrar' tool installed on your system.")
        print("  Alternative: Manually extract the .rar files to:", output_dir)
    
    print(f"\nIFEPI dataset saved to: {output_dir}")


def download_kaggle(data_dir: str = "data/raw/kaggle_pain"):
    """Download pain detection dataset from Kaggle."""
    print("\n" + "=" * 50)
    print("Downloading Kaggle Pain Detection Dataset")
    print("=" * 50)
    
    output_dir = Path(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Check if kaggle CLI is configured
        from kaggle import api as kaggle_api
        
        dataset_name = "sammay594/pain-detection-face-expressions"
        print(f"  Downloading: {dataset_name}")
        
        subprocess.run([
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", dataset_name,
            "-p", str(output_dir),
            "--unzip"
        ], check=True)
        
        print(f"\nKaggle dataset saved to: {output_dir}")
        
    except (ImportError, FileNotFoundError):
        print("  Kaggle CLI not configured.")
        print("  To set up Kaggle:")
        print("  1. pip install kaggle")
        print("  2. Go to kaggle.com → Account → Create New API Token")
        print("  3. Place kaggle.json in ~/.kaggle/")
        print(f"  4. Run: kaggle datasets download -d sammay594/pain-detection-face-expressions -p {output_dir} --unzip")
        print("")
        print("  Or download manually from:")
        print("  https://www.kaggle.com/datasets/sammay594/pain-detection-face-expressions")
    except subprocess.CalledProcessError as e:
        print(f"  Kaggle download failed: {e}")
        print("  Try downloading manually from the Kaggle website.")


def main():
    parser = argparse.ArgumentParser(description="Download pain classification datasets")
    parser.add_argument("--source", default="all", choices=["ifepi", "kaggle", "all"],
                       help="Which dataset to download")
    parser.add_argument("--data-dir", default="data/raw", help="Base data directory")
    
    args = parser.parse_args()
    
    if args.source in ("ifepi", "all"):
        download_ifepi(os.path.join(args.data_dir, "ifepi"))
    
    if args.source in ("kaggle", "all"):
        download_kaggle(os.path.join(args.data_dir, "kaggle_pain"))
    
    print("\n" + "=" * 50)
    print("Download complete!")
    print("Next step: python training/dataset.py --raw-dir data/raw --processed-dir data/processed")
    print("=" * 50)


if __name__ == "__main__":
    main()
