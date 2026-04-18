"""Extract RAR files using PowerShell's Expand-Archive or 7-Zip fallback."""
import subprocess
import sys
import os
from pathlib import Path

data_dir = Path("data/raw/ifepi")
rar_files = list(data_dir.glob("*.rar"))

if not rar_files:
    print("No RAR files found in", data_dir)
    sys.exit(1)

print(f"Found {len(rar_files)} RAR files to extract")

# Try using Python's patoolib
try:
    import patoolib
    for rar_file in rar_files:
        print(f"Extracting {rar_file.name}...")
        patoolib.extract_archive(str(rar_file), outdir=str(data_dir))
    print("Done!")
    sys.exit(0)
except ImportError:
    pass

# Try tar (some builds support rar)
# Try 7-Zip
seven_zip_paths = [
    r"C:\Program Files\7-Zip\7z.exe",
    r"C:\Program Files (x86)\7-Zip\7z.exe",
]

seven_zip = None
for path in seven_zip_paths:
    if os.path.exists(path):
        seven_zip = path
        break

if seven_zip:
    for rar_file in rar_files:
        print(f"Extracting {rar_file.name} with 7-Zip...")
        subprocess.run([seven_zip, "x", str(rar_file), f"-o{data_dir}", "-y"], check=True)
    print("Done!")
else:
    print("ERROR: No RAR extraction tool found!")
    print("Please install one of:")
    print("  1. 7-Zip: https://www.7-zip.org/download.html")
    print("  2. pip install patool")
    print("")
    print("Or manually extract these files:")
    for f in rar_files:
        print(f"  {f}")
    print(f"\nExtract them to: {data_dir}")
