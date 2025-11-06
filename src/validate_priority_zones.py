"""
Quick validation of priority zones
"""

import numpy as np
from pathlib import Path
import sys
import rasterio

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import OUTPUTS_DIR, PROCESSED_DATA_DIR

print("="*60)
print("VALIDATING PRIORITY ZONES")
print("="*60)

# Load data
priority_path = OUTPUTS_DIR / 'maps' / 'priority_zones.tif'
landcover_path = OUTPUTS_DIR / 'maps' / 'land_cover_prediction.tif'
landsat_path = PROCESSED_DATA_DIR / 'landsat_aligned.tif'
lst_path = PROCESSED_DATA_DIR / 'lst_aligned.tif'

with rasterio.open(priority_path) as src:
    priority = src.read(1)

with rasterio.open(landcover_path) as src:
    landcover = src.read(1)

with rasterio.open(landsat_path) as src:
    ndvi = src.read(5)

with rasterio.open(lst_path) as src:
    lst = src.read(1)

print("\n📊 PRIORITY ZONES DISTRIBUTION:")
print(f"Critical (4): {(priority == 4).sum():,} pixels ({(priority == 4).sum()/priority.size*100:.2f}%)")
print(f"High (3): {(priority == 3).sum():,} pixels ({(priority == 3).sum()/priority.size*100:.2f}%)")
print(f"Moderate (2): {(priority == 2).sum():,} pixels ({(priority == 2).sum()/priority.size*100:.2f}%)")
print(f"Low (1): {(priority == 1).sum():,} pixels ({(priority == 1).sum()/priority.size*100:.2f}%)")
print(f"Not Priority (0): {(priority == 0).sum():,} pixels ({(priority == 0).sum()/priority.size*100:.2f}%)")

print("\n🔍 SAMPLE CRITICAL ZONE ANALYSIS:")

# Get a critical zone pixel
critical_mask = priority == 4
if critical_mask.sum() > 0:
    critical_indices = np.argwhere(critical_mask)
    sample_idx = critical_indices[len(critical_indices)//2]  # Middle sample
    i, j = sample_idx
    
    print(f"\nSample Critical Zone at pixel ({i}, {j}):")
    print(f"  LST: {lst[i, j]:.2f}°C")
    print(f"  NDVI: {ndvi[i, j]:.3f}")
    print(f"  Land Cover: {landcover[i, j]} ", end='')
    
    lc_names = {0: 'Vegetation', 1: 'Water', 2: 'Built-up', 3: 'Bare/Open'}
    print(f"({lc_names.get(landcover[i, j], 'Unknown')})")
    
    print("\n✅ Critical zone criteria check:")
    print(f"  High heat (LST > 35°C)? {lst[i, j] >= 35} (actual: {lst[i, j]:.2f}°C)")
    print(f"  Low vegetation (NDVI < 0.3)? {ndvi[i, j] < 0.3} (actual: {ndvi[i, j]:.3f})")
    print(f"  Built-up area? {landcover[i, j] == 2} (actual: {lc_names.get(landcover[i, j])})")

print("\n🔍 COMPARISON: Critical vs Low Priority")

low_mask = priority == 1
if low_mask.sum() > 0:
    low_indices = np.argwhere(low_mask)
    sample_idx = low_indices[len(low_indices)//2]
    i, j = sample_idx
    
    print(f"\nSample Low Priority Zone at pixel ({i}, {j}):")
    print(f"  LST: {lst[i, j]:.2f}°C")
    print(f"  NDVI: {ndvi[i, j]:.3f}")
    print(f"  Land Cover: {landcover[i, j]} ({lc_names.get(landcover[i, j], 'Unknown')})")

print("\n" + "="*60)
print("VALIDATION COMPLETE")
print("="*60)

# Check if results make sense
critical_pct = (priority == 4).sum()/priority.size*100
if critical_pct > 50:
    print("\n⚠️  WARNING: Over 50% of area is critical priority - may be too aggressive")
elif critical_pct < 5:
    print("\n⚠️  WARNING: Less than 5% critical priority - may be too conservative")
else:
    print(f"\n✅ Critical priority zones ({critical_pct:.1f}%) seem reasonable")