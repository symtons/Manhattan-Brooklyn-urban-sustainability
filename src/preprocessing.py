"""
Preprocessing Script - Align and prepare satellite data
"""

import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR

class DataPreprocessor:
    """
    Handles preprocessing of satellite imagery
    """
    
    def __init__(self):
        """Initialize preprocessor"""
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        print("✅ Preprocessor initialized")
    
    def align_rasters(self):
        """
        Align all rasters to same grid and resolution
        Uses Landsat merged (30m) as reference
        """
        print("\n" + "="*60)
        print("ALIGNING RASTERS TO 30M GRID")
        print("="*60)
        
        # Reference: Landsat merged (30m)
        reference_path = RAW_DATA_DIR / 'landsat' / 'landsat_merged.tif'
        
        with rasterio.open(reference_path) as ref:
            ref_profile = ref.profile.copy()
            ref_transform = ref.transform
            ref_crs = ref.crs
            ref_width = ref.width
            ref_height = ref.height
            
            print(f"\nReference (Landsat Merged):")
            print(f"  Bands: {ref.count}")
            print(f"  Resolution: 30m")
            print(f"  Dimensions: {ref_width} x {ref_height}")
            print(f"  CRS: {ref_crs}")
        
        # Copy Landsat merged as main data source
        print(f"\nCopying Landsat merged...")
        import shutil
        shutil.copy(reference_path, PROCESSED_DATA_DIR / 'landsat_aligned.tif')
        print(f"✅ Landsat copied (5 bands: Blue, Green, Red, NIR, NDVI)")
        
        # Align LST (thermal)
        print(f"\nAligning Landsat Thermal (LST)...")
        thermal_path = RAW_DATA_DIR / 'landsat' / 'landsat9_thermal.tif'
        output_path = PROCESSED_DATA_DIR / 'lst_aligned.tif'
        
        with rasterio.open(thermal_path) as src:
            out_profile = ref_profile.copy()
            out_profile.update({
                'count': 1,
                'dtype': 'float32'
            })
            
            with rasterio.open(output_path, 'w', **out_profile) as dst:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=rasterio.band(dst, 1),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=Resampling.bilinear
                )
        
        print(f"✅ LST aligned")
        
        # Align WorldCover
        print(f"\nAligning WorldCover...")
        worldcover_path = RAW_DATA_DIR / 'landcover' / 'worldcover.tif'
        output_path = PROCESSED_DATA_DIR / 'worldcover_aligned.tif'
        
        with rasterio.open(worldcover_path) as src:
            out_profile = ref_profile.copy()
            out_profile.update({
                'count': 1,
                'dtype': 'uint8'
            })
            
            with rasterio.open(output_path, 'w', **out_profile) as dst:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=rasterio.band(dst, 1),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=Resampling.nearest  # Nearest for categorical
                )
        
        print(f"✅ WorldCover aligned")
    
    def generate_statistics(self):
        """Generate summary statistics"""
        print("\n" + "="*60)
        print("GENERATING STATISTICS")
        print("="*60)
        
        files = {
            'Landsat (5 bands)': PROCESSED_DATA_DIR / 'landsat_aligned.tif',
            'LST (Thermal)': PROCESSED_DATA_DIR / 'lst_aligned.tif',
            'WorldCover': PROCESSED_DATA_DIR / 'worldcover_aligned.tif'
        }
        
        for name, path in files.items():
            if path.exists():
                with rasterio.open(path) as src:
                    print(f"\n{name}:")
                    print(f"  Bands: {src.count}")
                    print(f"  Dimensions: {src.width} x {src.height}")
                    print(f"  Resolution: {src.res[0]:.1f}m")
                    
                    # Read first band for stats
                    data = src.read(1)
                    valid = data[(data != src.nodata) & (~np.isnan(data))] if src.nodata else data[~np.isnan(data)]
                    
                    if len(valid) > 0:
                        print(f"  Min: {valid.min():.3f}")
                        print(f"  Max: {valid.max():.3f}")
                        print(f"  Mean: {valid.mean():.3f}")
    
    def run_preprocessing(self):
        """Execute full preprocessing workflow"""
        print("\n" + "="*60)
        print("NYC URBAN SUSTAINABILITY - PREPROCESSING")
        print("="*60)
        
        self.align_rasters()
        self.generate_statistics()
        
        print("\n" + "="*60)
        print("✅ PREPROCESSING COMPLETE!")
        print("="*60)
        print(f"\nProcessed files:")
        print(f"  ✅ landsat_aligned.tif (5 bands)")
        print(f"  ✅ lst_aligned.tif (thermal)")
        print(f"  ✅ worldcover_aligned.tif (labels)")
        print(f"\nSaved to: {PROCESSED_DATA_DIR}")
        print("\n🎉 Ready for tile generation!")

def main():
    """Main function"""
    preprocessor = DataPreprocessor()
    preprocessor.run_preprocessing()

if __name__ == "__main__":
    main()