"""
Mask analysis to only Manhattan and Brooklyn using official boundaries
"""

import numpy as np
from pathlib import Path
import sys
import rasterio
from rasterio.mask import mask
from rasterio.features import geometry_mask
import geopandas as gpd
from shapely.geometry import box, mapping
from shapely.ops import unary_union
import requests
import json

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import OUTPUTS_DIR, PROCESSED_DATA_DIR

def get_nyc_borough_boundaries():
    """
    Download NYC borough boundaries from NYC Open Data
    """
    print("📥 Downloading NYC borough boundaries...")
    
    # NYC Open Data - Borough Boundaries
    url = "https://data.cityofnewyork.us/resource/7t3b-ywvw.geojson"
    
    try:
        response = requests.get(url)
        geojson_data = response.json()
        
        # Convert to GeoDataFrame
        gdf = gpd.GeoDataFrame.from_features(geojson_data['features'])
        
        # Filter to Manhattan and Brooklyn only
        manhattan_brooklyn = gdf[gdf['boro_name'].isin(['Manhattan', 'Brooklyn'])]
        
        print(f"✅ Downloaded boundaries for: {list(manhattan_brooklyn['boro_name'].values)}")
        
        return manhattan_brooklyn
        
    except Exception as e:
        print(f"❌ Error downloading from NYC Open Data: {e}")
        print("📍 Creating manual boundaries as fallback...")
        return create_manual_boundaries()

def create_manual_boundaries():
    """
    Create approximate Manhattan and Brooklyn boundaries manually
    Uses simple rectangles to avoid topology errors
    """
    # Manhattan bounding box (simplified rectangle)
    manhattan = box(
        -74.020,  # min longitude (west)
        40.700,   # min latitude (south)
        -73.910,  # max longitude (east)
        40.882    # max latitude (north)
    )
    
    # Brooklyn bounding box (simplified rectangle)
    brooklyn = box(
        -74.042,  # min longitude (west)
        40.573,   # min latitude (south)
        -73.833,  # max longitude (east)
        40.739    # max latitude (north)
    )
    
    gdf = gpd.GeoDataFrame(
        {'boro_name': ['Manhattan', 'Brooklyn'], 'geometry': [manhattan, brooklyn]},
        crs='EPSG:4326'
    )
    
    print("✅ Created manual borough boundaries (rectangular approximations)")
    return gdf

def mask_raster_to_boroughs(input_path, output_path, borough_boundaries):
    """
    Mask a raster to only show Manhattan and Brooklyn
    """
    print(f"\n🎭 Masking {input_path.name}...")
    
    with rasterio.open(input_path) as src:
        # Get raster metadata
        profile = src.profile.copy()
        
        # Reproject borough boundaries to match raster CRS if needed
        if borough_boundaries.crs != src.crs:
            borough_boundaries = borough_boundaries.to_crs(src.crs)
        
        # Combine Manhattan and Brooklyn into single geometry
        combined_geometry = unary_union(list(borough_boundaries.geometry))
        
        # Create mask
        out_image, out_transform = mask(
            src, 
            [combined_geometry], 
            crop=False,  # Don't crop, just mask
            filled=True,
            nodata=0
        )
        
        # Update profile
        profile.update({
            'dtype': out_image.dtype,
            'nodata': 0,
            'transform': out_transform
        })
        
        # Write masked raster
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(out_image)
        
        # Calculate statistics
        total_pixels = out_image[0].size
        masked_pixels = np.sum(out_image[0] == 0)
        valid_pixels = total_pixels - masked_pixels
        
        print(f"   Total pixels: {total_pixels:,}")
        print(f"   Valid (in boroughs): {valid_pixels:,} ({valid_pixels/total_pixels*100:.1f}%)")
        print(f"   Masked (outside): {masked_pixels:,} ({masked_pixels/total_pixels*100:.1f}%)")
        print(f"✅ Saved: {output_path.name}")

def main():
    """Main function to mask all analysis outputs"""
    
    print("="*60)
    print("MASKING TO MANHATTAN & BROOKLYN ONLY")
    print("="*60)
    
    # Get borough boundaries
    borough_boundaries = get_nyc_borough_boundaries()
    
    # Save boundaries for reference
    boundary_path = OUTPUTS_DIR / 'maps' / 'borough_boundaries.geojson'
    boundary_path.parent.mkdir(parents=True, exist_ok=True)
    borough_boundaries.to_file(boundary_path, driver='GeoJSON')
    print(f"\n💾 Saved boundaries: {boundary_path}")
    
    # Files to mask
    files_to_mask = [
        ('land_cover_prediction.tif', 'land_cover_prediction_masked.tif'),
        ('priority_zones.tif', 'priority_zones_masked.tif'),
        ('carbon_sequestration.tif', 'carbon_sequestration_masked.tif'),
    ]
    
    print("\n" + "="*60)
    print("MASKING RASTER FILES")
    print("="*60)
    
    for input_name, output_name in files_to_mask:
        input_path = OUTPUTS_DIR / 'maps' / input_name
        output_path = OUTPUTS_DIR / 'maps' / output_name
        
        if input_path.exists():
            mask_raster_to_boroughs(input_path, output_path, borough_boundaries)
        else:
            print(f"⚠️  Skipped (not found): {input_name}")
    
    # Also mask processed data
    print("\n" + "="*60)
    print("MASKING PROCESSED DATA")
    print("="*60)
    
    processed_files = [
        ('landsat_aligned.tif', 'landsat_aligned_masked.tif'),
        ('lst_aligned.tif', 'lst_aligned_masked.tif'),
        ('worldcover_aligned.tif', 'worldcover_aligned_masked.tif'),
    ]
    
    for input_name, output_name in processed_files:
        input_path = PROCESSED_DATA_DIR / input_name
        output_path = PROCESSED_DATA_DIR / output_name
        
        if input_path.exists():
            mask_raster_to_boroughs(input_path, output_path, borough_boundaries)
        else:
            print(f"⚠️  Skipped (not found): {input_name}")
    
    print("\n" + "="*60)
    print("✅ MASKING COMPLETE!")
    print("="*60)
    print("\n📋 Next steps:")
    print("   1. Use *_masked.tif files for analysis")
    print("   2. Regenerate priority zones with masked data")
    print("   3. Recreate interactive map")
    print("\n💡 To use masked files by default, update your scripts to use:")
    print("   - land_cover_prediction_masked.tif")
    print("   - priority_zones_masked.tif")
    print("   - carbon_sequestration_masked.tif")

if __name__ == "__main__":
    main()