"""
Download Landsat for all 5 NYC boroughs, then merge
"""

import ee
import geemap
from pathlib import Path
import sys
import rasterio
from rasterio.merge import merge

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import RAW_DATA_DIR

# Initialize
ee.Initialize(project='pivotal-equinox-445505-b3')

print("="*60)
print("DOWNLOADING LANDSAT - ALL 5 NYC BOROUGHS")
print("="*60)

# Define ALL 5 borough bounds
boroughs = {
    'manhattan': {
        'north': 40.8820,
        'south': 40.6990,
        'east': -73.9070,
        'west': -74.0479
    },
    'brooklyn': {
        'north': 40.7395,
        'south': 40.5731,
        'east': -73.7004,
        'west': -74.0421
    },
    'queens': {
        'north': 40.8007,
        'south': 40.5408,
        'east': -73.7004,
        'west': -73.9620
    },
    'bronx': {
        'north': 40.9176,
        'south': 40.7855,
        'east': -73.7648,
        'west': -73.9336
    },
    'staten_island': {
        'north': 40.6509,
        'south': 40.4774,
        'east': -74.0345,
        'west': -74.2591
    }
}

def download_borough(name, bounds):
    """Download Landsat for one borough"""
    print(f"\n📥 Downloading {name.replace('_', ' ').title()}...")
    
    roi = ee.Geometry.Rectangle([
        bounds['west'], bounds['south'],
        bounds['east'], bounds['north']
    ])
    
    # Load Landsat 9
    l9 = (ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
          .filterBounds(roi)
          .filterDate('2024-06-01', '2024-08-31')
          .filter(ee.Filter.lt('CLOUD_COVER', 20)))
    
    # Apply scale factors
    def apply_scale_factors(image):
        optical_bands = image.select('SR_B.*').multiply(0.0000275).add(-0.2)
        return optical_bands
    
    l9_scaled = l9.map(apply_scale_factors)
    composite = l9_scaled.median()
    
    # Select bands: Blue, Green, Red, NIR
    bands = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5']
    export_image = composite.select(bands)
    
    # Calculate NDVI
    nir = composite.select('SR_B5')
    red = composite.select('SR_B4')
    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')
    export_image = export_image.addBands(ndvi)
    
    # Export
    output_path = RAW_DATA_DIR / 'landsat' / f'{name}_landsat.tif'
    
    geemap.ee_export_image(
        export_image,
        filename=str(output_path),
        scale=30,
        region=roi,
        file_per_band=False
    )
    
    print(f"✅ {name.replace('_', ' ').title()} downloaded")
    return output_path

# Download all 5 boroughs
print(f"\n🗽 Downloading all 5 NYC boroughs...")
print(f"   This will take ~10-15 minutes\n")

paths = []
for name, bounds in boroughs.items():
    path = download_borough(name, bounds)
    paths.append(path)

# Merge all boroughs
print(f"\n🔗 Merging all 5 boroughs...")

sources = [rasterio.open(p) for p in paths]
mosaic, out_trans = merge(sources)

# Update metadata
out_meta = sources[0].meta.copy()
out_meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": out_trans,
    "compress": "lzw"
})

# Save merged file
merged_path = RAW_DATA_DIR / 'landsat' / 'landsat_merged_5boroughs.tif'
with rasterio.open(merged_path, "w", **out_meta) as dest:
    dest.write(mosaic)

# Close all sources
for src in sources:
    src.close()

print(f"✅ Merged file saved: {merged_path}")

print("\n" + "="*60)
print("✅ ALL 5 BOROUGHS DOWNLOADED!")
print("="*60)
print(f"\nFinal file:")
print(f"  {merged_path}")
print(f"  Bands: Blue, Green, Red, NIR, NDVI (5 total)")
print(f"  Area: All 5 NYC boroughs")