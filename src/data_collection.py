"""
Data Collection Script - Downloads satellite data from Google Earth Engine
"""

import ee
import geemap
from pathlib import Path
import sys
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import (
    RAW_DATA_DIR, STUDY_AREA, SENTINEL2_PARAMS, 
    LANDSAT9_PARAMS, WORLDCOVER_PARAMS
)

class NYCDataCollector:
    """
    Handles downloading satellite data from Google Earth Engine
    """
    
    def __init__(self):
        """Initialize Earth Engine and setup directories"""
        try:
            # REPLACE 'YOUR-PROJECT-ID' WITH YOUR ACTUAL PROJECT ID
            ee.Initialize(project='pivotal-equinox-445505-b3')
            print("✅ Earth Engine initialized")
        except Exception as e:
            print(f"❌ Earth Engine initialization failed: {e}")
            print("Please update the project ID in src/data_collection.py line 28")
            sys.exit(1)
        
        self.setup_directories()
    
    def setup_directories(self):
        """Create output directories"""
        dirs = [
            RAW_DATA_DIR / 'landsat',
            RAW_DATA_DIR / 'sentinel',
            RAW_DATA_DIR / 'landcover',
            RAW_DATA_DIR / 'boundaries'
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
    
    def get_study_area_geometry(self):
        """Create study area geometry"""
        bounds = STUDY_AREA['bounds']
        return ee.Geometry.Rectangle([
            bounds['west'], bounds['south'],
            bounds['east'], bounds['north']
        ])
    
    def download_sentinel2(self):
        """Download Sentinel-2 imagery for NDVI calculation"""
        print("\n" + "="*60)
        print("DOWNLOADING SENTINEL-2 (for NDVI)")
        print("="*60)
        
        try:
            roi = self.get_study_area_geometry()
            
            # Load Sentinel-2 collection
            s2 = (ee.ImageCollection(SENTINEL2_PARAMS['collection'])
                  .filterBounds(roi)
                  .filterDate(*SENTINEL2_PARAMS['date_range'])
                  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 
                                      SENTINEL2_PARAMS['cloud_threshold'])))
            
            # Create median composite
            composite = s2.median().clip(roi)
            
            # Select bands
            bands = SENTINEL2_PARAMS['bands']
            export_image = composite.select(bands)
            
            # Calculate NDVI
            nir = composite.select('B8')
            red = composite.select('B4')
            ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')
            export_image = export_image.addBands(ndvi)
            
            # Export
            output_path = RAW_DATA_DIR / 'sentinel' / 'sentinel2_composite.tif'
            
            print(f"📥 Downloading Sentinel-2...")
            print(f"   Resolution: 10m")
            print(f"   Bands: {bands} + NDVI")
            print(f"   This may take 3-5 minutes...")
            
            geemap.ee_export_image(
                export_image,
                filename=str(output_path),
                scale=10,
                region=roi,
                file_per_band=False
            )
            
            print(f"✅ Sentinel-2 downloaded")
            print(f"   Saved to: {output_path}")
            
            return export_image
            
        except Exception as e:
            print(f"❌ Failed to download Sentinel-2: {e}")
            return None
    
    def download_landsat9_thermal(self):
        """Download Landsat 9 thermal band for LST"""
        print("\n" + "="*60)
        print("DOWNLOADING LANDSAT 9 THERMAL (for LST)")
        print("="*60)
        
        try:
            roi = self.get_study_area_geometry()
            
            # Load Landsat 9
            l9 = (ee.ImageCollection(LANDSAT9_PARAMS['collection'])
                  .filterBounds(roi)
                  .filterDate('2024-06-01', '2024-08-31')
                  .filter(ee.Filter.lt('CLOUD_COVER', 20)))
            
            # Create median composite
            composite = l9.median().clip(roi)
            
            # Get thermal band
            thermal = composite.select('ST_B10')
            
            # Convert to Celsius
            thermal_celsius = thermal.multiply(0.00341802).add(149.0).subtract(273.15)
            thermal_celsius = thermal_celsius.rename('LST')
            
            # Export
            output_path = RAW_DATA_DIR / 'landsat' / 'landsat9_thermal.tif'
            
            print(f"📥 Downloading Landsat 9 thermal...")
            print(f"   Resolution: 30m")
            print(f"   This may take 2-3 minutes...")
            
            geemap.ee_export_image(
                thermal_celsius,
                filename=str(output_path),
                scale=30,
                region=roi,
                file_per_band=False
            )
            
            print(f"✅ Landsat 9 thermal downloaded")
            print(f"   Saved to: {output_path}")
            
            return thermal_celsius
            
        except Exception as e:
            print(f"❌ Failed to download Landsat 9: {e}")
            return None
    
    def download_worldcover(self):
        """Download ESA WorldCover for comparison"""
        print("\n" + "="*60)
        print("DOWNLOADING ESA WORLDCOVER (for comparison)")
        print("="*60)
        
        try:
            roi = self.get_study_area_geometry()
            
            # Load WorldCover
            worldcover = ee.ImageCollection(WORLDCOVER_PARAMS['collection']).first()
            worldcover = worldcover.clip(roi)
            
            # Export
            output_path = RAW_DATA_DIR / 'landcover' / 'worldcover.tif'
            
            print(f"📥 Downloading ESA WorldCover...")
            print(f"   Resolution: 10m")
            print(f"   This may take 2-3 minutes...")
            
            geemap.ee_export_image(
                worldcover,
                filename=str(output_path),
                scale=10,
                region=roi,
                file_per_band=False
            )
            
            print(f"✅ WorldCover downloaded")
            print(f"   Saved to: {output_path}")
            
            return worldcover
            
        except Exception as e:
            print(f"❌ Failed to download WorldCover: {e}")
            return None
    
    def run_full_download(self):
        """Execute complete data download workflow"""
        print("\n" + "="*60)
        print("NYC URBAN SUSTAINABILITY - DATA COLLECTION")
        print("Manhattan & Brooklyn")
        print("="*60)
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Download all datasets
        sentinel2 = self.download_sentinel2()
        landsat9 = self.download_landsat9_thermal()
        worldcover = self.download_worldcover()
        
        # Summary
        print("\n" + "="*60)
        print("DOWNLOAD SUMMARY")
        print("="*60)
        print(f"✅ Sentinel-2: {'Success' if sentinel2 else 'Failed'}")
        print(f"✅ Landsat 9: {'Success' if landsat9 else 'Failed'}")
        print(f"✅ WorldCover: {'Success' if worldcover else 'Failed'}")
        print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*60)

def main():
    """Main function"""
    collector = NYCDataCollector()
    collector.run_full_download()

if __name__ == "__main__":
    main()