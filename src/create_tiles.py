"""
Create training tiles from processed rasters
"""

import rasterio
from rasterio.windows import Window
import numpy as np
from pathlib import Path
import sys
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import PROCESSED_DATA_DIR, TILES_DIR, TILE_CONFIG

class TileGenerator:
    """
    Generate training tiles from processed rasters
    """
    
    def __init__(self):
        """Initialize tile generator"""
        self.tile_size = TILE_CONFIG['size']
        self.overlap = TILE_CONFIG['overlap']
        self.min_valid = TILE_CONFIG['min_valid_pixels']
        
        # Setup directories
        self.images_dir = TILES_DIR / 'images'
        self.masks_dir = TILES_DIR / 'masks'
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"✅ Tile generator initialized")
        print(f"   Tile size: {self.tile_size}x{self.tile_size}")
        print(f"   Overlap: {self.overlap} pixels ({self.overlap/self.tile_size*100:.0f}%)")
    
    def reclassify_worldcover(self, worldcover_data):
        """
        Reclassify WorldCover 11 classes into 4 simplified classes
        
        WorldCover → Our classes:
        10,20,30 (vegetation) → 0
        80,90,95 (water) → 1
        50 (built_up) → 2
        40,60,70,100 (bare/open) → 3
        """
        output = np.zeros_like(worldcover_data, dtype=np.uint8)
        
        # Vegetation (0)
        output[np.isin(worldcover_data, [10, 20, 30])] = 0
        
        # Water (1)
        output[np.isin(worldcover_data, [80, 90, 95])] = 1
        
        # Built-up (2)
        output[worldcover_data == 50] = 2
        
        # Bare/Open (3)
        output[np.isin(worldcover_data, [40, 60, 70, 100])] = 3
        
        return output
    
    def is_valid_tile(self, tile_data):
        """Check if tile has enough valid pixels"""
        if tile_data.ndim > 2:
            # For multi-band, check first band
            tile_data = tile_data[0]
        
        valid_pixels = np.sum(~np.isnan(tile_data))
        total_pixels = tile_data.size
        valid_ratio = valid_pixels / total_pixels
        
        return valid_ratio >= self.min_valid
    
    def create_tiles(self):
        """Create tiles from processed rasters"""
        print("\n" + "="*60)
        print("CREATING TRAINING TILES")
        print("="*60)
        
        # Load rasters
        landsat_path = PROCESSED_DATA_DIR / 'landsat_aligned.tif'
        worldcover_path = PROCESSED_DATA_DIR / 'worldcover_aligned.tif'
        
        print(f"\nLoading rasters...")
        print(f"  Landsat: {landsat_path}")
        print(f"  WorldCover: {worldcover_path}")
        
        landsat_src = rasterio.open(landsat_path)
        worldcover_src = rasterio.open(worldcover_path)
        
        height, width = landsat_src.shape
        print(f"\nImage dimensions: {width} x {height}")
        
        # Calculate number of tiles
        stride = self.tile_size - self.overlap
        n_rows = (height - self.tile_size) // stride + 1
        n_cols = (width - self.tile_size) // stride + 1
        total_tiles = n_rows * n_cols
        
        print(f"\nTile configuration:")
        print(f"  Stride: {stride} pixels")
        print(f"  Expected tiles: ~{total_tiles}")
        
        # Generate tiles
        print(f"\nGenerating tiles...")
        valid_tiles = 0
        tile_count = 0
        
        pbar = tqdm(total=total_tiles, desc="Creating tiles")
        
        for i in range(n_rows):
            for j in range(n_cols):
                row_start = i * stride
                col_start = j * stride
                
                # Ensure we don't go out of bounds
                if row_start + self.tile_size > height:
                    row_start = height - self.tile_size
                if col_start + self.tile_size > width:
                    col_start = width - self.tile_size
                
                window = Window(col_start, row_start, self.tile_size, self.tile_size)
                
                try:
                    # Read Landsat tile (5 bands)
                    landsat_tile = landsat_src.read(window=window)  # Shape: (5, 512, 512)
                    
                    # Check validity
                    if not self.is_valid_tile(landsat_tile):
                        tile_count += 1
                        pbar.update(1)
                        continue
                    
                    # Read WorldCover tile
                    worldcover_tile = worldcover_src.read(1, window=window)
                    
                    # Reclassify to 4 classes
                    mask_tile = self.reclassify_worldcover(worldcover_tile)
                    
                    # Save tiles
                    tile_name = f"tile_{i:04d}_{j:04d}.npy"
                    
                    np.save(self.images_dir / tile_name, landsat_tile.astype(np.float32))
                    np.save(self.masks_dir / tile_name, mask_tile.astype(np.uint8))
                    
                    valid_tiles += 1
                    
                except Exception as e:
                    print(f"\n  ⚠️ Error processing tile ({i}, {j}): {e}")
                
                tile_count += 1
                pbar.update(1)
        
        pbar.close()
        
        # Close rasters
        landsat_src.close()
        worldcover_src.close()
        
        print(f"\n✅ Tile generation complete!")
        print(f"   Total tiles processed: {tile_count}")
        print(f"   Valid tiles saved: {valid_tiles}")
        print(f"   Images: {self.images_dir}")
        print(f"   Masks: {self.masks_dir}")
        
        if valid_tiles >= 50:
            print(f"\n✅ Excellent! {valid_tiles} tiles for training")
        elif valid_tiles >= 20:
            print(f"\n⚠️  {valid_tiles} tiles - moderate dataset")
        else:
            print(f"\n⚠️  Only {valid_tiles} tiles - may need more data")
        
        return valid_tiles

def main():
    """Main function"""
    generator = TileGenerator()
    n_tiles = generator.create_tiles()
    
    print("\n" + "="*60)
    print("🎉 READY FOR MODEL TRAINING!")
    print("="*60)

if __name__ == "__main__":
    main()