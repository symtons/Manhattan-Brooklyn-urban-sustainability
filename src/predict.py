"""
Generate predictions using trained model
"""

import torch
import numpy as np
from pathlib import Path
import sys
from tqdm import tqdm
import rasterio
from rasterio.windows import Window

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import PROCESSED_DATA_DIR, OUTPUTS_DIR, MODELS_DIR, LANDCOVER_CLASSES
import segmentation_models_pytorch as smp

def load_model():
    """Load trained model"""
    print("Loading trained model...")
    
    model = smp.Unet(
        encoder_name='resnet18',
        encoder_weights=None,
        in_channels=5,
        classes=4,
        activation=None
    )
    
    checkpoint = torch.load(MODELS_DIR / 'best_model.pth', map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded (epoch {checkpoint['epoch']}, val_acc: {checkpoint['val_acc']:.2f}%)")
    
    return model

def predict_full_image():
    """Generate predictions for full study area"""
    
    print("\n" + "="*60)
    print("GENERATING LAND COVER PREDICTIONS")
    print("="*60)
    
    device = torch.device('cpu')
    model = load_model()
    model = model.to(device)
    
    # Load input raster
    landsat_path = PROCESSED_DATA_DIR / 'landsat_aligned.tif'
    
    print(f"\nLoading raster: {landsat_path}")
    
    with rasterio.open(landsat_path) as src:
        height, width = src.shape
        profile = src.profile.copy()
        
        print(f"Image size: {width} x {height}")
        
        # Create output array
        prediction = np.zeros((height, width), dtype=np.uint8)
        
        # Predict in tiles
        tile_size = 256
        print(f"\nPredicting in {tile_size}x{tile_size} tiles...")
        
        n_rows = (height - tile_size) // tile_size + 1
        n_cols = (width - tile_size) // tile_size + 1
        total = n_rows * n_cols
        
        pbar = tqdm(total=total, desc="Predicting")
        
        for i in range(n_rows):
            for j in range(n_cols):
                row_start = i * tile_size
                col_start = j * tile_size
                
                # Ensure we don't go out of bounds
                if row_start + tile_size > height:
                    row_start = height - tile_size
                if col_start + tile_size > width:
                    col_start = width - tile_size
                
                window = Window(col_start, row_start, tile_size, tile_size)
                
                # Read tile
                tile = src.read(window=window)  # (5, 256, 256)
                
                # Normalize
                tile_norm = np.zeros_like(tile, dtype=np.float32)
                for c in range(tile.shape[0]):
                    ch = tile[c]
                    if ch.std() > 0:
                        tile_norm[c] = (ch - ch.mean()) / (ch.std() + 1e-8)
                    else:
                        tile_norm[c] = ch
                
                # Predict
                with torch.no_grad():
                    tile_tensor = torch.from_numpy(tile_norm).float().unsqueeze(0).to(device)
                    output = model(tile_tensor)
                    pred = torch.argmax(output, dim=1).cpu().numpy()[0]
                
                # Store prediction
                prediction[row_start:row_start+tile_size, 
                          col_start:col_start+tile_size] = pred
                
                pbar.update(1)
        
        pbar.close()
    
    # Save prediction
    output_dir = OUTPUTS_DIR / 'maps'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'land_cover_prediction.tif'
    
    profile.update({
        'count': 1,
        'dtype': 'uint8',
        'compress': 'lzw'
    })
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(prediction, 1)
    
    print(f"\n✅ Prediction saved: {output_path}")
    
    # Calculate statistics
    print("\n" + "="*60)
    print("LAND COVER STATISTICS")
    print("="*60)
    
    total_pixels = prediction.size
    
    for class_id, class_name in LANDCOVER_CLASSES.items():
        count = np.sum(prediction == class_id)
        percentage = (count / total_pixels) * 100
        print(f"{class_name:12s}: {percentage:6.2f}% ({count:,} pixels)")
    
    print("="*60)
    
    return prediction

if __name__ == "__main__":
    predict_full_image()