"""
Carbon Sequestration Analysis using model predictions
"""

import numpy as np
from pathlib import Path
import sys
import rasterio
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import (
    PROCESSED_DATA_DIR, OUTPUTS_DIR, 
    CARBON_PARAMS, LANDCOVER_CLASSES
)

def calculate_carbon():
    """Calculate carbon sequestration from land cover and NDVI"""
    
    print("="*60)
    print("CARBON SEQUESTRATION ANALYSIS")
    print("="*60)
    
    # Load data
    print("\n📥 Loading data...")
    
    landcover_path = OUTPUTS_DIR / 'maps' / 'land_cover_prediction.tif'
    landsat_path = PROCESSED_DATA_DIR / 'landsat_aligned.tif'
    
    with rasterio.open(landcover_path) as src:
        landcover = src.read(1)
        profile = src.profile.copy()
        transform = src.transform
    
    with rasterio.open(landsat_path) as src:
        # Band 5 is NDVI
        ndvi = src.read(5)
    
    print("✅ Data loaded")
    
    # Get pixel area in hectares
    # Pixel size from transform (degrees)
    pixel_width = abs(transform.a)
    pixel_height = abs(transform.e)
    
    # Convert degrees to meters (approximate at NYC latitude ~40.7°)
    lat = 40.7
    meters_per_degree_lat = 111320
    meters_per_degree_lon = 111320 * np.cos(np.radians(lat))
    
    pixel_area_m2 = (pixel_width * meters_per_degree_lon) * (pixel_height * meters_per_degree_lat)
    pixel_area_ha = pixel_area_m2 / 10000  # Convert to hectares
    
    print(f"\n📐 Pixel area: {pixel_area_ha:.6f} hectares ({pixel_area_m2:.2f} m²)")
    
    # Calculate carbon sequestration
    print("\n🌳 Calculating carbon sequestration...")
    
    carbon_map = np.zeros_like(landcover, dtype=np.float32)
    
    # Get thresholds
    dense_thresh = CARBON_PARAMS['ndvi_thresholds']['dense']
    mod_thresh = CARBON_PARAMS['ndvi_thresholds']['moderate']
    sparse_thresh = CARBON_PARAMS['ndvi_thresholds']['sparse']
    
    # Vegetation pixels only
    veg_mask = (landcover == 0)
    
    # Dense vegetation
    dense_mask = veg_mask & (ndvi >= dense_thresh)
    carbon_map[dense_mask] = CARBON_PARAMS['rates']['dense_vegetation'] * pixel_area_ha
    
    # Moderate vegetation
    mod_mask = veg_mask & (ndvi >= mod_thresh) & (ndvi < dense_thresh)
    carbon_map[mod_mask] = CARBON_PARAMS['rates']['moderate_vegetation'] * pixel_area_ha
    
    # Sparse vegetation
    sparse_mask = veg_mask & (ndvi >= sparse_thresh) & (ndvi < mod_thresh)
    carbon_map[sparse_mask] = CARBON_PARAMS['rates']['sparse_vegetation'] * pixel_area_ha
    
    # Calculate totals
    total_carbon = carbon_map.sum()
    
    dense_carbon = carbon_map[dense_mask].sum()
    mod_carbon = carbon_map[mod_mask].sum()
    sparse_carbon = carbon_map[sparse_mask].sum()
    
    dense_area = dense_mask.sum() * pixel_area_ha
    mod_area = mod_mask.sum() * pixel_area_ha
    sparse_area = sparse_mask.sum() * pixel_area_ha
    total_veg_area = veg_mask.sum() * pixel_area_ha
    
    # Print results
    print("\n" + "="*60)
    print("CARBON SEQUESTRATION RESULTS")
    print("="*60)
    
    print(f"\n🌲 Dense Vegetation (NDVI ≥ {dense_thresh}):")
    print(f"   Area: {dense_area:.2f} ha")
    print(f"   Carbon: {dense_carbon:.2f} tons CO₂/year")
    
    print(f"\n🌳 Moderate Vegetation ({mod_thresh} ≤ NDVI < {dense_thresh}):")
    print(f"   Area: {mod_area:.2f} ha")
    print(f"   Carbon: {mod_carbon:.2f} tons CO₂/year")
    
    print(f"\n🌱 Sparse Vegetation ({sparse_thresh} ≤ NDVI < {mod_thresh}):")
    print(f"   Area: {sparse_area:.2f} ha")
    print(f"   Carbon: {sparse_carbon:.2f} tons CO₂/year")
    
    print(f"\n{'='*60}")
    print(f"📊 TOTAL CARBON SEQUESTRATION: {total_carbon:,.2f} tons CO₂/year")
    print(f"   Total vegetation area: {total_veg_area:.2f} ha")
    print(f"={'='*60}")
    
    # Save carbon map
    output_path = OUTPUTS_DIR / 'maps' / 'carbon_sequestration.tif'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    profile.update({
        'dtype': 'float32',
        'count': 1,
        'nodata': 0
    })
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(carbon_map, 1)
    
    print(f"\n✅ Carbon map saved: {output_path}")
    
    # Create summary statistics
    stats = {
        'Category': ['Dense Vegetation', 'Moderate Vegetation', 'Sparse Vegetation', 'TOTAL'],
        'Area (ha)': [dense_area, mod_area, sparse_area, total_veg_area],
        'Carbon (tCO₂/year)': [dense_carbon, mod_carbon, sparse_carbon, total_carbon],
        'Rate (tCO₂/ha/year)': [
            CARBON_PARAMS['rates']['dense_vegetation'],
            CARBON_PARAMS['rates']['moderate_vegetation'],
            CARBON_PARAMS['rates']['sparse_vegetation'],
            total_carbon / total_veg_area if total_veg_area > 0 else 0
        ]
    }
    
    df = pd.DataFrame(stats)
    
    # Save CSV
    csv_path = OUTPUTS_DIR / 'analysis' / 'carbon_summary.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    
    print(f"✅ Summary saved: {csv_path}")
    
    # Create visualizations
    print("\n📊 Creating visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Carbon by vegetation type
    ax = axes[0, 0]
    categories = ['Dense', 'Moderate', 'Sparse']
    carbon_values = [dense_carbon, mod_carbon, sparse_carbon]
    colors = ['darkgreen', 'forestgreen', 'lightgreen']
    
    ax.bar(categories, carbon_values, color=colors)
    ax.set_ylabel('Carbon Sequestration (tCO₂/year)', fontsize=12)
    ax.set_title('Carbon Sequestration by Vegetation Density', 
                 fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(carbon_values):
        ax.text(i, v, f'{v:.0f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Area distribution
    ax = axes[0, 1]
    area_values = [dense_area, mod_area, sparse_area]
    
    ax.bar(categories, area_values, color=colors)
    ax.set_ylabel('Area (hectares)', fontsize=12)
    ax.set_title('Vegetation Area by Density', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(area_values):
        ax.text(i, v, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Carbon rate comparison
    ax = axes[1, 0]
    rates = [
        CARBON_PARAMS['rates']['dense_vegetation'],
        CARBON_PARAMS['rates']['moderate_vegetation'],
        CARBON_PARAMS['rates']['sparse_vegetation']
    ]
    
    ax.bar(categories, rates, color=colors)
    ax.set_ylabel('Carbon Rate (tCO₂/ha/year)', fontsize=12)
    ax.set_title('Carbon Sequestration Rates by Vegetation Type', 
                 fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(rates):
        ax.text(i, v, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Pie chart of carbon contribution
    ax = axes[1, 1]
    
    ax.pie(carbon_values, labels=categories, autopct='%1.1f%%',
           colors=colors, startangle=90)
    ax.set_title('Carbon Sequestration Distribution', 
                 fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    fig_path = OUTPUTS_DIR / 'analysis' / 'carbon_analysis.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Visualization saved: {fig_path}")
    
    print("\n" + "="*60)
    print("✅ CARBON ANALYSIS COMPLETE!")
    print("="*60)
    
    return total_carbon, df

if __name__ == "__main__":
    calculate_carbon()