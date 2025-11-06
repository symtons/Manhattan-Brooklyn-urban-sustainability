"""
Identify priority zones for green infrastructure investment
"""

import numpy as np
from pathlib import Path
import sys
import rasterio
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import PROCESSED_DATA_DIR, OUTPUTS_DIR, HEAT_PARAMS

def identify_priority_zones():
    """
    Identify priority zones based on:
    1. High heat (LST)
    2. Low vegetation (NDVI)
    3. High built-up density
    """
    
    print("="*60)
    print("PRIORITY ZONES ANALYSIS")
    print("="*60)
    
    # Load data
    print("\n📥 Loading data...")
    
    landcover_path = OUTPUTS_DIR / 'maps' / 'land_cover_prediction.tif'
    landsat_path = PROCESSED_DATA_DIR / 'landsat_aligned.tif'
    lst_path = PROCESSED_DATA_DIR / 'lst_aligned.tif'
    
    with rasterio.open(landcover_path) as src:
        landcover = src.read(1)
        profile = src.profile.copy()
        transform = src.transform
    
    with rasterio.open(landsat_path) as src:
        ndvi = src.read(5)  # Band 5 is NDVI
    
    with rasterio.open(lst_path) as src:
        lst = src.read(1)  # Land Surface Temperature
    
    print("✅ Data loaded")
    
    # Calculate priority score (0-100)
    print("\n🎯 Calculating priority scores...")
    
    priority_score = np.zeros_like(landcover, dtype=np.float32)
    
    # Component 1: High Heat (30% weight)
    heat_score = np.zeros_like(lst, dtype=np.float32)
    heat_score[lst >= HEAT_PARAMS['lst_thresholds']['extreme_heat']] = 100
    heat_score[(lst >= HEAT_PARAMS['lst_thresholds']['high_heat']) & 
               (lst < HEAT_PARAMS['lst_thresholds']['extreme_heat'])] = 75
    heat_score[(lst >= HEAT_PARAMS['lst_thresholds']['moderate']) & 
               (lst < HEAT_PARAMS['lst_thresholds']['high_heat'])] = 50
    heat_score[lst < HEAT_PARAMS['lst_thresholds']['moderate']] = 25
    
    # Component 2: Low Vegetation (40% weight)
    veg_score = np.zeros_like(ndvi, dtype=np.float32)
    veg_score[ndvi < 0.1] = 100  # No vegetation
    veg_score[(ndvi >= 0.1) & (ndvi < 0.3)] = 75  # Sparse
    veg_score[(ndvi >= 0.3) & (ndvi < 0.6)] = 40  # Moderate
    veg_score[ndvi >= 0.6] = 10  # Dense (low priority)
    
    # Component 3: Built-up areas (30% weight)
    built_score = np.zeros_like(landcover, dtype=np.float32)
    built_score[landcover == 2] = 100  # Built-up
    built_score[landcover == 3] = 80   # Bare/Open
    built_score[landcover == 0] = 20   # Vegetation
    built_score[landcover == 1] = 0    # Water (not applicable)
    
    # Combined priority score
    priority_score = (0.30 * heat_score + 
                     0.40 * veg_score + 
                     0.30 * built_score)
    
    # Mask water bodies (not applicable for greening)
    priority_score[landcover == 1] = 0
    
    # Categorize priority levels
    priority_zones = np.zeros_like(priority_score, dtype=np.uint8)
    priority_zones[priority_score >= 80] = 4  # Critical
    priority_zones[(priority_score >= 60) & (priority_score < 80)] = 3  # High
    priority_zones[(priority_score >= 40) & (priority_score < 60)] = 2  # Moderate
    priority_zones[(priority_score >= 20) & (priority_score < 40)] = 1  # Low
    priority_zones[priority_score < 20] = 0  # Not priority
    
    # Calculate statistics
    print("\n" + "="*60)
    print("PRIORITY ZONES STATISTICS")
    print("="*60)
    
    total_pixels = (priority_zones > 0).sum()
    
    categories = {
        4: 'Critical Priority',
        3: 'High Priority',
        2: 'Moderate Priority',
        1: 'Low Priority',
        0: 'Not Priority'
    }
    
    # Get pixel area
    pixel_width = abs(transform.a)
    pixel_height = abs(transform.e)
    lat = 40.7
    meters_per_degree_lat = 111320
    meters_per_degree_lon = 111320 * np.cos(np.radians(lat))
    pixel_area_m2 = (pixel_width * meters_per_degree_lon) * (pixel_height * meters_per_degree_lat)
    pixel_area_ha = pixel_area_m2 / 10000
    
    stats_data = []
    
    for level in [4, 3, 2, 1, 0]:
        count = (priority_zones == level).sum()
        percentage = (count / priority_zones.size) * 100
        area_ha = count * pixel_area_ha
        
        print(f"\n{categories[level]}:")
        print(f"  Pixels: {count:,}")
        print(f"  Percentage: {percentage:.2f}%")
        print(f"  Area: {area_ha:.2f} ha")
        
        stats_data.append({
            'Priority Level': categories[level],
            'Level': level,
            'Pixels': count,
            'Percentage': percentage,
            'Area (ha)': area_ha
        })
    
    stats_df = pd.DataFrame(stats_data)
    
    # Save priority zones map
    print("\n💾 Saving priority zones map...")
    
    output_path = OUTPUTS_DIR / 'maps' / 'priority_zones.tif'
    
    profile.update({
        'dtype': 'uint8',
        'count': 1,
        'nodata': 255
    })
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(priority_zones, 1)
    
    print(f"✅ Priority zones map saved: {output_path}")
    
    # Save priority score map
    score_path = OUTPUTS_DIR / 'maps' / 'priority_score.tif'
    
    profile.update({'dtype': 'float32', 'nodata': -9999})
    
    with rasterio.open(score_path, 'w', **profile) as dst:
        dst.write(priority_score, 1)
    
    print(f"✅ Priority score map saved: {score_path}")
    
    # Save statistics
    csv_path = OUTPUTS_DIR / 'analysis' / 'priority_zones_summary.csv'
    stats_df.to_csv(csv_path, index=False)
    print(f"✅ Statistics saved: {csv_path}")
    
    # Create visualizations
    print("\n📊 Creating visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # 1. Priority Zones Map
    ax = axes[0, 0]
    
    colors = ['#E8F5E9', '#FFF59D', '#FFB74D', '#EF5350', '#B71C1C']
    cmap = plt.matplotlib.colors.ListedColormap(colors)
    
    im = ax.imshow(priority_zones, cmap=cmap, vmin=0, vmax=4)
    ax.set_title('Priority Zones for Green Infrastructure', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    # Custom colorbar
    cbar = plt.colorbar(im, ax=ax, ticks=[0, 1, 2, 3, 4])
    cbar.set_label('Priority Level', fontsize=12)
    cbar.ax.set_yticklabels(['Not Priority', 'Low', 'Moderate', 'High', 'Critical'])
    
    # 2. Priority Score Distribution
    ax = axes[0, 1]
    
    priority_flat = priority_score[priority_score > 0].flatten()
    ax.hist(priority_flat, bins=50, color='#1976D2', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Priority Score', fontsize=12)
    ax.set_ylabel('Pixel Count', fontsize=12)
    ax.set_title('Distribution of Priority Scores', fontsize=14, fontweight='bold')
    ax.axvline(x=80, color='red', linestyle='--', label='Critical Threshold (80)')
    ax.axvline(x=60, color='orange', linestyle='--', label='High Threshold (60)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 3. Area by Priority Level
    ax = axes[1, 0]
    
    priority_data = stats_df[stats_df['Level'] > 0]
    
    colors_bar = ['#FFF59D', '#FFB74D', '#EF5350', '#B71C1C']
    ax.bar(priority_data['Priority Level'], priority_data['Area (ha)'], 
           color=colors_bar, edgecolor='black')
    ax.set_ylabel('Area (hectares)', fontsize=12)
    ax.set_title('Area by Priority Level', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(axis='y', alpha=0.3)
    
    for i, row in priority_data.iterrows():
        ax.text(i-1, row['Area (ha)'], f"{row['Area (ha)']:.0f}", 
                ha='center', va='bottom', fontweight='bold')
    
    # 4. Pie Chart of Priority Distribution
    ax = axes[1, 1]
    
    priority_data_pie = stats_df[stats_df['Level'] > 0]
    
    ax.pie(priority_data_pie['Percentage'], 
           labels=priority_data_pie['Priority Level'],
           autopct='%1.1f%%',
           colors=colors_bar,
           startangle=90)
    ax.set_title('Priority Level Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    fig_path = OUTPUTS_DIR / 'analysis' / 'priority_zones_analysis.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Visualization saved: {fig_path}")
    
    # Generate recommendations
    print("\n" + "="*60)
    print("INTERVENTION RECOMMENDATIONS")
    print("="*60)
    
    critical_area = stats_df[stats_df['Level'] == 4]['Area (ha)'].values[0]
    high_area = stats_df[stats_df['Level'] == 3]['Area (ha)'].values[0]
    
    # Estimate interventions
    street_trees_needed = int(critical_area * 20)  # 20 trees per hectare
    green_roofs_area = critical_area * 0.1  # 10% of critical area
    pocket_parks = int(high_area / 0.65)  # One park per 0.65 ha
    
    # Calculate costs and benefits
    street_trees_cost = street_trees_needed * 900  # $900 per tree
    green_roofs_cost = green_roofs_area * 10000 * 100  # $100 per m²
    pocket_parks_cost = pocket_parks * 80000  # $80k per park
    
    street_trees_carbon = street_trees_needed * 0.6  # 0.6 tCO2/tree/year
    green_roofs_carbon = green_roofs_area * 10000 * 0.015  # 0.015 tCO2/m²/year
    pocket_parks_carbon = pocket_parks * 6.5  # 6.5 tCO2/park/year
    
    total_cost = street_trees_cost + green_roofs_cost + pocket_parks_cost
    total_carbon = street_trees_carbon + green_roofs_carbon + pocket_parks_carbon
    
    print(f"\n💡 Recommended Interventions for Critical & High Priority Zones:")
    print(f"\n1. 🌳 Street Trees")
    print(f"   Number: {street_trees_needed:,} trees")
    print(f"   Cost: ${street_trees_cost:,.0f}")
    print(f"   Carbon benefit: {street_trees_carbon:,.0f} tCO₂/year")
    
    print(f"\n2. 🏢 Green Roofs")
    print(f"   Area: {green_roofs_area:.2f} ha ({green_roofs_area * 10000:,.0f} m²)")
    print(f"   Cost: ${green_roofs_cost:,.0f}")
    print(f"   Carbon benefit: {green_roofs_carbon:,.0f} tCO₂/year")
    
    print(f"\n3. 🏞️ Pocket Parks")
    print(f"   Number: {pocket_parks} parks")
    print(f"   Cost: ${pocket_parks_cost:,.0f}")
    print(f"   Carbon benefit: {pocket_parks_carbon:,.0f} tCO₂/year")
    
    print(f"\n{'='*60}")
    print(f"💰 TOTAL INVESTMENT: ${total_cost:,.0f}")
    print(f"🌳 TOTAL CARBON BENEFIT: {total_carbon:,.0f} tCO₂/year")
    print(f"💵 COST PER TON CO₂: ${total_cost/total_carbon:,.2f}")
    print(f"{'='*60}")
    
    # Save recommendations
    recommendations = {
        'Intervention': ['Street Trees', 'Green Roofs', 'Pocket Parks', 'TOTAL'],
        'Quantity': [f'{street_trees_needed:,} trees', 
                    f'{green_roofs_area:.2f} ha', 
                    f'{pocket_parks} parks', '-'],
        'Cost (USD)': [street_trees_cost, green_roofs_cost, pocket_parks_cost, total_cost],
        'Carbon (tCO₂/year)': [street_trees_carbon, green_roofs_carbon, 
                               pocket_parks_carbon, total_carbon],
        'Cost per tCO₂': [street_trees_cost/street_trees_carbon if street_trees_carbon > 0 else 0,
                         green_roofs_cost/green_roofs_carbon if green_roofs_carbon > 0 else 0,
                         pocket_parks_cost/pocket_parks_carbon if pocket_parks_carbon > 0 else 0,
                         total_cost/total_carbon if total_carbon > 0 else 0]
    }
    
    rec_df = pd.DataFrame(recommendations)
    rec_path = OUTPUTS_DIR / 'analysis' / 'intervention_recommendations.csv'
    rec_df.to_csv(rec_path, index=False)
    
    print(f"\n✅ Recommendations saved: {rec_path}")
    
    print("\n" + "="*60)
    print("✅ PRIORITY ZONES ANALYSIS COMPLETE!")
    print("="*60)
    
    return priority_zones, stats_df, rec_df

if __name__ == "__main__":
    identify_priority_zones()