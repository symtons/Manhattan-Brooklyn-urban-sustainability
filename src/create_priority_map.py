"""
Create interactive map of priority zones
"""

import numpy as np
from pathlib import Path
import sys
import rasterio
import folium
from folium import plugins
import branca.colormap as cm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import OUTPUTS_DIR

def create_interactive_map():
    """Create interactive Folium map with priority zones"""
    
    print("="*60)
    print("CREATING INTERACTIVE PRIORITY ZONES MAP")
    print("="*60)
    
    # Load priority zones
    priority_path = OUTPUTS_DIR / 'maps' / 'priority_zones.tif'
    
    if not priority_path.exists():
        print("❌ Priority zones map not found. Run priority_zones.py first.")
        return
    
    print("\n📥 Loading priority zones data...")
    
    with rasterio.open(priority_path) as src:
        priority_data = src.read(1)
        bounds = src.bounds
        transform = src.transform
        
        # Get corner coordinates
        south, north = bounds.bottom, bounds.top
        west, east = bounds.left, bounds.right
    
    print("✅ Data loaded")
    
    # Create base map centered on Manhattan/Brooklyn
    center_lat = (north + south) / 2
    center_lon = (east + west) / 2
    
    print(f"\n🗺️ Creating map centered at ({center_lat:.4f}, {center_lon:.4f})")
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles='OpenStreetMap',
        control_scale=True
    )
    
    # Add multiple basemap options
    folium.TileLayer('CartoDB positron', name='Light Map').add_to(m)
    folium.TileLayer('CartoDB dark_matter', name='Dark Map').add_to(m)
    
    # Create color map for priority zones
    colors = ['#E8F5E9', '#FFF59D', '#FFB74D', '#EF5350', '#B71C1C']
    colormap = cm.StepColormap(
        colors=colors,
        vmin=0,
        vmax=4,
        index=[0, 1, 2, 3, 4],
        caption='Priority Level'
    )
    
    # Downsample for performance (every 4th pixel)
    step = 4
    priority_sampled = priority_data[::step, ::step]
    
    print(f"📊 Downsampled to {priority_sampled.shape} for performance")
    
    # Create grid of coordinates
    height, width = priority_sampled.shape
    
    # Calculate coordinates for sampled grid
    lon_coords = np.linspace(west, east, width)
    lat_coords = np.linspace(north, south, height)
    
    # Create heatmap data
    heat_data = []
    
    print("\n🔥 Generating heatmap data...")
    
    for i in range(height):
        for j in range(width):
            priority_level = priority_sampled[i, j]
            
            # Only add non-zero priority zones
            if priority_level > 0:
                lat = lat_coords[i]
                lon = lon_coords[j]
                
                # Weight by priority level
                weight = priority_level / 4.0  # Normalize to 0-1
                
                heat_data.append([lat, lon, weight])
    
    print(f"✅ Generated {len(heat_data)} heatmap points")
    
    # Add heatmap layer
    if len(heat_data) > 0:
        plugins.HeatMap(
            heat_data,
            name='Priority Heatmap',
            min_opacity=0.3,
            max_opacity=0.8,
            radius=15,
            blur=20,
            gradient={
                0.0: '#E8F5E9',
                0.25: '#FFF59D',
                0.5: '#FFB74D',
                0.75: '#EF5350',
                1.0: '#B71C1C'
            }
        ).add_to(m)
    
    # Add marker clusters for critical priority zones
    print("\n📍 Adding critical zone markers...")
    
    critical_zones = plugins.MarkerCluster(name='Critical Priority Zones')
    
    # Sample critical zones (priority level 4)
    critical_mask = priority_sampled == 4
    critical_coords = np.argwhere(critical_mask)
    
    # Add markers for every 20th critical zone to avoid overcrowding
    for idx in range(0, len(critical_coords), 20):
        i, j = critical_coords[idx]
        lat = lat_coords[i]
        lon = lon_coords[j]
        
        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(
                f"""
                <div style="font-family: Arial; font-size: 12px;">
                    <b style="color: #B71C1C;">🚨 Critical Priority Zone</b><br>
                    <b>Actions Needed:</b><br>
                    • Plant street trees<br>
                    • Install green roofs<br>
                    • Create pocket parks<br>
                    <b>Expected Benefits:</b><br>
                    • Reduce heat by 2-4°C<br>
                    • Increase carbon capture<br>
                </div>
                """,
                max_width=250
            ),
            icon=folium.Icon(color='red', icon='exclamation-triangle', prefix='fa')
        ).add_to(critical_zones)
    
    critical_zones.add_to(m)
    
    print(f"✅ Added {len(critical_coords)//20} critical zone markers")
    
    # Add legend
    colormap.add_to(m)
    
    # Add custom legend
    legend_html = '''
    <div style="position: fixed; 
                bottom: 50px; right: 50px; width: 200px; height: auto; 
                background-color: white; z-index:9999; font-size:14px;
                border:2px solid grey; border-radius: 5px; padding: 10px">
    <p style="margin:0; font-weight:bold; text-align:center;">Priority Zones Legend</p>
    <hr style="margin: 5px 0;">
    <p style="margin:2px 0;"><span style="background:#B71C1C; padding:2px 10px; border-radius:3px;">&nbsp;</span> Critical (Immediate)</p>
    <p style="margin:2px 0;"><span style="background:#EF5350; padding:2px 10px; border-radius:3px;">&nbsp;</span> High (Year 1-2)</p>
    <p style="margin:2px 0;"><span style="background:#FFB74D; padding:2px 10px; border-radius:3px;">&nbsp;</span> Moderate (Year 2-4)</p>
    <p style="margin:2px 0;"><span style="background:#FFF59D; padding:2px 10px; border-radius:3px;">&nbsp;</span> Low (Year 4+)</p>
    <hr style="margin: 5px 0;">
    <p style="margin:2px 0; font-size:11px;">
        <b>Factors:</b><br>
        • Urban heat intensity<br>
        • Vegetation coverage<br>
        • Built-up density
    </p>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    
    # Add layer control
    folium.LayerControl().add_to(m)
    
    # Add title
    title_html = '''
    <div style="position: fixed; 
                top: 10px; left: 50px; width: 400px; height: 60px; 
                background-color: rgba(255,255,255,0.9); z-index:9999; font-size:16px;
                border:2px solid grey; border-radius: 5px; padding: 10px;
                box-shadow: 2px 2px 6px rgba(0,0,0,0.3);">
    <h3 style="margin:0; color:#2E7D32;">🌳 NYC Green Infrastructure Priority Zones</h3>
    <p style="margin:5px 0; font-size:12px; color:#666;">Manhattan & Brooklyn | Click markers for details</p>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(title_html))
    
    # Save map
    output_path = OUTPUTS_DIR / 'maps' / 'priority_zones_interactive.html'
    m.save(str(output_path))
    
    print(f"\n✅ Interactive map saved: {output_path}")
    print("\n" + "="*60)
    print("✅ MAP CREATION COMPLETE!")
    print("="*60)
    print(f"\nOpen in browser: file:///{output_path.absolute()}")
    
    return m

if __name__ == "__main__":
    create_interactive_map()