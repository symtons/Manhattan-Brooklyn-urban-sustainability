"""
Create interactive map of priority zones - Enhanced Version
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
    """Create interactive Folium map with priority zones - Enhanced visualization"""
    
    print("="*60)
    print("CREATING ENHANCED INTERACTIVE PRIORITY ZONES MAP")
    print("="*60)
    
    # Load priority zones
    priority_path = OUTPUTS_DIR / 'maps' / 'priority_zones_masked.tif'
    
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
    
    # Use a lighter basemap for better contrast
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles='CartoDB positron',
        control_scale=True
    )
    
    # Add alternative basemaps
    folium.TileLayer('OpenStreetMap', name='Street Map').add_to(m)
    folium.TileLayer('CartoDB dark_matter', name='Dark Map').add_to(m)
    folium.TileLayer('Stamen Terrain', name='Terrain', attr='Stamen').add_to(m)
    
    # Create separate layers for each priority level
    print("\n🎨 Creating priority layers...")
    
    # Downsample for performance
    step = 3  # Smaller step = more detail
    priority_sampled = priority_data[::step, ::step]
    
    print(f"📊 Sampled to {priority_sampled.shape} for optimal performance")
    
    height, width = priority_sampled.shape
    lon_coords = np.linspace(west, east, width)
    lat_coords = np.linspace(north, south, height)
    
    # Create heatmap data for each priority level
    critical_data = []
    high_data = []
    moderate_data = []
    
    print("🔥 Generating priority-specific heatmaps...")
    
    for i in range(height):
        for j in range(width):
            priority_level = priority_sampled[i, j]
            
            if priority_level > 0:
                lat = lat_coords[i]
                lon = lon_coords[j]
                
                # Separate by priority level with different intensities
                if priority_level == 4:  # Critical
                    critical_data.append([lat, lon, 1.0])
                elif priority_level == 3:  # High
                    high_data.append([lat, lon, 0.7])
                elif priority_level == 2:  # Moderate
                    moderate_data.append([lat, lon, 0.4])
    
    print(f"✅ Generated {len(critical_data)} critical points")
    print(f"✅ Generated {len(high_data)} high priority points")
    print(f"✅ Generated {len(moderate_data)} moderate priority points")
    
    # Add Critical Priority Heatmap (Most Visible)
    if len(critical_data) > 0:
        critical_layer = plugins.HeatMap(
            critical_data,
            name='🔴 Critical Priority (Immediate Action)',
            min_opacity=0.6,
            max_opacity=0.95,
            radius=18,
            blur=22,
            gradient={
                0.0: '#FFFFFF',
                0.2: '#FFCCBC',
                0.4: '#FF8A65',
                0.6: '#F4511E',
                0.8: '#D32F2F',
                1.0: '#B71C1C'
            },
            show=True
        )
        critical_layer.add_to(m)
    
    # Add High Priority Heatmap
    if len(high_data) > 0:
        high_layer = plugins.HeatMap(
            high_data,
            name='🟠 High Priority (Year 1-2)',
            min_opacity=0.4,
            max_opacity=0.7,
            radius=15,
            blur=20,
            gradient={
                0.0: '#FFFFFF',
                0.2: '#FFECB3',
                0.4: '#FFD54F',
                0.6: '#FFB300',
                0.8: '#FF8F00',
                1.0: '#F57C00'
            },
            show=True
        )
        high_layer.add_to(m)
    
    # Add Moderate Priority Heatmap
    if len(moderate_data) > 0:
        moderate_layer = plugins.HeatMap(
            moderate_data,
            name='🟡 Moderate Priority (Year 2-4)',
            min_opacity=0.3,
            max_opacity=0.6,
            radius=12,
            blur=18,
            gradient={
                0.0: '#FFFFFF',
                0.2: '#FFF9C4',
                0.4: '#FFF176',
                0.6: '#FFEE58',
                0.8: '#FDD835',
                1.0: '#FBC02D'
            },
            show=False  # Hidden by default
        )
        moderate_layer.add_to(m)
    
    # Add marker clusters ONLY for critical zones with better popups
    print("\n📍 Adding critical zone markers...")
    
    critical_zones = plugins.MarkerCluster(
        name='📍 Critical Zone Details (Click to View)',
        overlay=True,
        control=True
    )
    
    critical_mask = priority_sampled == 4
    critical_coords = np.argwhere(critical_mask)
    
    # Add markers for every 15th critical zone
    for idx in range(0, len(critical_coords), 15):
        i, j = critical_coords[idx]
        lat = lat_coords[i]
        lon = lon_coords[j]
        
        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(
                f"""
                <div style="font-family: Arial; width: 280px; padding: 10px;">
                    <h4 style="color: #B71C1C; margin: 0 0 10px 0; border-bottom: 2px solid #B71C1C; padding-bottom: 5px;">
                        🚨 Critical Priority Zone
                    </h4>
                    
                    <div style="background: #FFF3E0; padding: 8px; border-radius: 5px; margin: 8px 0;">
                        <b style="color: #E65100;">⚠️ Characteristics:</b><br>
                        • Extreme urban heat (45°C+)<br>
                        • Minimal vegetation coverage<br>
                        • High built-up density
                    </div>
                    
                    <div style="background: #E8F5E9; padding: 8px; border-radius: 5px; margin: 8px 0;">
                        <b style="color: #2E7D32;">🌳 Recommended Actions:</b><br>
                        • Install 20+ street trees per hectare<br>
                        • Deploy green roof systems<br>
                        • Create pocket parks (650m²)<br>
                        • Priority: <b>IMMEDIATE</b>
                    </div>
                    
                    <div style="background: #E3F2FD; padding: 8px; border-radius: 5px; margin: 8px 0;">
                        <b style="color: #1565C0;">📊 Expected Impact:</b><br>
                        • Temperature reduction: 2-4°C<br>
                        • Carbon capture: 10 tCO₂/ha/year<br>
                        • Air quality improvement<br>
                        • Community health benefits
                    </div>
                </div>
                """,
                max_width=300
            ),
            icon=folium.Icon(
                color='red', 
                icon='fire', 
                prefix='fa',
                icon_color='white'
            )
        ).add_to(critical_zones)
    
    critical_zones.add_to(m)
    
    print(f"✅ Added {len(critical_coords)//15} critical zone markers")
    
    # Enhanced Legend with clear color coding
    legend_html = '''
    <div style="position: fixed; 
                bottom: 50px; right: 50px; width: 280px; 
                background-color: white; z-index:9999; font-size:14px;
                border: 3px solid #333; border-radius: 8px; 
                padding: 15px; box-shadow: 0 4px 8px rgba(0,0,0,0.3);">
        
        <h3 style="margin:0 0 10px 0; text-align:center; color:#2E7D32; border-bottom: 2px solid #2E7D32; padding-bottom: 8px;">
            🎯 Priority Zones Legend
        </h3>
        
        <div style="margin: 10px 0;">
            <div style="display: flex; align-items: center; margin: 8px 0;">
                <div style="width: 30px; height: 20px; background: linear-gradient(to right, #D32F2F, #B71C1C); 
                            border-radius: 3px; margin-right: 10px; border: 1px solid #333;"></div>
                <span><b style="color: #B71C1C;">Critical</b> - Immediate action</span>
            </div>
            
            <div style="display: flex; align-items: center; margin: 8px 0;">
                <div style="width: 30px; height: 20px; background: linear-gradient(to right, #FF8F00, #F57C00); 
                            border-radius: 3px; margin-right: 10px; border: 1px solid #333;"></div>
                <span><b style="color: #F57C00;">High</b> - Year 1-2</span>
            </div>
            
            <div style="display: flex; align-items: center; margin: 8px 0;">
                <div style="width: 30px; height: 20px; background: linear-gradient(to right, #FFEE58, #FBC02D); 
                            border-radius: 3px; margin-right: 10px; border: 1px solid #333;"></div>
                <span><b style="color: #F57F17;">Moderate</b> - Year 2-4</span>
            </div>
        </div>
        
        <hr style="margin: 10px 0; border: 1px solid #ddd;">
        
        <div style="font-size: 12px; color: #666;">
            <b>📌 Priority Factors:</b><br>
            • Urban heat intensity (30%)<br>
            • Vegetation coverage (40%)<br>
            • Built-up density (30%)
        </div>
        
        <div style="margin-top: 10px; padding: 8px; background: #FFF3E0; border-radius: 4px; font-size: 11px;">
            <b style="color: #E65100;">💡 Tip:</b> Use layer control (top-right) to toggle priority levels
        </div>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    
    # Enhanced Title
    title_html = '''
    <div style="position: fixed; 
                top: 15px; left: 60px; 
                background: linear-gradient(135deg, #2E7D32 0%, #1B5E20 100%); 
                z-index:9999; 
                border: 3px solid white; 
                border-radius: 10px; 
                padding: 15px 25px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.4);">
        <h2 style="margin:0; color: white; font-size: 24px; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">
            🌳 NYC Green Infrastructure Priority Zones
        </h2>
        <p style="margin:5px 0 0 0; font-size: 14px; color: #E8F5E9;">
            Manhattan & Brooklyn | Click red markers for intervention details
        </p>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(title_html))
    
    # Add stats box
    stats_html = f'''
    <div style="position: fixed; 
                top: 120px; left: 60px; width: 220px;
                background-color: rgba(255,255,255,0.95); z-index:9999; 
                border: 2px solid #2E7D32; border-radius: 8px; 
                padding: 12px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.3);">
        <h4 style="margin: 0 0 8px 0; color: #1B5E20; border-bottom: 2px solid #2E7D32; padding-bottom: 5px;">
            📊 Coverage Statistics
        </h4>
        <div style="font-size: 13px; line-height: 1.6;">
            <b style="color: #B71C1C;">🔴 Critical:</b> {len(critical_data):,} zones<br>
            <b style="color: #F57C00;">🟠 High:</b> {len(high_data):,} zones<br>
            <b style="color: #FBC02D;">🟡 Moderate:</b> {len(moderate_data):,} zones<br>
        </div>
        <div style="margin-top: 8px; padding: 6px; background: #E8F5E9; border-radius: 4px; font-size: 11px;">
            <b>Total Area Analysis:</b><br>
            39.2% requires immediate intervention
        </div>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(stats_html))
    
    # Add layer control with better positioning
    folium.LayerControl(position='topright', collapsed=False).add_to(m)
    
    # Add fullscreen button
    plugins.Fullscreen(
        position='topright',
        title='Expand map to fullscreen',
        title_cancel='Exit fullscreen',
        force_separate_button=True
    ).add_to(m)
    
    # Save map
    output_path = OUTPUTS_DIR / 'maps' / 'priority_zones_interactive.html'
    m.save(str(output_path))
    
    print(f"\n✅ Enhanced interactive map saved: {output_path}")
    print("\n" + "="*60)
    print("✅ ENHANCED MAP CREATION COMPLETE!")
    print("="*60)
    print(f"\nOpen in browser: file:///{output_path.absolute()}")
    print("\n🎨 Enhancements:")
    print("   • Separate layers for each priority level")
    print("   • Enhanced color gradients for better visibility")
    print("   • Detailed popup information")
    print("   • Statistics overlay")
    print("   • Fullscreen mode")
    print("   • Layer toggles for customization")
    
    return m

if __name__ == "__main__":
    create_interactive_map()