from pathlib import Path

# ============================================================
# PROJECT PATHS
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
TILES_DIR = DATA_DIR / 'tiles'
MODELS_DIR = PROJECT_ROOT / 'models'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'

# ============================================================
# STUDY AREA - ALL 5 BOROUGHS
# ============================================================
STUDY_AREA = {
    'name': 'New York City (5 Boroughs)',
    'boroughs': ['Manhattan', 'Brooklyn', 'Queens', 'Bronx', 'Staten Island'],
    'bounds': {
        'north': 40.9176,   # Top of Bronx
        'south': 40.4774,   # Bottom of Staten Island
        'east': -73.7004,   # East Queens
        'west': -74.2591    # West Staten Island
    }
}

# ============================================================
# DATA COLLECTION PARAMETERS
# ============================================================

# Sentinel-2 (not used due to file size limits)
SENTINEL2_PARAMS = {
    'collection': 'COPERNICUS/S2_SR_HARMONIZED',
    'cloud_threshold': 20,
    'date_range': ('2024-06-01', '2024-08-31'),
    'bands': ['B2', 'B3', 'B4', 'B8']
}

# Landsat 9
LANDSAT9_PARAMS = {
    'collection': 'LANDSAT/LC09/C02/T1_L2',
    'cloud_threshold': 20,
    'bands': {
        'thermal': 'ST_B10',
        'qa': 'QA_PIXEL'
    }
}

# WorldCover (for land cover classification - professional dataset)
WORLDCOVER_PARAMS = {
    'collection': 'ESA/WorldCover/v200',
    'year': 2021
}

# ============================================================
# LAND COVER CLASSES
# ============================================================
LANDCOVER_CLASSES = {
    0: 'vegetation',
    1: 'water',
    2: 'built_up',
    3: 'bare_open'
}

NUM_CLASSES = len(LANDCOVER_CLASSES)

# WorldCover to our classes mapping
WORLDCOVER_MAPPING = {
    10: 0,  # Tree cover → vegetation
    20: 0,  # Shrubland → vegetation
    30: 0,  # Grassland → vegetation
    40: 3,  # Cropland → bare/open
    50: 2,  # Built-up → built_up
    60: 3,  # Bare/sparse → bare/open
    70: 3,  # Snow/ice → bare/open
    80: 1,  # Water → water
    90: 1,  # Herbaceous wetland → water
    95: 1,  # Mangroves → water
    100: 3  # Moss/lichen → bare/open
}

# ============================================================
# TILE CONFIGURATION
# ============================================================
TILE_CONFIG = {
    'size': 256,           # 256x256 for more tiles
    'overlap': 192,        # 75% overlap
    'min_valid_pixels': 0.7
}

# ============================================================
# MODEL CONFIGURATION
# ============================================================
MODEL_CONFIG = {
    'architecture': 'unet',
    'encoder': 'resnet18',
    'encoder_weights': None,  # Train from scratch
    'input_channels': 5,      # Blue, Green, Red, NIR, NDVI
    'num_classes': NUM_CLASSES,
    'batch_size': 8,
    'num_epochs': 40,
    'learning_rate': 1e-4,
    'early_stopping_patience': 10
}

# ============================================================
# CLASS BALANCING
# ============================================================
CLASS_BALANCE_CONFIG = {
    'use_focal_loss': True,
    'focal_alpha': [0.5, 1.5, 1.5, 2.0],  # Weight rare classes more
    'focal_gamma': 2,
    'use_balanced_sampling': True
}

# ============================================================
# CARBON SEQUESTRATION PARAMETERS
# ============================================================
CARBON_PARAMS = {
    # Carbon sequestration rates (tons CO2/hectare/year)
    'rates': {
        'dense_vegetation': 10.0,   # Urban forests
        'moderate_vegetation': 5.0,  # Parks, gardens
        'sparse_vegetation': 2.0,    # Lawns, scattered trees
        'bare_open': 0.0,
        'water': 0.0,
        'built_up': 0.0
    },
    
    # NDVI thresholds for vegetation density
    'ndvi_thresholds': {
        'dense': 0.6,      # NDVI > 0.6
        'moderate': 0.3,   # 0.3 < NDVI < 0.6
        'sparse': 0.1      # 0.1 < NDVI < 0.3
    },
    
    # Intervention costs (USD)
    'intervention_costs': {
        'street_tree': 900,           # Per tree
        'green_roof': 100,            # Per m²
        'pocket_park': 80000          # Per park (~650 m²)
    },
    
    # Intervention carbon impact
    'intervention_carbon': {
        'street_tree': 0.6,           # tons CO2/year per tree
        'green_roof': 0.015,          # tons CO2/year per m²
        'pocket_park': 6.5            # tons CO2/year per park
    }
}

# ============================================================
# HEAT ISLAND PARAMETERS
# ============================================================
HEAT_PARAMS = {
    'lst_thresholds': {
        'extreme_heat': 45.0,   # > 45°C
        'high_heat': 35.0,      # 35-45°C
        'moderate': 25.0,       # 25-35°C
        'comfortable': 20.0     # < 20°C
    }
}

# ============================================================
# NDVI THRESHOLDS
# ============================================================
NDVI_THRESHOLDS = {
    'dense_vegetation': 0.6,
    'moderate_vegetation': 0.3,
    'sparse_vegetation': 0.1,
    'no_vegetation': -1.0
}