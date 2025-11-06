"""
Compare model predictions with WorldCover
"""

import numpy as np
from pathlib import Path
import sys
import rasterio
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import PROCESSED_DATA_DIR, OUTPUTS_DIR, LANDCOVER_CLASSES

def reclassify_worldcover(worldcover_data):
    """Reclassify WorldCover to our 4 classes"""
    output = np.zeros_like(worldcover_data, dtype=np.uint8)
    
    # Vegetation (0): 10, 20, 30
    output[np.isin(worldcover_data, [10, 20, 30])] = 0
    # Water (1): 80, 90, 95
    output[np.isin(worldcover_data, [80, 90, 95])] = 1
    # Built-up (2): 50
    output[worldcover_data == 50] = 2
    # Bare/Open (3): 40, 60, 70, 100
    output[np.isin(worldcover_data, [40, 60, 70, 100])] = 3
    
    return output

def compare_predictions():
    """Compare model predictions with WorldCover"""
    
    print("="*60)
    print("COMPARING MODEL VS WORLDCOVER")
    print("="*60)
    
    # Load predictions
    print("\nLoading data...")
    model_path = OUTPUTS_DIR / 'maps' / 'land_cover_prediction.tif'
    worldcover_path = PROCESSED_DATA_DIR / 'worldcover_aligned.tif'
    
    with rasterio.open(model_path) as src:
        model_pred = src.read(1)
    
    with rasterio.open(worldcover_path) as src:
        worldcover_raw = src.read(1)
    
    # Reclassify WorldCover
    worldcover_pred = reclassify_worldcover(worldcover_raw)
    
    print("✅ Data loaded")
    
    # Flatten arrays for comparison
    model_flat = model_pred.flatten()
    worldcover_flat = worldcover_pred.flatten()
    
    # Calculate statistics for both
    print("\n" + "="*60)
    print("CLASS DISTRIBUTION COMPARISON")
    print("="*60)
    
    classes = ['Vegetation', 'Water', 'Built-up', 'Bare/Open']
    
    print(f"\n{'Class':<15} {'Your Model':<15} {'WorldCover':<15} {'Difference':<15}")
    print("-"*60)
    
    for i, class_name in enumerate(classes):
        model_pct = (model_flat == i).sum() / len(model_flat) * 100
        wc_pct = (worldcover_flat == i).sum() / len(worldcover_flat) * 100
        diff = model_pct - wc_pct
        
        print(f"{class_name:<15} {model_pct:>6.2f}%        {wc_pct:>6.2f}%        {diff:>+6.2f}%")
    
    # Overall agreement
    print("\n" + "="*60)
    print("AGREEMENT METRICS")
    print("="*60)
    
    agreement = accuracy_score(worldcover_flat, model_flat)
    print(f"\nOverall Agreement: {agreement*100:.2f}%")
    print("(Percentage of pixels where both predictions match)")
    
    # Confusion Matrix
    print("\n" + "="*60)
    print("CONFUSION MATRIX")
    print("="*60)
    print("(Rows: WorldCover | Columns: Your Model)")
    
    cm = confusion_matrix(worldcover_flat, model_flat)
    
    # Print confusion matrix
    print(f"\n{'':>12}", end='')
    for name in classes:
        print(f"{name[:8]:>12}", end='')
    print()
    
    for i, name in enumerate(classes):
        print(f"{name[:10]:>12}", end='')
        for j in range(4):
            pct = cm[i,j] / cm[i].sum() * 100
            print(f"{pct:>11.1f}%", end='')
        print()
    
    # Classification Report
    print("\n" + "="*60)
    print("PER-CLASS PERFORMANCE")
    print("="*60)
    
    report = classification_report(
        worldcover_flat, 
        model_flat, 
        target_names=classes,
        digits=2,
        zero_division=0
    )
    print(report)
    
    # Create visualization
    print("\n" + "="*60)
    print("CREATING VISUALIZATIONS")
    print("="*60)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Class distribution comparison
    ax = axes[0, 0]
    x = np.arange(len(classes))
    width = 0.35
    
    model_pcts = [(model_flat == i).sum() / len(model_flat) * 100 for i in range(4)]
    wc_pcts = [(worldcover_flat == i).sum() / len(worldcover_flat) * 100 for i in range(4)]
    
    ax.bar(x - width/2, model_pcts, width, label='Your Model', color='steelblue')
    ax.bar(x + width/2, wc_pcts, width, label='WorldCover', color='coral')
    
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('Class Distribution Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 2. Confusion matrix heatmap
    ax = axes[0, 1]
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='Blues', 
                xticklabels=classes, yticklabels=classes, ax=ax,
                cbar_kws={'label': 'Percentage (%)'})
    ax.set_title('Confusion Matrix\n(WorldCover vs Your Model)', 
                 fontsize=14, fontweight='bold')
    ax.set_ylabel('WorldCover (Reference)', fontsize=12)
    ax.set_xlabel('Your Model (Prediction)', fontsize=12)
    
    # 3. Agreement map (sample)
    ax = axes[1, 0]
    
    # Sample 500x500 region from center
    h, w = model_pred.shape
    center_h, center_w = h//2, w//2
    sample_size = 500
    
    model_sample = model_pred[
        center_h-sample_size//2:center_h+sample_size//2,
        center_w-sample_size//2:center_w+sample_size//2
    ]
    wc_sample = worldcover_pred[
        center_h-sample_size//2:center_h+sample_size//2,
        center_w-sample_size//2:center_w+sample_size//2
    ]
    
    agreement_map = (model_sample == wc_sample).astype(int)
    
    im = ax.imshow(agreement_map, cmap='RdYlGn', vmin=0, vmax=1)
    ax.set_title('Agreement Map (Sample Region)\nGreen=Match, Red=Mismatch', 
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, label='Agreement')
    
    # 4. Difference by class
    ax = axes[1, 1]
    
    differences = [model_pcts[i] - wc_pcts[i] for i in range(4)]
    colors = ['red' if d < 0 else 'green' for d in differences]
    
    ax.bar(classes, differences, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_ylabel('Difference (%)', fontsize=12)
    ax.set_title('Model vs WorldCover Differences\n(Positive = Overpredicted)', 
                 fontsize=14, fontweight='bold')
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    output_path = OUTPUTS_DIR / 'analysis' / 'model_vs_worldcover.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    print(f"\n✅ Visualization saved: {output_path}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    print(f"\n✅ Overall Agreement: {agreement*100:.2f}%")
    print(f"\n📊 Key Findings:")
    
    for i, class_name in enumerate(classes):
        model_pct = model_pcts[i]
        wc_pct = wc_pcts[i]
        diff = model_pct - wc_pct
        
        if abs(diff) < 5:
            status = "✅ Excellent match"
        elif abs(diff) < 10:
            status = "⚠️ Reasonable difference"
        else:
            status = "❌ Significant difference"
        
        print(f"   {class_name}: {status} ({diff:+.1f}%)")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    compare_predictions()