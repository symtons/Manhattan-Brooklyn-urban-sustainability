"""
Training script with class balancing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import numpy as np
from pathlib import Path
import sys
from tqdm import tqdm
import json
from datetime import datetime
import albumentations as A

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import TILES_DIR, MODELS_DIR, MODEL_CONFIG, CLASS_BALANCE_CONFIG
import segmentation_models_pytorch as smp

# Focal Loss for class imbalance
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
            
        return focal_loss.mean()

class LandCoverDataset(Dataset):
    """Dataset for land cover tiles"""
    
    def __init__(self, tile_dir, split='train'):
        self.images_dir = tile_dir / 'images'
        self.masks_dir = tile_dir / 'masks'
        self.split = split
        
        # Get all tiles
        all_tiles = sorted(list(self.images_dir.glob('*.npy')))
        
        # Split: 70% train, 15% val, 15% test
        n = len(all_tiles)
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)
        
        if split == 'train':
            self.tiles = all_tiles[:n_train]
        elif split == 'val':
            self.tiles = all_tiles[n_train:n_train+n_val]
        else:  # test
            self.tiles = all_tiles[n_train+n_val:]
        
        # Data augmentation for training only
        if split == 'train':
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, 
                                   rotate_limit=45, p=0.3),
            ])
        else:
            self.transform = None
    
    def __len__(self):
        return len(self.tiles)
    
    def __getitem__(self, idx):
        tile_path = self.tiles[idx]
        tile_name = tile_path.name
        
        # Load image and mask
        image = np.load(tile_path)  # (5, 256, 256)
        mask = np.load(self.masks_dir / tile_name)  # (256, 256)
        
        # Transpose for albumentations: (C, H, W) -> (H, W, C)
        image = np.transpose(image, (1, 2, 0))  # (256, 256, 5)
        
        # Apply augmentation
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # Normalize each channel
        for i in range(image.shape[2]):
            ch = image[:, :, i]
            if ch.std() > 0:
                image[:, :, i] = (ch - ch.mean()) / (ch.std() + 1e-8)
        
        # Back to (C, H, W)
        image = np.transpose(image, (2, 0, 1))
        
        # Convert to tensors
        image = torch.from_numpy(image).float()
        mask = torch.from_numpy(mask).long()
        
        return image, mask

def calculate_class_weights(dataset):
    """Calculate class weights for balanced sampling"""
    print("\n📊 Calculating class distribution...")
    
    class_counts = np.zeros(4)
    
    for i in tqdm(range(len(dataset)), desc="Analyzing tiles"):
        _, mask = dataset[i]
        mask_np = mask.numpy()
        for c in range(4):
            class_counts[c] += (mask_np == c).sum()
    
    total = class_counts.sum()
    class_freq = class_counts / total
    
    print("\nClass distribution:")
    classes = ['Vegetation', 'Water', 'Built-up', 'Bare/Open']
    for i, (name, freq) in enumerate(zip(classes, class_freq)):
        print(f"  {name}: {freq*100:.2f}% ({int(class_counts[i]):,} pixels)")
    
    # Inverse frequency weighting
    weights = 1.0 / (class_counts + 1)
    weights = weights / weights.sum()
    
    return weights, class_freq

def train_model():
    """Main training function"""
    
    print("="*60)
    print("NYC LAND COVER - MODEL TRAINING")
    print("="*60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Create datasets
    train_dataset = LandCoverDataset(TILES_DIR, split='train')
    val_dataset = LandCoverDataset(TILES_DIR, split='val')
    test_dataset = LandCoverDataset(TILES_DIR, split='test')
    
    print(f"\n✅ Datasets loaded:")
    print(f"   Train: {len(train_dataset)} tiles")
    print(f"   Val: {len(val_dataset)} tiles")
    print(f"   Test: {len(test_dataset)} tiles")
    
    # Calculate class weights
    class_weights, class_freq = calculate_class_weights(train_dataset)
    
    # Create model
    print(f"\n🔨 Building U-Net model...")
    model = smp.Unet(
        encoder_name='resnet18',
        encoder_weights=None,  # Train from scratch
        in_channels=5,
        classes=4,
        activation=None
    )
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    # Loss function with class weighting
    if CLASS_BALANCE_CONFIG['use_focal_loss']:
        alpha = torch.tensor(CLASS_BALANCE_CONFIG['focal_alpha']).to(device)
        criterion = FocalLoss(alpha=alpha, gamma=CLASS_BALANCE_CONFIG['focal_gamma'])
        print(f"   Loss: Focal Loss (alpha={CLASS_BALANCE_CONFIG['focal_alpha']}, gamma={CLASS_BALANCE_CONFIG['focal_gamma']})")
    else:
        criterion = nn.CrossEntropyLoss()
        print(f"   Loss: Cross Entropy")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=MODEL_CONFIG['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=MODEL_CONFIG['batch_size'],
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=MODEL_CONFIG['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    # Training loop
    print(f"\n" + "="*60)
    print(f"STARTING TRAINING - {MODEL_CONFIG['num_epochs']} EPOCHS")
    print("="*60)
    
    best_val_loss = float('inf')
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }
    
    for epoch in range(1, MODEL_CONFIG['num_epochs'] + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{MODEL_CONFIG['num_epochs']}")
        print('='*60)
        
        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc='Training')
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # Accuracy
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == masks).sum().item()
            train_total += masks.numel()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # Validate
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc='Validation'):
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == masks).sum().item()
                val_total += masks.numel()
        
        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        # Print summary
        print(f"\n📊 Epoch {epoch} Summary:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc
            }, MODELS_DIR / 'best_model.pth')
            print(f"   💾 Saved best model!")
    
    # Save history
    with open(MODELS_DIR / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved: {MODELS_DIR / 'best_model.pth'}")

if __name__ == "__main__":
    # Create models directory
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_model()