"""Training loop for CLIP-style model."""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Dict, Any, Optional, List
from model import CLIPStyleModel, InfoNCELoss
from config import Config


def train_clip_model(
    model: CLIPStyleModel,
    train_dataset: Dataset,
    val_dataset: Dataset,
    config: Config,
    save_path: Optional[str] = None
) -> Dict[str, List[float]]:
    """Train CLIP-style model.
    
    Args:
        model: CLIPStyleModel instance
        train_dataset: Training dataset
        val_dataset: Validation dataset
        config: Configuration object
        save_path: Path to save best model
    
    Returns:
        dict: Training history
    """
    # Setup
    device = config.DEVICE
    model = model.to(device)
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    # Loss function
    criterion = InfoNCELoss(temperature=config.TEMPERATURE)
    
    # Optimizer - only train image encoder parameters
    optimizer = torch.optim.AdamW(
        model.image_encoder.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler with warmup
    num_training_steps = len(train_loader) * config.NUM_EPOCHS
    num_warmup_steps = len(train_loader) * config.WARMUP_EPOCHS
    
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(0.0, float(num_training_steps - current_step) / 
                   float(max(1, num_training_steps - num_warmup_steps)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Training history
    history: Dict[str, List[float]] = {
        'train_loss': [],
        'val_loss': [],
        'learning_rate': []
    }
    
    best_val_loss = float('inf')
    
    print(f"\nStarting training on {device}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Number of epochs: {config.NUM_EPOCHS}\n")
    
    start_time = time.time()
    
    for epoch in range(config.NUM_EPOCHS):
        # Handle backbone freezing
        if epoch < config.FREEZE_BACKBONE_EPOCHS:
            print(f"Epoch {epoch+1}: Freezing ResNet backbone")
            for param in model.image_encoder.backbone.parameters():
                param.requires_grad = False
        else:
            if epoch == config.FREEZE_BACKBONE_EPOCHS and config.FREEZE_BACKBONE_EPOCHS > 0:
                print(f"Epoch {epoch+1}: Unfreezing ResNet backbone")
            for param in model.image_encoder.backbone.parameters():
                param.requires_grad = True
        
        # Training phase
        model.train()
        model.text_encoder.eval()  # Keep text encoder frozen
        
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}")
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(device)
            text_embeddings = batch['text_embedding'].to(device)
            
            # Forward pass
            image_embeddings, text_embeddings = model(images, text_embeddings=text_embeddings)
            
            # Compute loss
            loss = criterion(image_embeddings, text_embeddings)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            
            optimizer.step()
            scheduler.step()
            
            # Update metrics
            train_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}"
            })
        
        # Average training loss
        train_loss /= len(train_loader)
        history['train_loss'].append(train_loss)
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                images = batch['image'].to(device)
                text_embeddings = batch['text_embedding'].to(device)
                
                # Forward pass
                image_embeddings, text_embeddings = model(images, text_embeddings=text_embeddings)
                
                # Compute loss
                loss = criterion(image_embeddings, text_embeddings)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        history['val_loss'].append(val_loss)
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if save_path and val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'history': history
            }, save_path)
            print(f"  Saved best model (val_loss: {val_loss:.4f})")
        
        print()
    
    training_time = time.time() - start_time
    print(f"Training completed in {training_time/60:.2f} minutes")
    
    # Plot training curves
    plot_training_curves(history, os.path.join(config.LOG_DIR, 'training_curves.png'))
    
    return history


def plot_training_curves(history: Dict[str, List[float]], save_path: str) -> None:
    """Plot and save training curves.
    
    Args:
        history: Training history dict
        save_path: Path to save plot
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curves
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Learning rate
    axes[1].plot(history['learning_rate'])
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Learning Rate')
    axes[1].set_title('Learning Rate Schedule')
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved to {save_path}")
