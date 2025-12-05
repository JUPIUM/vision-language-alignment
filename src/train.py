"""Main training script for CLIP-style model."""

import os
import argparse
import torch
from config import Config
from dataset import COCOCLIPDataset, TextCacheManager
from model import CLIPStyleModel
from trainer import train_clip_model


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train CLIP-style model')
    
    parser.add_argument('--experiment', type=str, default='baseline',
                        help='Experiment name (baseline, augmented, dropout, etc.)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--augmentation', action='store_true',
                        help='Use data augmentation')
    parser.add_argument('--dropout', action='store_true',
                        help='Use dropout in projection head')
    parser.add_argument('--layer_norm', action='store_true',
                        help='Use layer normalization')
    parser.add_argument('--freeze_backbone', type=int, default=0,
                        help='Number of epochs to freeze backbone')
    parser.add_argument('--max_train_samples', type=int, default=None,
                        help='Limit number of training samples (for debugging)')
    parser.add_argument('--max_val_samples', type=int, default=None,
                        help='Limit number of validation samples (for debugging)')
    
    return parser.parse_args()


def main() -> None:
    """Main training function."""
    args = parse_args()
    config = Config()
    
    # Override config with command line args
    if args.epochs is not None:
        config.NUM_EPOCHS = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.lr is not None:
        config.LEARNING_RATE = args.lr
    if args.augmentation:
        config.USE_DATA_AUGMENTATION = True
    if args.dropout:
        config.USE_DROPOUT = True
    if args.layer_norm:
        config.USE_LAYER_NORM = True
    if args.freeze_backbone > 0:
        config.FREEZE_BACKBONE_EPOCHS = args.freeze_backbone
    if args.max_train_samples is not None:
        config.MAX_TRAIN_SAMPLES = args.max_train_samples
    if args.max_val_samples is not None:
        config.MAX_VAL_SAMPLES = args.max_val_samples
    
    print("=" * 70)
    print(f"Training CLIP-Style Model - Experiment: {args.experiment}")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Device: {config.DEVICE}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Learning rate: {config.LEARNING_RATE}")
    print(f"  Epochs: {config.NUM_EPOCHS}")
    print(f"  Temperature: {config.TEMPERATURE}")
    print(f"  Data augmentation: {config.USE_DATA_AUGMENTATION}")
    print(f"  Dropout: {config.USE_DROPOUT}")
    print(f"  Layer normalization: {config.USE_LAYER_NORM}")
    print(f"  Freeze backbone epochs: {config.FREEZE_BACKBONE_EPOCHS}")
    print()
    
    # Load or build text embedding caches
    if not os.path.exists(config.TRAIN_CACHE) or not os.path.exists(config.VAL_CACHE):
        print("Text embedding caches not found. Building caches...")
        from build_cache import main as build_cache_main
        build_cache_main()
    
    # Load cached text embeddings
    print("Loading text embedding caches...")
    train_text_embeddings = TextCacheManager.load_cache(config.TRAIN_CACHE)
    val_text_embeddings = TextCacheManager.load_cache(config.VAL_CACHE)
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = COCOCLIPDataset(
        image_dir=config.TRAIN_IMAGES,
        caption_file=config.TRAIN_CAPTIONS,
        image_size=config.IMAGE_SIZE,
        clip_mean=config.CLIP_MEAN,
        clip_std=config.CLIP_STD,
        text_embeddings_cache=train_text_embeddings,
        max_samples=config.MAX_TRAIN_SAMPLES,
        augmentation=config.USE_DATA_AUGMENTATION
    )
    
    val_dataset = COCOCLIPDataset(
        image_dir=config.VAL_IMAGES,
        caption_file=config.VAL_CAPTIONS,
        image_size=config.IMAGE_SIZE,
        clip_mean=config.CLIP_MEAN,
        clip_std=config.CLIP_STD,
        text_embeddings_cache=val_text_embeddings,
        max_samples=config.MAX_VAL_SAMPLES,
        augmentation=False  # No augmentation for validation
    )
    
    # Create model
    print("\nInitializing model...")
    model = CLIPStyleModel(
        clip_model_name=config.CLIP_MODEL_NAME,
        embedding_dim=config.EMBEDDING_DIM,
        resnet_feature_dim=config.RESNET_FEATURE_DIM,
        hidden_dim=config.PROJECTION_HIDDEN_DIM,
        use_dropout=config.USE_DROPOUT,
        dropout_rate=config.DROPOUT_RATE,
        use_layer_norm=config.USE_LAYER_NORM,
        device=config.DEVICE
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    # Create checkpoint directory for this experiment
    checkpoint_dir = os.path.join(config.CHECKPOINT_DIR, args.experiment)
    os.makedirs(checkpoint_dir, exist_ok=True)
    save_path = os.path.join(checkpoint_dir, 'best_model.pt')
    
    # Train model
    history = train_clip_model(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config,
        save_path=save_path
    )
    
    print(f"\nTraining completed! Best model saved to: {save_path}")
    

if __name__ == "__main__":
    main()
