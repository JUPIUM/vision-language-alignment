"""Build text embedding caches for train and validation sets."""

import os
from config import Config
from dataset import COCOCLIPDataset, TextCacheManager


def main() -> None:
    """Build text embedding caches."""
    config = Config()
    
    print("=" * 70)
    print("Building Text Embedding Caches")
    print("=" * 70)
    
    # Create cache directory
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    
    # Initialize cache manager
    cache_manager = TextCacheManager(config.CLIP_MODEL_NAME, config.DEVICE)
    
    # Build train cache
    print("\n[1/2] Building training set cache...")
    train_dataset_temp = COCOCLIPDataset(
        image_dir=config.TRAIN_IMAGES,
        caption_file=config.TRAIN_CAPTIONS,
        image_size=config.IMAGE_SIZE,
        clip_mean=config.CLIP_MEAN,
        clip_std=config.CLIP_STD,
        max_samples=config.MAX_TRAIN_SAMPLES
    )
    
    train_captions = train_dataset_temp.get_all_captions()
    cache_manager.build_cache(train_captions, config.TRAIN_CACHE)
    
    # Build validation cache
    print("\n[2/2] Building validation set cache...")
    val_dataset_temp = COCOCLIPDataset(
        image_dir=config.VAL_IMAGES,
        caption_file=config.VAL_CAPTIONS,
        image_size=config.IMAGE_SIZE,
        clip_mean=config.CLIP_MEAN,
        clip_std=config.CLIP_STD,
        max_samples=config.MAX_VAL_SAMPLES
    )
    
    val_captions = val_dataset_temp.get_all_captions()
    cache_manager.build_cache(val_captions, config.VAL_CACHE)
    
    print("\n" + "=" * 70)
    print("Cache building completed!")
    print("=" * 70)
    print(f"\nTrain cache: {config.TRAIN_CACHE}")
    print(f"Val cache: {config.VAL_CACHE}")


if __name__ == "__main__":
    main()
