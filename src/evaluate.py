"""Main evaluation script for CLIP-style model."""

import os
import argparse
import torch
from config import Config
from dataset import COCOCLIPDataset, TextCacheManager
from model import CLIPStyleModel
from utils import evaluate_model, visualize_retrievals, visualize_classification


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate CLIP-style model')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate qualitative visualizations')
    parser.add_argument('--text_query', type=str, default='sport',
                        help='Text query for retrieval visualization')
    
    return parser.parse_args()


def main() -> None:
    """Main evaluation function."""
    args = parse_args()
    config = Config()
    
    print("=" * 70)
    print("Evaluating CLIP-Style Model")
    print("=" * 70)
    print(f"\nCheckpoint: {args.checkpoint}")
    print(f"Device: {config.DEVICE}\n")
    
    # Load cached text embeddings
    print("Loading text embedding cache...")
    val_text_embeddings = TextCacheManager.load_cache(config.VAL_CACHE)
    
    # Create validation dataset
    print("\nCreating validation dataset...")
    val_dataset = COCOCLIPDataset(
        image_dir=config.VAL_IMAGES,
        caption_file=config.VAL_CAPTIONS,
        image_size=config.IMAGE_SIZE,
        clip_mean=config.CLIP_MEAN,
        clip_std=config.CLIP_STD,
        text_embeddings_cache=val_text_embeddings,
        max_samples=config.MAX_VAL_SAMPLES,
        augmentation=False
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
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    
    # Evaluate model
    print("\nEvaluating model...")
    results = evaluate_model(model, val_dataset, config)
    
    # Save results
    results_dir = os.path.join(config.RESULTS_DIR, 
                               os.path.basename(os.path.dirname(args.checkpoint)))
    os.makedirs(results_dir, exist_ok=True)
    
    results_file = os.path.join(results_dir, 'evaluation_results.txt')
    with open(results_file, 'w') as f:
        f.write("="*50 + "\n")
        f.write("EVALUATION RESULTS\n")
        f.write("="*50 + "\n\n")
        
        f.write("Image-to-Text Retrieval:\n")
        for k in config.RECALL_K_VALUES:
            recall = results['image_to_text'][f'recall@{k}']
            f.write(f"  Recall@{k}: {recall*100:.2f}%\n")
        
        f.write("\nText-to-Image Retrieval:\n")
        for k in config.RECALL_K_VALUES:
            recall = results['text_to_image'][f'recall@{k}']
            f.write(f"  Recall@{k}: {recall*100:.2f}%\n")
    
    print(f"\nResults saved to {results_file}")
    
    # Qualitative visualizations
    if args.visualize:
        print("\nGenerating qualitative visualizations...")
        
        # Text-to-Image retrieval
        vis_path = os.path.join(results_dir, f'retrieval_{args.text_query}.png')
        visualize_retrievals(
            model=model,
            dataset=val_dataset,
            text_query=args.text_query,
            top_k=5,
            save_path=vis_path
        )
        
        print("\nQualitative results saved!")
    
    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()
