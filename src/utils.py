"""Evaluation metrics and visualization utilities for CLIP-style retrieval."""

import os
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torchvision import transforms
from typing import Dict, List, Optional, Any
from model import CLIPStyleModel
from config import Config


def compute_recall_at_k(similarities: torch.Tensor, k: int) -> float:
    """Compute Recall@K for a similarity matrix.
    
    Args:
        similarities: [N, M] similarity matrix
        k: Recall@K value
        
    Returns:
        recall: Recall@K value
    """
    n = similarities.shape[0]
    
    # Get top-k indices for each query
    _, top_k_indices = torch.topk(similarities, k, dim=1)
    
    # Check if ground truth (diagonal) is in top-k
    # Ground truth for row i is column i
    ground_truth = torch.arange(n, device=similarities.device).unsqueeze(1)
    correct = (top_k_indices == ground_truth).any(dim=1).float()
    
    recall = correct.mean().item()
    return recall


@torch.no_grad()
def evaluate_model(
    model: CLIPStyleModel, 
    dataset: Dataset, 
    config: Config
) -> Dict[str, Any]:
    """Evaluate model with Recall@K metrics.
    
    Args:
        model: CLIPStyleModel instance
        dataset: Dataset to evaluate on
        config: Configuration object
        
    Returns:
        dict: Evaluation results with Recall@K metrics
    """
    device = config.DEVICE
    model = model.to(device)
    model.eval()
    
    # DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    # Collect all embeddings
    all_image_embeddings = []
    all_text_embeddings = []
    all_captions = []
    
    print("Computing embeddings for evaluation...")
    for batch in tqdm(dataloader):
        images = batch['image'].to(device)
        text_embeddings = batch['text_embedding'].to(device)
        
        # Get embeddings
        image_embeddings, text_embeddings = model(images, text_embeddings=text_embeddings)
        
        all_image_embeddings.append(image_embeddings.cpu())
        all_text_embeddings.append(text_embeddings.cpu())
        all_captions.extend(batch['caption'])
    
    # Concatenate all embeddings
    all_image_embeddings = torch.cat(all_image_embeddings, dim=0)
    all_text_embeddings = torch.cat(all_text_embeddings, dim=0)
    
    print(f"Collected {len(all_image_embeddings)} image-text pairs")
    
    # Compute similarity matrix: [N, N]
    # Each row i: similarity of image i to all texts
    # Each col j: similarity of text j to all images
    similarities = torch.matmul(all_image_embeddings, all_text_embeddings.t())
    
    print("Computing Recall@K metrics...")
    
    # Compute Recall@K for both directions
    results: Dict[str, Any] = {
        'image_to_text': {},
        'text_to_image': {},
        'embeddings': {
            'images': all_image_embeddings,
            'texts': all_text_embeddings,
            'captions': all_captions
        }
    }
    
    for k in config.RECALL_K_VALUES:
        # Image to Text (each row: image query, find matching text)
        i2t_recall = compute_recall_at_k(similarities, k)
        results['image_to_text'][f'recall@{k}'] = i2t_recall
        
        # Text to Image (transpose: each row: text query, find matching image)
        t2i_recall = compute_recall_at_k(similarities.t(), k)
        results['text_to_image'][f'recall@{k}'] = t2i_recall
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    print("\nImage-to-Text Retrieval:")
    for k in config.RECALL_K_VALUES:
        recall = results['image_to_text'][f'recall@{k}']
        print(f"  Recall@{k}: {recall*100:.2f}%")
    
    print("\nText-to-Image Retrieval:")
    for k in config.RECALL_K_VALUES:
        recall = results['text_to_image'][f'recall@{k}']
        print(f"  Recall@{k}: {recall*100:.2f}%")
    
    print("="*50 + "\n")
    
    return results


def visualize_retrievals(
    model: CLIPStyleModel,
    dataset: Dataset,
    text_query: str,
    top_k: int = 5,
    save_path: Optional[str] = None
) -> None:
    """Visualize top-K retrieved images for a text query.
    
    Args:
        model: CLIPStyleModel instance
        dataset: Dataset containing images
        text_query: Text query string
        top_k: Number of top results to show
        save_path: Optional path to save visualization
    """
    device = next(model.parameters()).device
    model.eval()
    
    # Encode the text query
    with torch.no_grad():
        text_embedding = model.encode_text([text_query])  # [1, D]
    
    # Compute similarities with all images in dataset
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)
    
    all_similarities = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            image_embeddings = model.encode_image(images)  # [B, D]
            
            # Compute similarity with text query
            similarities = torch.matmul(image_embeddings, text_embedding.t()).squeeze()  # [B]
            all_similarities.append(similarities.cpu())
    
    all_similarities = torch.cat(all_similarities)
    
    # Get top-k indices
    top_k_values, top_k_indices = torch.topk(all_similarities, top_k)
    
    # Visualize
    fig, axes = plt.subplots(1, top_k, figsize=(4*top_k, 4))
    if top_k == 1:
        axes = [axes]
    
    for i, (idx, sim) in enumerate(zip(top_k_indices, top_k_values)):
        idx = idx.item()
        sim = sim.item()
        
        # Load and display image
        img_path = dataset.get_image_path(idx)
        img = Image.open(img_path).convert('RGB')
        
        axes[i].imshow(img)
        axes[i].axis('off')
        axes[i].set_title(f"Rank {i+1}\nSim: {sim:.3f}", fontsize=10)
    
    plt.suptitle(f'Text Query: "{text_query}"', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved retrieval visualization to {save_path}")
    
    plt.show()
    plt.close()


def visualize_classification(
    model: CLIPStyleModel,
    image_path: str,
    class_labels: List[str],
    save_path: Optional[str] = None
) -> None:
    """Classify an image using text prompts.
    
    Args:
        model: CLIPStyleModel instance
        image_path: Path to image file
        class_labels: List of class label strings
        save_path: Optional path to save visualization
    """
    device = next(model.parameters()).device
    model.eval()
    
    # Load and preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711)
        )
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)  # [1, 3, 224, 224]
    
    # Encode image
    with torch.no_grad():
        image_embedding = model.encode_image(img_tensor)  # [1, D]
        
        # Encode class labels
        text_embeddings = model.encode_text(class_labels)  # [N, D]
        
        # Compute similarities
        similarities = torch.matmul(image_embedding, text_embeddings.t()).squeeze()  # [N]
        probs = torch.softmax(similarities / 0.07, dim=0)  # Temperature scaling
    
    # Visualize
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Show image
    ax1.imshow(img)
    ax1.axis('off')
    ax1.set_title('Input Image')
    
    # Show classification probabilities
    ax2.barh(range(len(class_labels)), probs.cpu().numpy())
    ax2.set_yticks(range(len(class_labels)))
    ax2.set_yticklabels(class_labels)
    ax2.set_xlabel('Probability')
    ax2.set_title('Classification Scores')
    ax2.set_xlim([0, 1])
    
    # Add percentage labels
    for i, prob in enumerate(probs.cpu().numpy()):
        ax2.text(prob + 0.01, i, f'{prob*100:.1f}%', va='center')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved classification visualization to {save_path}")
    
    plt.show()
    plt.close()
    
    # Print results
    print(f"\nClassification results for {image_path}:")
    for label, prob in zip(class_labels, probs.cpu().numpy()):
        print(f"  {label}: {prob*100:.2f}%")
