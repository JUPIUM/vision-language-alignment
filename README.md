# CLIP-Style Vision-Language Model Fine-tuning

A PyTorch implementation for fine-tuning ResNet50 to align with CLIP's text encoder for vision-language tasks. This project demonstrates contrastive learning for image-text retrieval and zero-shot classification.

## Features

- **ResNet50 Backbone**: Pre-trained ImageNet weights as the image encoder
- **CLIP Text Encoder**: Frozen OpenAI CLIP text encoder for text embeddings
- **Contrastive Learning**: InfoNCE loss for learning aligned representations
- **Image-Text Retrieval**: Evaluate with Recall@K metrics
- **Zero-shot Classification**: Classify images using text prompts

## Architecture

- Image Encoder: ResNet50 with custom projection head (2048 → 1024 → 512)
- Text Encoder: Frozen CLIP ViT-Base-Patch32
- Loss Function: Symmetric InfoNCE (image-to-text + text-to-image)

## Dataset

Trained on COCO 2014 dataset with image-caption pairs.

## Usage

### Training

```bash
python src/train.py --experiment baseline --epochs 10 --batch_size 78
```

### Evaluation

```bash
python src/evaluate.py --checkpoint checkpoints/baseline/best_model.pt --visualize
```

## Requirements

- PyTorch >= 1.12
- transformers
- torchvision
- tqdm
- matplotlib
- PIL

