"""Dataset and caching utilities for CLIP-style training."""

import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPTokenizer, CLIPTextModel
from typing import List, Tuple, Optional, Dict, Any


class TextCacheManager:
    """Manages caching of text embeddings for COCO captions."""
    
    def __init__(self, model_name: str, device: torch.device) -> None:
        """Initialize the text cache manager.
        
        Args:
            model_name: HuggingFace CLIP model name
            device: torch device
        """
        self.device = device
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.text_encoder = CLIPTextModel.from_pretrained(model_name).to(device)
        self.text_encoder.eval()
        
        # Freeze text encoder
        for param in self.text_encoder.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def build_cache(
        self, 
        captions_list: List[str], 
        cache_path: str, 
        batch_size: int = 256
    ) -> torch.Tensor:
        """Build and save cache of text embeddings.
        
        Args:
            captions_list: List of caption strings
            cache_path: Path to save cache file
            batch_size: Batch size for encoding
        
        Returns:
            Tensor of text embeddings [N, embedding_dim]
        """
        print(f"Building text embedding cache for {len(captions_list)} captions...")
        
        all_embeddings = []
        
        for i in tqdm(range(0, len(captions_list), batch_size)):
            batch_captions = captions_list[i:i + batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_captions,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt"
            ).to(self.device)
            
            # Get text embeddings
            outputs = self.text_encoder(**inputs)
            # Use pooler output (CLS token embedding)
            embeddings = outputs.pooler_output
            
            # L2 normalize
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            
            all_embeddings.append(embeddings.cpu())
        
        # Concatenate all embeddings
        all_embeddings = torch.cat(all_embeddings, dim=0)
        
        # Save cache
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(all_embeddings, cache_path)
        print(f"Saved text embedding cache to {cache_path}")
        print(f"Cache shape: {all_embeddings.shape}")
        
        return all_embeddings
    
    @staticmethod
    def load_cache(cache_path: str) -> torch.Tensor:
        """Load cached text embeddings.
        
        Args:
            cache_path: Path to cache file
            
        Returns:
            Tensor of text embeddings
        """
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"Cache file not found: {cache_path}")
        
        embeddings = torch.load(cache_path)
        print(f"Loaded text embedding cache from {cache_path}")
        print(f"Cache shape: {embeddings.shape}")
        
        return embeddings


class COCOCLIPDataset(Dataset):
    """COCO 2014 dataset for CLIP-style training."""
    
    def __init__(
        self,
        image_dir: str,
        caption_file: str,
        image_size: int = 224,
        clip_mean: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073),
        clip_std: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711),
        text_embeddings_cache: Optional[torch.Tensor] = None,
        max_samples: Optional[int] = None,
        augmentation: bool = False
    ) -> None:
        """Initialize COCO dataset.
        
        Args:
            image_dir: Directory containing images
            caption_file: Path to captions JSON file
            image_size: Size to resize images to
            clip_mean: Mean for normalization
            clip_std: Std for normalization
            text_embeddings_cache: Optional cached text embeddings tensor
            max_samples: Optional limit on number of samples
            augmentation: Whether to use data augmentation
        """
        self.image_dir = image_dir
        self.image_size = image_size
        self.text_embeddings_cache = text_embeddings_cache
        
        # Load captions
        print(f"Loading captions from {caption_file}...")
        with open(caption_file, 'r') as f:
            coco_data = json.load(f)
        
        # Build image_id to captions mapping
        self.image_id_to_captions: Dict[int, List[str]] = {}
        for ann in coco_data['annotations']:
            image_id = ann['image_id']
            caption = ann['caption']
            if image_id not in self.image_id_to_captions:
                self.image_id_to_captions[image_id] = []
            self.image_id_to_captions[image_id].append(caption)
        
        # Build image metadata
        self.images: List[Dict[str, Any]] = []
        for img in coco_data['images']:
            image_id = img['id']
            if image_id in self.image_id_to_captions:
                self.images.append({
                    'id': image_id,
                    'file_name': img['file_name'],
                    'captions': self.image_id_to_captions[image_id]
                })
        
        # Limit samples if requested
        if max_samples is not None:
            self.images = self.images[:max_samples]
        
        print(f"Loaded {len(self.images)} images with captions from JSON")
        
        # Validate that images actually exist on disk
        print("Validating image files on disk...")
        valid_images = []
        valid_indices = []
        missing_count = 0
        
        for idx, img_info in enumerate(self.images):
            img_path = os.path.join(self.image_dir, img_info['file_name'])
            if os.path.exists(img_path):
                valid_images.append(img_info)
                valid_indices.append(idx)
            else:
                missing_count += 1
        
        if missing_count > 0:
            print(f"Warning: {missing_count} images not found on disk, filtered them out")
        
        self.images = valid_images
        
        # If using cached embeddings, filter the cache to match valid images
        if self.text_embeddings_cache is not None:
            # Check if cache size already matches (cache was built with validation)
            if len(self.text_embeddings_cache) == len(self.images):
                print(f"Text embedding cache already matches dataset size ({len(self.images)} images)")
            elif len(self.text_embeddings_cache) == len(valid_indices):
                # Cache size matches valid indices - it was pre-filtered, no need to filter again
                print(f"Text embedding cache already filtered ({len(self.images)} images)")
            else:
                # Cache needs filtering
                print(f"Filtering text embedding cache to match valid images...")
                # The cache contains embeddings for all VALID images in order.
                # Since we are taking a prefix of the dataset (via max_samples),
                # we should take the corresponding prefix of the cache.
                # Using valid_indices (which are indices into the original JSON list) is wrong
                # because the cache skips missing images.
                self.text_embeddings_cache = self.text_embeddings_cache[:len(valid_indices)]
        
        print(f"Final dataset size: {len(self.images)} images")
        
        # Image transforms
        if augmentation:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                # Add ColorJitter and RandomGrayscale for robustness (SimCLR style)
                transforms.RandomApply([
                    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                ], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=clip_mean, std=clip_std)
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=clip_mean, std=clip_std)
            ])
    
    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample.
        
        Returns:
            dict with keys:
                - image: preprocessed image tensor
                - text_embedding: text embedding (if cached) or caption string
                - image_id: image ID
                - caption: caption string (for visualization)
        """
        img_info = self.images[idx]
        
        # Load image
        img_path = os.path.join(self.image_dir, img_info['file_name'])
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        
        # Get a random caption for this image
        caption_idx = torch.randint(0, len(img_info['captions']), (1,)).item()
        caption = img_info['captions'][caption_idx]
        
        # Prepare return dict
        sample = {
            'image': image,
            'caption': caption,
            'image_id': img_info['id']
        }
        
        # Add cached text embedding if available
        if self.text_embeddings_cache is not None:
            sample['text_embedding'] = self.text_embeddings_cache[idx]
        
        return sample
    
    def get_all_captions(self) -> List[str]:
        """Get all captions for cache building.
        
        Returns:
            List of caption strings (one per image, randomly selected)
        """
        captions = []
        for img_info in self.images:
            # For caching, use first caption consistently
            captions.append(img_info['captions'][0])
        return captions
    
    def get_image_path(self, idx: int) -> str:
        """Get image file path for visualization."""
        return os.path.join(self.image_dir, self.images[idx]['file_name'])
