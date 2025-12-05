"""Configuration file for CLIP-style model training."""

import torch
from typing import List, Tuple, Optional

class Config:
    """Configuration for CLIP-style training on COCO 2014."""
    
    # =========================================================================
    # Dataset Paths
    # =========================================================================
    COCO_ROOT: str = "/home/talderson/.cache/kagglehub/datasets/jeffaudi/coco-2014-dataset-for-yolov3/versions/4/coco2014"
    TRAIN_IMAGES: str = f"{COCO_ROOT}/images/train2014"
    VAL_IMAGES: str = f"{COCO_ROOT}/images/val2014"
    TRAIN_CAPTIONS: str = f"{COCO_ROOT}/annotations/captions_train2014.json"
    VAL_CAPTIONS: str = f"{COCO_ROOT}/annotations/captions_val2014.json"
    
    # =========================================================================
    # Cache Settings
    # =========================================================================
    CACHE_DIR: str = "./cache"
    TRAIN_CACHE: str = f"{CACHE_DIR}/train_text_embeddings.pt"
    VAL_CACHE: str = f"{CACHE_DIR}/val_text_embeddings.pt"
    
    # =========================================================================
    # Model Architecture
    # =========================================================================
    CLIP_MODEL_NAME: str = "openai/clip-vit-base-patch32"
    EMBEDDING_DIM: int = 512
    RESNET_FEATURE_DIM: int = 2048
    PROJECTION_HIDDEN_DIM: int = 1024
    
    # =========================================================================
    # Image Preprocessing (CLIP Normalization)
    # =========================================================================
    IMAGE_SIZE: int = 224
    CLIP_MEAN: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
    
    # =========================================================================
    # Training Hyperparameters
    # =========================================================================
    BATCH_SIZE: int = 78
    NUM_EPOCHS: int = 10
    LEARNING_RATE: float = 5e-5
    WEIGHT_DECAY: float = 0.05
    WARMUP_EPOCHS: int = 1
    TEMPERATURE: float = 0.07
    GRAD_CLIP_NORM: float = 1.0  # Gradient clipping threshold
    
    # =========================================================================
    # Data Limits (None = use all data)
    # =========================================================================
    MAX_TRAIN_SAMPLES: Optional[int] = None
    MAX_VAL_SAMPLES: Optional[int] = None
    
    # =========================================================================
    # Logging and Checkpoints
    # =========================================================================
    LOG_INTERVAL: int = 100
    CHECKPOINT_DIR: str = "./checkpoints"
    LOG_DIR: str = "./logs"
    RESULTS_DIR: str = "./results"
    
    # =========================================================================
    # Evaluation Settings
    # =========================================================================
    RECALL_K_VALUES: List[int] = [1, 5, 10]
    NUM_RETRIEVAL_EXAMPLES: int = 5
    
    # =========================================================================
    # Ablation / Experiment Settings
    # =========================================================================
    USE_DATA_AUGMENTATION: bool = True
    USE_DROPOUT: bool = True
    DROPOUT_RATE: float = 0.3
    USE_LAYER_NORM: bool = True
    FREEZE_BACKBONE_EPOCHS: int = 10 # Number of epochs to freeze backbone
    
    # =========================================================================
    # Hardware
    # =========================================================================
    DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS: int = 4
    PIN_MEMORY: bool = True
