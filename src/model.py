"""CLIP-style model components."""

import torch
import torch.nn as nn
from torchvision import models
from transformers import CLIPTextModel, CLIPTokenizer
from typing import List, Tuple, Optional, Union


class CLIPImageEncoder(nn.Module):
    """ResNet50-based image encoder with projection head."""
    
    def __init__(
        self,
        embedding_dim: int = 512,
        resnet_feature_dim: int = 2048,
        hidden_dim: int = 1024,
        use_dropout: bool = False,
        dropout_rate: float = 0.1,
        use_layer_norm: bool = False
    ) -> None:
        """Initialize the image encoder.
        
        Args:
            embedding_dim: Output embedding dimension (CLIP space)
            resnet_feature_dim: ResNet50 feature dimension
            hidden_dim: Hidden layer dimension in projection head
            use_dropout: Whether to use dropout
            dropout_rate: Dropout rate
            use_layer_norm: Whether to use layer normalization
        """
        super().__init__()
        
        # Load pretrained ResNet50
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # Remove the final classification layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        
        # Projection head: 2048 -> 1024 -> 512
        layers: List[nn.Module] = []
        
        # First layer
        layers.append(nn.Linear(resnet_feature_dim, hidden_dim))
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.GELU())
        if use_dropout:
            layers.append(nn.Dropout(dropout_rate))
        
        # Second layer
        layers.append(nn.Linear(hidden_dim, embedding_dim))
        if use_layer_norm:
            layers.append(nn.LayerNorm(embedding_dim))
        
        self.projection_head = nn.Sequential(*layers)
        
        # Initialize weights for projection head
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize weights for the projection head."""
        for m in self.projection_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            images: Batch of images [B, 3, 224, 224]
            
        Returns:
            L2-normalized embeddings [B, embedding_dim]
        """
        # Extract features using ResNet backbone
        features = self.backbone(images)  # [B, 2048, 1, 1]
        features = features.flatten(1)     # [B, 2048]
        
        # Project to CLIP embedding space
        embeddings = self.projection_head(features)  # [B, 512]
        
        # L2 normalize
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        
        return embeddings


class CLIPStyleModel(nn.Module):
    """CLIP-style model combining frozen text encoder and trainable image encoder."""
    
    def __init__(
        self,
        clip_model_name: str,
        embedding_dim: int = 512,
        resnet_feature_dim: int = 2048,
        hidden_dim: int = 1024,
        use_dropout: bool = False,
        dropout_rate: float = 0.1,
        use_layer_norm: bool = False,
        device: Union[str, torch.device] = 'cuda'
    ) -> None:
        """Initialize the CLIP-style model.
        
        Args:
            clip_model_name: HuggingFace CLIP model name
            embedding_dim: Embedding dimension
            resnet_feature_dim: ResNet feature dimension
            hidden_dim: Hidden dimension in projection head
            use_dropout: Whether to use dropout
            dropout_rate: Dropout rate
            use_layer_norm: Whether to use layer normalization
            device: Device to place models on
        """
        super().__init__()
        
        self.device = device
        
        # Load frozen CLIP text encoder
        self.tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
        self.text_encoder = CLIPTextModel.from_pretrained(clip_model_name)
        
        # Freeze all text encoder parameters
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        self.text_encoder.eval()
        
        # Trainable image encoder
        self.image_encoder = CLIPImageEncoder(
            embedding_dim=embedding_dim,
            resnet_feature_dim=resnet_feature_dim,
            hidden_dim=hidden_dim,
            use_dropout=use_dropout,
            dropout_rate=dropout_rate,
            use_layer_norm=use_layer_norm
        )
    
    def encode_text(self, captions: List[str]) -> torch.Tensor:
        """Encode text captions.
        
        Args:
            captions: List of caption strings
            
        Returns:
            L2-normalized text embeddings [B, embedding_dim]
        """
        # Tokenize
        inputs = self.tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt"
        ).to(self.device)
        
        # Get text embeddings (frozen encoder)
        with torch.no_grad():
            outputs = self.text_encoder(**inputs)
            text_embeddings = outputs.pooler_output
        
        # L2 normalize
        text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
        
        return text_embeddings
    
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images.
        
        Args:
            images: Batch of images [B, 3, 224, 224]
            
        Returns:
            L2-normalized image embeddings [B, embedding_dim]
        """
        return self.image_encoder(images)
    
    def forward(
        self, 
        images: torch.Tensor, 
        text_embeddings: Optional[torch.Tensor] = None, 
        captions: Optional[List[str]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            images: Batch of images [B, 3, 224, 224]
            text_embeddings: Optional pre-computed text embeddings [B, embedding_dim]
            captions: Optional list of caption strings (if text_embeddings not provided)
            
        Returns:
            image_embeddings: [B, embedding_dim]
            text_embeddings: [B, embedding_dim]
        """
        # Encode images
        image_embeddings = self.encode_image(images)
        
        # Get text embeddings
        if text_embeddings is None:
            if captions is None:
                raise ValueError("Either text_embeddings or captions must be provided")
            text_embeddings = self.encode_text(captions)
        
        return image_embeddings, text_embeddings


class InfoNCELoss(nn.Module):
    """InfoNCE (NT-Xent) contrastive loss for CLIP."""
    
    def __init__(self, temperature: float = 0.07) -> None:
        """Initialize the loss.
        
        Args:
            temperature: Temperature parameter for scaling similarities
        """
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, image_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        """Compute InfoNCE loss.
        
        Args:
            image_embeddings: [B, D] normalized image embeddings
            text_embeddings: [B, D] normalized text embeddings
            
        Returns:
            loss: Scalar loss value
        """
        batch_size = image_embeddings.shape[0]
        
        # Compute similarity matrix: [B, B]
        logits = torch.matmul(image_embeddings, text_embeddings.t()) / self.temperature
        
        # Labels: diagonal elements are positives
        labels = torch.arange(batch_size, device=image_embeddings.device)
        
        # Loss in both directions (image-to-text and text-to-image)
        loss_i2t = self.criterion(logits, labels)
        loss_t2i = self.criterion(logits.t(), labels)
        
        # Average both directions
        loss = (loss_i2t + loss_t2i) / 2
        
        return loss
