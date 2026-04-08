import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class MoE_predictor(nn.Module):
    """Mixture of Experts (MoE) predictor for text-to-image and image-to-text tasks.

    This model uses a gating mechanism to select top-k experts and combines their outputs
    for task-specific predictions, supporting both L2 and contrastive learning objectives.

    Args:
        num_experts (int): Number of expert networks.
        image_dim (int): Dimension of image features.
        text_dim (int): Dimension of text features.
        hidden_size (int, optional): Size of hidden layers. Defaults to 256.
        k (int, optional): Number of top experts to select. Defaults to 2.
        dropout (float, optional): Dropout probability. Defaults to 0.0.
    """

    def __init__(self, num_experts: int, image_dim: int, text_dim: int,
                 hidden_size: int = 256, k: int = 2, dropout: float = 0.0):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.hidden_size = hidden_size

        # Layer normalization
        self.l2_norm = nn.LayerNorm(hidden_size)
        self.cl_norm = nn.LayerNorm(hidden_size)

        # Expert networks
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.Dropout(dropout)
            ) for _ in range(num_experts)
        ])

        self.gate = nn.Linear(hidden_size, num_experts)

        # Task-specific embeddings
        self.image_embed = nn.Linear(image_dim, hidden_size, bias=True)
        self.text_embed = nn.Linear(text_dim, hidden_size, bias=True)

        # L2 prediction heads
        self.text_to_image = nn.Linear(hidden_size, image_dim, bias=True)
        self.image_to_text = nn.Linear(hidden_size, text_dim, bias=True)

        # Contrastive learning heads
        self.cl_text_to_image = nn.Linear(hidden_size, hidden_size, bias=True)
        self.cl_image_to_text = nn.Linear(hidden_size, hidden_size, bias=True)

        # Task embeddings
        self.cl_task_embedding = nn.Parameter(torch.empty(1, 1, hidden_size))
        self.l2_task_embedding = nn.Parameter(torch.empty(1, 1, hidden_size))

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize weights using Kaiming uniform initialization."""

        def init_linear(layer: nn.Module) -> None:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

        # Initialize experts
        for expert in self.experts:
            expert.apply(init_linear)

        # Initialize other linear layers
        for module in [self.gate, self.image_embed, self.text_embed,
                       self.text_to_image, self.image_to_text,
                       self.cl_text_to_image, self.cl_image_to_text]:
            init_linear(module)

        # Initialize task embeddings
        nn.init.kaiming_uniform_(self.cl_task_embedding, nonlinearity='relu')
        nn.init.kaiming_uniform_(self.l2_task_embedding, nonlinearity='relu')

    def forward(
        self,
        x: torch.Tensor,
        task: str,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the MoE predictor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, input_dim).
            task (str): Task type, either 'text2image' or 'image2text'.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: 
                - L2 outputs
                - Contrastive learning outputs
                - Total auxiliary loss (load balancing loss)
        Raises:
            ValueError: If task is not 'text2image' or 'image2text'.
        """
        # Apply task-specific embedding
        x = F.gelu(self._apply_task_embedding(x, task))

        # Expand task embeddings
        l2_task_emb = self.l2_task_embedding.expand(x.shape[0], x.shape[1], -1)
        cl_task_emb = self.cl_task_embedding.expand(x.shape[0], x.shape[1], -1)

        l2_input = x + l2_task_emb
        cl_input = x + cl_task_emb

        # Process through MoE and normalization
        # Now _forward_moe returns (output, aux_loss)
        l2_output, l2_aux_loss = self._forward_moe(l2_input, mask=mask)
        l2_output = self.l2_norm(l2_output)
        l2_output = F.gelu(l2_output) + l2_input

        cl_output, cl_aux_loss = self._forward_moe(cl_input, mask=mask)
        cl_output = self.cl_norm(cl_output)
        cl_output = F.gelu(cl_output) + cl_input

        # Apply task-specific output heads
        l2_result, cl_result = self._apply_task_output(l2_output, cl_output, task)

        if mask is not None:
            expanded_mask = mask.unsqueeze(-1).to(l2_result.dtype)
            l2_result = l2_result * expanded_mask
            cl_result = cl_result * expanded_mask

        # Combine auxiliary losses
        total_aux_loss = l2_aux_loss + cl_aux_loss

        return l2_result, cl_result, total_aux_loss

    def _forward_moe(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mixture of Experts forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, hidden_size).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                - Combined output from selected experts.
                - Auxiliary loss for load balancing.
        """
        if mask is None:
            token_mask = torch.ones(x.shape[:2], device=x.device, dtype=x.dtype)
        else:
            token_mask = mask.to(device=x.device, dtype=x.dtype)

        gate_output = self.gate(x)  # [batch, seq_len, num_experts]

        # --- Load Balancing Loss Calculation ---
        # Calculate Softmax probability for all experts (not just top-k)
        gate_probs = F.softmax(gate_output, dim=-1)  # [batch, seq_len, num_experts]

        # Calculate the average probability assigned to each expert across the batch and sequence
        weighted_probs = gate_probs * token_mask.unsqueeze(-1)
        valid_tokens = token_mask.sum().clamp(min=1.0)
        importance = weighted_probs.sum(dim=(0, 1)) / valid_tokens  # [num_experts]

        # Coefficient of Variation (CV) squared: (std / mean)^2
        # If distribution is uniform, std -> 0, loss -> 0
        std_imp = importance.std()
        mean_imp = importance.mean() + 1e-6  # Avoid division by zero
        aux_loss = (std_imp / mean_imp) ** 2
        # ---------------------------------------

        topk_values, topk_indices = torch.topk(gate_probs, self.k, dim=-1)
        topk_values = topk_values * token_mask.unsqueeze(-1)
        topk_values = topk_values / topk_values.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        # Sparse dispatch: each expert only processes the tokens routed to it.
        result = torch.zeros_like(x)
        for expert_idx, expert in enumerate(self.experts):
            expert_weights = (topk_values * (topk_indices == expert_idx).to(topk_values.dtype)).sum(dim=-1)
            selected_mask = expert_weights > 0
            if not selected_mask.any():
                continue

            expert_input = x[selected_mask]
            expert_output = expert(expert_input)
            result[selected_mask] += expert_output * expert_weights[selected_mask].unsqueeze(-1)

        return result, aux_loss

    def _apply_task_embedding(self, x: torch.Tensor, task: str) -> torch.Tensor:
        """Apply task-specific embedding to input."""
        if task == 'text2image':
            return self.text_embed(x)
        elif task == 'image2text':
            return self.image_embed(x)
        else:
            raise ValueError(f"Invalid task: {task}. Expected 'text2image' or 'image2text'.")

    def _apply_task_output(self, l2_output: torch.Tensor, cl_output: torch.Tensor,
                           task: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply task-specific output heads."""
        if task == 'text2image':
            return self.text_to_image(l2_output), self.cl_text_to_image(cl_output)
        elif task == 'image2text':
            return self.image_to_text(l2_output), self.cl_image_to_text(cl_output)
        else:
            raise ValueError(f"Invalid task: {task}. Expected 'text2image' or 'image2text'.")
