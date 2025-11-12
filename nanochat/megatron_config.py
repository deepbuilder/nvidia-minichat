"""
Megatron Core configuration for nanochat.
Bridges nanochat's simple configuration with Megatron's distributed training capabilities.
"""

import os
from dataclasses import dataclass
from typing import Optional

from nanochat.common import autodetect_device_type

@dataclass
class MegatronParallelismConfig:
    """Parallelism strategy configuration for Megatron Core"""
    
    # Basic parallelism dimensions
    tensor_model_parallel_size: int = 1  # TP: split layers across GPUs
    pipeline_model_parallel_size: int = 1  # PP: split model depth across GPUs
    context_parallel_size: int = 1  # CP: split sequence length across GPUs
    expert_model_parallel_size: int = 1  # EP: for MoE models
    data_parallel_size: int = -1  # DP: computed automatically
    
    # Advanced parallelism settings
    virtual_pipeline_model_parallel_size: Optional[int] = None  # For better load balancing
    sequence_parallel: bool = False  # Enable sequence parallelism (recommended with TP > 1)
    
    def validate_parallelism(self, world_size: int):
        """Validate that parallelism settings are compatible with available GPUs"""
        total_model_parallel = (self.tensor_model_parallel_size * 
                               self.pipeline_model_parallel_size * 
                               self.context_parallel_size *
                               self.expert_model_parallel_size)
        
        if world_size % total_model_parallel != 0:
            raise ValueError(
                f"World size {world_size} must be divisible by total model parallel size "
                f"{total_model_parallel} (TP={self.tensor_model_parallel_size} * "
                f"PP={self.pipeline_model_parallel_size} * CP={self.context_parallel_size} * "
                f"EP={self.expert_model_parallel_size})"
            )
        
        self.data_parallel_size = world_size // total_model_parallel
        
        # Auto-enable sequence parallel when using tensor parallelism
        if self.tensor_model_parallel_size > 1:
            self.sequence_parallel = True
        
        return self

@dataclass 
class MegatronOptimizationConfig:
    """Performance optimization settings for Megatron Core"""
    
    # Mixed precision
    use_fp16: bool = False
    use_bf16: bool = True  # Recommended for H100
    use_fp8: bool = False  # Requires H100/Ada/Blackwell
    
    # Memory optimizations
    recompute_activations: bool = False  # Gradient checkpointing
    recompute_granularity: str = "selective"  # "full", "selective"
    
    # Communication optimizations  
    overlap_grad_reduce: bool = True  # Overlap gradient reduction with computation
    overlap_param_gather: bool = False  # Overlap parameter gathering
    use_distributed_optimizer: bool = False  # Distribute optimizer state
    
    # Attention optimizations
    use_flash_attention: bool = True  # Memory-efficient attention
    attention_backend: str = "cudnn_flash_te"  # "flash", "cudnn_flash_te"
    
    # Data parallelism strategy
    data_parallel_sharding_strategy: str = "no_shard"  # "no_shard", "optim", "optim_grads", "optim_grads_params"

@dataclass
class MegatronModelConfig:
    """Model architecture configuration compatible with nanochat GPT"""
    
    # Core architecture (from nanochat)
    sequence_len: int = 2048
    vocab_size: int = 65536  # nanochat's rustbpe vocab size
    n_layer: int = 20  # depth parameter from nanochat
    n_head: int = 20  # adjusted for better divisibility
    n_kv_head: int = 20  # Multi-Query Attention support
    n_embd: int = 1280  # hidden size
    
    # nanochat-specific features
    rotary_embedding: bool = True
    qk_norm: bool = True
    untied_embeddings: bool = True  # separate token embedding and lm_head
    activation_func: str = "relu_squared"  # nanochat uses relu^2
    
    # Megatron Core specific
    ffn_hidden_size: int = None  # Computed as 4 * n_embd if None
    normalization: str = "RMSNorm"
    bias: bool = False  # nanochat doesn't use bias
    
    def __post_init__(self):
        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = 4 * self.n_embd
        
        # Ensure head dimensions are compatible
        assert self.n_embd % self.n_head == 0, f"n_embd {self.n_embd} must be divisible by n_head {self.n_head}"
        assert self.n_head % self.n_kv_head == 0, f"n_head {self.n_head} must be divisible by n_kv_head {self.n_kv_head}"

@dataclass
class MegatronTrainingConfig:
    """Complete training configuration for Megatron Core"""
    
    # Model configuration
    model: MegatronModelConfig
    
    # Parallelism configuration
    parallelism: MegatronParallelismConfig
    
    # Optimization configuration  
    optimization: MegatronOptimizationConfig
    
    # Training hyperparameters (preserve nanochat semantics)
    device_batch_size: int = 32  # per-device batch size
    total_batch_size: int = 524288  # total tokens per batch
    max_seq_len: int = 2048  # maximum sequence length
    
    # Learning rates (from nanochat)
    embedding_lr: float = 0.2
    unembedding_lr: float = 0.004
    weight_decay: float = 0.0
    matrix_lr: float = 0.02  # for Muon optimizer
    grad_clip: float = 1.0
    
    # Training schedule
    num_iterations: int = -1
    target_flops: float = -1.0
    target_param_data_ratio: int = 20  # Chinchilla ratio
    
    # Device and runtime
    device_type: str = ""  # auto-detected
    seed: int = 42
    
    # Distributed settings
    use_megatron_core: bool = True
    
    def __post_init__(self):
        if self.device_type == "":
            self.device_type = autodetect_device_type()
        
        # Compute gradient accumulation steps
        world_size = (self.parallelism.tensor_model_parallel_size * 
                     self.parallelism.pipeline_model_parallel_size *
                     self.parallelism.context_parallel_size *
                     self.parallelism.expert_model_parallel_size *
                     self.parallelism.data_parallel_size)
        
        if world_size <= 0:
            # This will be computed later when we know actual world size
            world_size = 1
        
        tokens_per_device_batch = self.device_batch_size * self.max_seq_len
        tokens_per_global_batch = tokens_per_device_batch * world_size
        self.gradient_accumulation_steps = max(1, self.total_batch_size // tokens_per_global_batch)

def create_default_config(depth: int = 20, world_size: int = 1, use_4_nodes: bool = False) -> MegatronTrainingConfig:
    """Create a default configuration for nanochat with Megatron Core"""
    
    # Model scaling based on depth (nanochat convention)
    if depth == 20:  # d20 - 561M params
        n_embd = 1280
        n_layer = 20
        n_head = 20
    elif depth == 26:  # d26 - ~1.9B params  
        n_embd = 1664
        n_layer = 26
        n_head = 26
    elif depth == 32:  # d32 - larger model
        n_embd = 2048
        n_layer = 32
        n_head = 32
    else:
        # Generic scaling
        n_embd = depth * 64
        n_layer = depth
        n_head = depth
    
    model_config = MegatronModelConfig(
        n_layer=n_layer,
        n_head=n_head,
        n_kv_head=n_head,  # Full attention for now
        n_embd=n_embd,
        sequence_len=2048,
        vocab_size=65536
    )
    
    # Parallelism strategy for 4 nodes (32 GPUs total)
    if use_4_nodes and world_size >= 16:
        if world_size == 32:  # 4 nodes * 8 GPUs
            # Optimal for 561M model on 32 H100s
            parallelism_config = MegatronParallelismConfig(
                tensor_model_parallel_size=2,  # Split attention/FFN across 2 GPUs
                pipeline_model_parallel_size=2,  # Split 20 layers across 2 pipeline stages
                context_parallel_size=1,  # No context parallelism for 2K sequence
                data_parallel_size=8  # 32 / (2*2) = 8 data parallel groups
            )
        else:
            # Conservative fallback
            parallelism_config = MegatronParallelismConfig(
                tensor_model_parallel_size=min(2, world_size // 8),
                pipeline_model_parallel_size=min(2, world_size // 4),
                context_parallel_size=1
            )
    else:
        # Single node or smaller configurations
        parallelism_config = MegatronParallelismConfig(
            tensor_model_parallel_size=min(2, world_size) if world_size >= 4 else 1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1
        )
    
    parallelism_config.validate_parallelism(world_size)
    
    # Optimization configuration optimized for H100s
    optimization_config = MegatronOptimizationConfig(
        use_bf16=True,  # Best for H100
        use_fp8=False,  # Start conservative, enable later
        recompute_activations=world_size >= 16,  # Use for multi-node to save memory
        overlap_grad_reduce=True,
        use_flash_attention=True,
        attention_backend="cudnn_flash_te"
    )
    
    return MegatronTrainingConfig(
        model=model_config,
        parallelism=parallelism_config,
        optimization=optimization_config,
        device_batch_size=32 if world_size <= 8 else 16,  # Reduce batch size for multi-node
        total_batch_size=524288,  # Keep nanochat's batch size
        max_seq_len=2048
    )