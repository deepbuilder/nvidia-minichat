"""
Megatron Core training script for nanochat.
Enhanced version of base_train.py that leverages Megatron's distributed training capabilities.

Run as:
torchrun --nproc_per_node=8 -m scripts.megatron_train --depth=20

Multi-node example (4 nodes, 32 GPUs total):
torchrun --nnodes=4 --nproc_per_node=8 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    -m scripts.megatron_train --depth=20 --use_4_nodes=True

Single node compatibility:
python -m scripts.megatron_train --depth=20 --tensor_model_parallel_size=1
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import time
import math
from contextlib import nullcontext
from typing import Optional

import wandb
import torch
import torch.distributed as dist

# Megatron Core imports (with fallback)
try:
    from megatron.core import parallel_state
    from megatron.core.optimizer import DistributedOptimizer, OptimizerConfig
    from megatron.core.utils import init_distributed
    MEGATRON_AVAILABLE = True
except ImportError:
    print("Warning: Megatron Core not available. Falling back to standard PyTorch distributed training.")
    MEGATRON_AVAILABLE = False

# nanochat imports
from nanochat.gpt import GPT, GPTConfig
from nanochat.dataloader import tokenizing_distributed_data_loader
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine
from nanochat.megatron_config import create_default_config, MegatronTrainingConfig
from nanochat.megatron_bridge import NanoChatMegatronBridge, MEGATRON_AVAILABLE as BRIDGE_AVAILABLE

print_banner()

# -----------------------------------------------------------------------------
# Enhanced configuration with Megatron support
run = "dummy" # wandb run name default
device_type = "" # auto-detect

# Model architecture  
depth = 20
max_seq_len = 2048

# Training horizon
num_iterations = -1
target_flops = -1.0
target_param_data_ratio = 20

# Basic optimization (preserved from nanochat)
device_batch_size = 32
total_batch_size = 524288
embedding_lr = 0.2
unembedding_lr = 0.004
weight_decay = 0.0
matrix_lr = 0.02
grad_clip = 1.0

# Megatron-specific settings
use_megatron = True  # Enable Megatron Core training
tensor_model_parallel_size = 1  # TP size
pipeline_model_parallel_size = 1  # PP size
context_parallel_size = 1  # CP size
use_4_nodes = False  # Enable 4-node optimizations
use_fp8 = False  # Enable FP8 training (H100 only)
use_flash_attention = True  # Use optimized attention
recompute_activations = False  # Gradient checkpointing

# Evaluation settings (preserved from nanochat)
eval_tokens = 32768
eval_iters = 64
core_metric_every = 500
log_info_every = 50
save_checkpoint_every = 5000

# -----------------------------------------------------------------------------

def setup_megatron_distributed(world_size: int, rank: int, config: MegatronTrainingConfig):
    """Initialize Megatron's distributed state"""
    if not MEGATRON_AVAILABLE:
        return False
    
    try:
        # Initialize Megatron parallel state
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=config.parallelism.tensor_model_parallel_size,
            pipeline_model_parallel_size=config.parallelism.pipeline_model_parallel_size,
            context_parallel_size=config.parallelism.context_parallel_size,
            expert_model_parallel_size=config.parallelism.expert_model_parallel_size,
        )
        
        print0(f"Initialized Megatron parallelism: TP={config.parallelism.tensor_model_parallel_size}, "
               f"PP={config.parallelism.pipeline_model_parallel_size}, "
               f"CP={config.parallelism.context_parallel_size}, "
               f"DP={config.parallelism.data_parallel_size}")
        
        return True
    except Exception as e:
        print0(f"Failed to initialize Megatron distributed: {e}")
        return False

def create_model_and_optimizer(config: MegatronTrainingConfig, device_type: str):
    """Create model and optimizer, with Megatron Core support"""
    
    if config.use_megatron_core and BRIDGE_AVAILABLE:
        print0("Creating Megatron Core model...")
        
        # Create Megatron model via bridge
        bridge = NanoChatMegatronBridge(config)
        
        # Handle pipeline parallelism
        if config.parallelism.pipeline_model_parallel_size > 1:
            # For pipeline parallelism, we need to determine pre/post process
            pp_rank = parallel_state.get_pipeline_model_parallel_rank()
            pp_size = parallel_state.get_pipeline_model_parallel_world_size()
            
            pre_process = pp_rank == 0
            post_process = pp_rank == pp_size - 1
        else:
            pre_process = post_process = True
        
        model = bridge.create_megatron_model(pre_process=pre_process, post_process=post_process)
        model = model.to(device_type)
        
        # Create optimizer config for Megatron
        optim_config = OptimizerConfig(
            lr=config.matrix_lr,
            weight_decay=config.weight_decay,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_eps=1e-8,
        )
        
        # Use distributed optimizer if configured
        if config.optimization.use_distributed_optimizer:
            optimizer = DistributedOptimizer(
                optim_config,
                model.parameters(),
                use_distributed_optimizer=True,
            )
        else:
            # Fallback to standard optimizer
            from nanochat.muon import Muon
            from nanochat.adamw import AdamW
            
            matrix_params = []
            scalar_params = []
            
            for name, param in model.named_parameters():
                if param.ndim >= 2:
                    matrix_params.append(param)
                else:
                    scalar_params.append(param)
            
            optimizers = [
                Muon(matrix_params, lr=config.matrix_lr),
                AdamW(scalar_params, lr=config.embedding_lr, weight_decay=config.weight_decay)
            ]
            optimizer = optimizers
        
    else:
        # Fallback to nanochat's original GPT model
        print0("Creating nanochat GPT model (Megatron Core not available)...")
        
        model_config = GPTConfig(
            sequence_len=config.model.sequence_len,
            vocab_size=config.model.vocab_size,
            n_layer=config.model.n_layer,
            n_head=config.model.n_head,
            n_kv_head=config.model.n_kv_head,
            n_embd=config.model.n_embd
        )
        
        model = GPT(model_config)
        model = model.to(device_type)
        
        # Use nanochat's original optimizers
        from nanochat.muon import Muon, DistMuon
        from nanochat.adamw import AdamW, DistAdamW
        from nanochat.common import get_dist_info
        
        ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
        
        matrix_params = []
        scalar_params = []
        
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                matrix_params.append(param)
            else:
                scalar_params.append(param)
        
        if ddp:
            optimizers = [
                DistMuon(matrix_params, lr=config.matrix_lr, world_size=ddp_world_size),
                DistAdamW(scalar_params, lr=config.embedding_lr, weight_decay=config.weight_decay, world_size=ddp_world_size)
            ]
        else:
            optimizers = [
                Muon(matrix_params, lr=config.matrix_lr),
                AdamW(scalar_params, lr=config.embedding_lr, weight_decay=config.weight_decay)
            ]
        
        optimizer = optimizers
    
    return model, optimizer

def train_step(model, optimizer, data_loader, device_type, config: MegatronTrainingConfig, scaler=None):
    """Single training step with Megatron Core or nanochat compatibility"""
    
    # Get batch
    x, y = next(data_loader)
    x, y = x.to(device_type), y.to(device_type)
    
    # Forward pass
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16 if config.optimization.use_bf16 else torch.float16, 
                       enabled=config.optimization.use_bf16 or config.optimization.use_fp16):
        
        if config.use_megatron_core and BRIDGE_AVAILABLE:
            # Megatron Core forward pass
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]  # Handle pipeline parallelism output
            
            # Calculate loss
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), 
                y.view(-1), 
                ignore_index=-1
            )
        else:
            # Standard nanochat forward pass
            logits, loss = model(x, targets=y, return_loss=True)
    
    # Backward pass
    if scaler is not None:
        scaler.scale(loss).backward()
        
        # Clip gradients
        if config.grad_clip > 0:
            scaler.unscale_(optimizer if not isinstance(optimizer, list) else optimizer[0])
            if isinstance(optimizer, list):
                for opt in optimizer:
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in opt.param_groups for p in group['params']], 
                        config.grad_clip
                    )
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        
        # Optimizer step
        if isinstance(optimizer, list):
            for opt in optimizer:
                scaler.step(opt)
        else:
            scaler.step(optimizer)
        
        scaler.update()
    else:
        loss.backward()
        
        # Clip gradients
        if config.grad_clip > 0:
            if isinstance(optimizer, list):
                for opt in optimizer:
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in opt.param_groups for p in group['params']], 
                        config.grad_clip
                    )
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        
        # Optimizer step
        if isinstance(optimizer, list):
            for opt in optimizer:
                opt.step()
        else:
            optimizer.step()
    
    # Zero gradients
    if isinstance(optimizer, list):
        for opt in optimizer:
            opt.zero_grad()
    else:
        optimizer.zero_grad()
    
    return loss.item()

def main():
    global use_megatron, tensor_model_parallel_size, pipeline_model_parallel_size
    global context_parallel_size, use_4_nodes, depth, device_batch_size, total_batch_size
    global num_iterations, use_fp8, use_flash_attention, recompute_activations
    
    # Parse command line arguments (simple approach for POC)
    import sys
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg.startswith('--'):
            key = arg[2:]
            if i + 1 < len(args) and not args[i + 1].startswith('--'):
                value = args[i + 1]
                # Set globals based on arguments
                if key == 'depth':
                    depth = int(value)
                elif key == 'tensor_model_parallel_size':
                    tensor_model_parallel_size = int(value)
                elif key == 'pipeline_model_parallel_size':
                    pipeline_model_parallel_size = int(value)
                elif key == 'context_parallel_size':
                    context_parallel_size = int(value)
                elif key == 'device_batch_size':
                    device_batch_size = int(value)
                elif key == 'total_batch_size':
                    total_batch_size = int(value)
                elif key == 'num_iterations':
                    num_iterations = int(value)
                elif key in ['use_4_nodes', 'use_fp8', 'use_flash_attention', 'recompute_activations']:
                    globals()[key] = value.lower() == 'true'
    
    # Initialize distributed training
    compute_init()
    
    # Get distributed info
    from nanochat.common import get_dist_info
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    
    # Create Megatron configuration
    config = create_default_config(
        depth=depth, 
        world_size=ddp_world_size, 
        use_4_nodes=use_4_nodes
    )
    
    # Override config with command line arguments
    config.parallelism.tensor_model_parallel_size = tensor_model_parallel_size
    config.parallelism.pipeline_model_parallel_size = pipeline_model_parallel_size
    config.parallelism.context_parallel_size = context_parallel_size
    config.device_batch_size = device_batch_size
    config.total_batch_size = total_batch_size
    config.optimization.use_fp8 = use_fp8
    config.optimization.use_flash_attention = use_flash_attention
    config.optimization.recompute_activations = recompute_activations
    config.use_megatron_core = use_megatron
    
    # Validate and finalize parallelism
    config.parallelism.validate_parallelism(ddp_world_size)
    
    print0(f"Training configuration:")
    print0(f"  Model: {config.model.n_layer}L, {config.model.n_embd}H, {config.model.n_head}A")
    print0(f"  Parallelism: TP={config.parallelism.tensor_model_parallel_size}, PP={config.parallelism.pipeline_model_parallel_size}, DP={config.parallelism.data_parallel_size}")
    print0(f"  Optimization: BF16={config.optimization.use_bf16}, FP8={config.optimization.use_fp8}, FlashAttn={config.optimization.use_flash_attention}")
    
    # Setup Megatron distributed if available
    megatron_initialized = False
    if use_megatron and ddp and MEGATRON_AVAILABLE:
        megatron_initialized = setup_megatron_distributed(ddp_world_size, ddp_rank, config)
        if not megatron_initialized:
            print0("Megatron initialization failed, falling back to standard distributed training")
            config.use_megatron_core = False
    
    # Auto-detect device
    if device_type == "":
        device_type_detected = autodetect_device_type()
    else:
        device_type_detected = device_type
    
    device = torch.device(device_type_detected)
    torch.cuda.set_device(ddp_local_rank)
    
    # Create model and optimizer
    model, optimizer = create_model_and_optimizer(config, device_type_detected)
    
    # Setup mixed precision scaler
    scaler = None
    if config.optimization.use_fp16 or config.optimization.use_bf16:
        scaler = torch.cuda.amp.GradScaler(enabled=config.optimization.use_fp16)
    
    # Create data loader
    data_loader = tokenizing_distributed_data_loader(
        B=device_batch_size, 
        T=max_seq_len, 
        split="train",
        device=device_type_detected
    )
    
    # Calculate training iterations
    if num_iterations <= 0:
        # Use nanochat's parameter scaling logic
        num_params = sum(p.numel() for p in model.parameters())
        tokens_needed = num_params * target_param_data_ratio  # Chinchilla scaling
        
        tokens_per_step = config.total_batch_size
        num_iterations = max(1000, int(tokens_needed // tokens_per_step))
        
        print0(f"Auto-calculated iterations: {num_iterations} (for {num_params:,} params, {tokens_needed:,} tokens)")
    
    # Training loop
    print0(f"Starting training for {num_iterations} iterations...")
    
    model.train()
    start_time = time.time()
    
    for iteration in range(num_iterations):
        iter_start_time = time.time()
        
        # Training step
        loss = train_step(model, optimizer, data_loader, device_type_detected, config, scaler)
        
        # Logging
        if iteration % log_info_every == 0:
            iter_time = time.time() - iter_start_time
            tokens_per_sec = config.total_batch_size / iter_time
            
            print0(f"iter {iteration:5d} | loss {loss:.4f} | tokens/sec {tokens_per_sec:.0f} | time {iter_time:.3f}s")
        
        # Checkpointing
        if iteration > 0 and iteration % save_checkpoint_every == 0:
            checkpoint_path = f"{get_base_dir()}/model_{iteration:05d}.pt"
            
            if config.use_megatron_core and BRIDGE_AVAILABLE:
                # Save as nanochat checkpoint for compatibility
                bridge = NanoChatMegatronBridge(config)
                bridge.save_megatron_as_nanochat(model, checkpoint_path)
            else:
                # Standard nanochat checkpoint
                save_checkpoint(model, optimizer, checkpoint_path, iteration)
            
            print0(f"Saved checkpoint: {checkpoint_path}")
    
    # Final save
    final_checkpoint = f"{get_base_dir()}/model_final.pt"
    if config.use_megatron_core and BRIDGE_AVAILABLE:
        bridge = NanoChatMegatronBridge(config)
        bridge.save_megatron_as_nanochat(model, final_checkpoint)
    else:
        save_checkpoint(model, optimizer, final_checkpoint, num_iterations)
    
    total_time = time.time() - start_time
    print0(f"Training completed in {total_time:.2f}s")
    print0(f"Final checkpoint saved: {final_checkpoint}")
    
    # Cleanup
    compute_cleanup()

if __name__ == "__main__":
    main()