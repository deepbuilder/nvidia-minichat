"""
Enhanced data loader for Megatron Core integration.
Provides Megatron-compatible data loading while preserving nanochat's simplicity.
"""

import torch
from collections import deque
from typing import Iterator, Tuple, Optional

# Megatron imports with fallback
try:
    from megatron.core import parallel_state
    MEGATRON_AVAILABLE = True
except ImportError:
    MEGATRON_AVAILABLE = False

# nanochat imports
from nanochat.common import get_dist_info
from nanochat.dataset import parquets_iter_batched
from nanochat.tokenizer import get_tokenizer


def get_megatron_data_parallel_info():
    """Get data parallel information from Megatron Core if available"""
    if MEGATRON_AVAILABLE:
        try:
            dp_rank = parallel_state.get_data_parallel_rank()
            dp_size = parallel_state.get_data_parallel_world_size()
            return True, dp_rank, dp_size
        except:
            pass
    
    # Fallback to standard distributed info
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    return ddp, ddp_rank, ddp_world_size


def megatron_tokenizing_distributed_data_loader(
    B: int, 
    T: int, 
    split: str, 
    tokenizer_threads: int = 4, 
    tokenizer_batch_size: int = 128, 
    device: str = "cuda"
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Enhanced data loader with Megatron Core support.
    
    This loader automatically detects if Megatron's data parallelism is active
    and adapts accordingly, while maintaining compatibility with nanochat's
    existing data pipeline.
    
    Args:
        B: Batch size per device
        T: Sequence length  
        split: 'train' or 'val'
        tokenizer_threads: Number of tokenizer threads
        tokenizer_batch_size: Batch size for tokenizer
        device: Target device for tensors
        
    Returns:
        Iterator yielding (input_ids, labels) tuples
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    
    # Get distributed information (Megatron-aware)
    is_distributed, rank, world_size = get_megatron_data_parallel_info()
    
    needed_tokens = B * T + 1  # +1 for target at last token
    
    # Get tokenizer and BOS token
    tokenizer = get_tokenizer()
    bos_token = tokenizer.get_bos_token_id()
    
    # Token buffer for streaming
    token_buffer = deque()
    
    def document_batches():
        """Infinite iterator over document batches with proper distributed sampling"""
        while True:
            # Use distributed sampling parameters
            start_rank = rank if is_distributed else 0
            step_size = world_size if is_distributed else 1
            
            for batch in parquets_iter_batched(split=split, start=start_rank, step=step_size):
                # Process in smaller tokenizer batches
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i:i+tokenizer_batch_size]
    
    batches = document_batches()
    batch_index = 0
    
    while True:
        # Ensure we have enough tokens in buffer
        while len(token_buffer) < needed_tokens:
            try:
                # Get next batch of documents
                doc_batch = next(batches)
                
                # Tokenize documents
                for text in doc_batch:
                    tokens = tokenizer.encode(text, special_tokens="all")
                    
                    # Add BOS token at beginning of document
                    token_buffer.extend([bos_token] + tokens)
                    
                batch_index += 1
                
            except StopIteration:
                # This shouldn't happen with infinite iterator, but handle gracefully
                print(f"Warning: StopIteration in data loader at batch {batch_index}")
                break
        
        if len(token_buffer) < needed_tokens:
            # Not enough tokens, break out of infinite loop
            print(f"Warning: Insufficient tokens in buffer: {len(token_buffer)} < {needed_tokens}")
            break
        
        # Extract tokens for this batch
        batch_tokens = []
        for _ in range(needed_tokens):
            batch_tokens.append(token_buffer.popleft())
        
        # Convert to tensors and split into input/target
        batch_tensor = torch.tensor(batch_tokens, dtype=torch.long)
        
        # Reshape into batch format
        batch_tensor = batch_tensor.view(B, T + 1)
        
        # Split into inputs (x) and targets (y)
        x = batch_tensor[:, :-1].contiguous()  # [B, T]
        y = batch_tensor[:, 1:].contiguous()   # [B, T]
        
        # Move to device
        x = x.to(device)
        y = y.to(device)
        
        yield x, y


def create_megatron_compatible_dataloader(
    config,  # MegatronTrainingConfig
    split: str = "train",
    device: str = "cuda"
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Create a data loader compatible with both Megatron and nanochat configurations.
    
    Args:
        config: MegatronTrainingConfig instance
        split: 'train' or 'val'
        device: Target device
        
    Returns:
        Iterator yielding batched tensors
    """
    
    # Calculate effective batch size considering gradient accumulation
    effective_batch_size = config.device_batch_size
    
    # Create the enhanced data loader
    return megatron_tokenizing_distributed_data_loader(
        B=effective_batch_size,
        T=config.max_seq_len,
        split=split,
        device=device
    )


class MegatronDataIterator:
    """
    Wrapper class for Megatron-style data iteration.
    Provides additional utilities for multi-node training.
    """
    
    def __init__(
        self, 
        config, 
        split: str = "train",
        device: str = "cuda",
        consume_samples: int = 0
    ):
        self.config = config
        self.split = split
        self.device = device
        self.consume_samples = consume_samples
        
        # Create the underlying data loader
        self.data_loader = create_megatron_compatible_dataloader(config, split, device)
        
        # Skip samples if resuming from checkpoint
        if consume_samples > 0:
            print(f"Skipping {consume_samples} samples for checkpoint resume...")
            for _ in range(consume_samples):
                try:
                    next(self.data_loader)
                except StopIteration:
                    break
        
        self.samples_consumed = consume_samples
    
    def __iter__(self):
        return self
    
    def __next__(self):
        try:
            batch = next(self.data_loader)
            self.samples_consumed += 1
            return batch
        except StopIteration:
            # Reset the iterator for infinite training
            self.data_loader = create_megatron_compatible_dataloader(
                self.config, self.split, self.device
            )
            batch = next(self.data_loader)
            self.samples_consumed += 1
            return batch
    
    def get_consumed_samples(self) -> int:
        """Return number of samples consumed so far"""
        return self.samples_consumed
    
    def state_dict(self) -> dict:
        """Return state dict for checkpointing"""
        return {
            'consumed_samples': self.samples_consumed,
            'split': self.split,
        }
    
    def load_state_dict(self, state_dict: dict):
        """Load state dict from checkpoint"""
        self.consume_samples = state_dict.get('consumed_samples', 0)
        self.split = state_dict.get('split', 'train')


def get_data_loader_for_config(
    config, 
    split: str = "train", 
    device: str = "cuda",
    consume_samples: int = 0,
    use_megatron_iterator: bool = True
):
    """
    Factory function to create appropriate data loader based on configuration.
    
    Args:
        config: Training configuration (MegatronTrainingConfig or similar)
        split: Data split to use
        device: Target device
        consume_samples: Number of samples to skip (for checkpoint resume)
        use_megatron_iterator: Whether to use MegatronDataIterator wrapper
        
    Returns:
        Data loader iterator
    """
    
    if use_megatron_iterator:
        return MegatronDataIterator(
            config=config,
            split=split,
            device=device,
            consume_samples=consume_samples
        )
    else:
        # Use simple data loader (backward compatibility)
        from nanochat.dataloader import tokenizing_distributed_data_loader
        return tokenizing_distributed_data_loader(
            B=config.device_batch_size,
            T=config.max_seq_len,
            split=split,
            device=device
        )


# Backward compatibility: expose the original function
tokenizing_distributed_data_loader = megatron_tokenizing_distributed_data_loader