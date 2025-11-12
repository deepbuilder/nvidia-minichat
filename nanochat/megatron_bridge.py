"""
Bridge between nanochat GPT and Megatron Core GPT models.
Provides conversion utilities and Megatron-compatible model definitions.
"""

import math
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# Megatron Core imports
try:
    from megatron.core import parallel_state
    from megatron.core.models.gpt import GPTModel as MegatronGPTModel
    from megatron.core.models.gpt.gpt_model import GPTConfig as MegatronGPTConfig
    from megatron.core.transformer.spec import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer import transformer_layer
    from megatron.core.transformer.attention import SelfAttention
    from megatron.core.transformer.mlp import MLP
    from megatron.core.transformer.transformer_layer import TransformerLayer
    from megatron.core.transformer.custom_layers.transformer_engine import (
        TELayerNorm, TELinear, TEColumnParallelLinear, TERowParallelLinear
    )
    MEGATRON_AVAILABLE = True
except ImportError:
    print("Warning: Megatron Core not available. Install with: pip install megatron-core[dev]")
    MEGATRON_AVAILABLE = False

# nanochat imports
from nanochat.gpt import GPT, GPTConfig
from nanochat.megatron_config import MegatronModelConfig, MegatronTrainingConfig


class NanoChatMegatronBridge:
    """Bridge for converting between nanochat GPT and Megatron Core models"""
    
    def __init__(self, config: MegatronTrainingConfig):
        self.config = config
        if not MEGATRON_AVAILABLE:
            raise RuntimeError("Megatron Core is required for the bridge. Install with: pip install megatron-core[dev]")
    
    def create_megatron_transformer_config(self) -> 'TransformerConfig':
        """Create Megatron TransformerConfig from nanochat config"""
        model_cfg = self.config.model
        opt_cfg = self.config.optimization
        
        return TransformerConfig(
            num_layers=model_cfg.n_layer,
            hidden_size=model_cfg.n_embd,
            ffn_hidden_size=model_cfg.ffn_hidden_size,
            num_attention_heads=model_cfg.n_head,
            num_query_groups=model_cfg.n_kv_head,  # For Multi-Query Attention
            max_position_embeddings=model_cfg.sequence_len,
            
            # nanochat-specific features
            use_cpu_initialization=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            bias=model_cfg.bias,
            normalization=model_cfg.normalization,
            activation_func=model_cfg.activation_func,
            
            # Rotary embeddings (nanochat uses these)
            add_position_embedding=False,  # We use rotary instead
            rotary_percent=1.0,  # Use rotary for all head dimensions
            
            # Optimizations
            sequence_parallel=self.config.parallelism.sequence_parallel,
            tensor_model_parallel_size=self.config.parallelism.tensor_model_parallel_size,
            pipeline_model_parallel_size=self.config.parallelism.pipeline_model_parallel_size,
            
            # Mixed precision
            bf16=opt_cfg.use_bf16,
            fp16=opt_cfg.use_fp16,
            fp8=opt_cfg.use_fp8,
            
            # Memory optimizations
            recompute_granularity=opt_cfg.recompute_granularity if opt_cfg.recompute_activations else None,
            
            # Flash attention
            apply_query_key_layer_scaling=model_cfg.qk_norm,
        )
    
    def create_megatron_gpt_config(self) -> 'MegatronGPTConfig':
        """Create Megatron GPT config from nanochat config"""
        transformer_config = self.create_megatron_transformer_config()
        
        return MegatronGPTConfig(
            transformer_config=transformer_config,
            vocab_size=self.config.model.vocab_size,
            max_sequence_length=self.config.model.sequence_len,
            share_embeddings_and_output_weights=not self.config.model.untied_embeddings,
        )
    
    def create_megatron_model(self, pre_process: bool = True, post_process: bool = True) -> 'MegatronGPTModel':
        """Create a Megatron Core GPT model compatible with nanochat architecture"""
        if not MEGATRON_AVAILABLE:
            raise RuntimeError("Megatron Core is not available")
        
        gpt_config = self.create_megatron_gpt_config()
        
        # Create the model with pipeline parallelism support
        return MegatronGPTModel(
            config=gpt_config,
            transformer_layer_spec=self.create_transformer_layer_spec(),
            vocab_size=self.config.model.vocab_size,
            max_sequence_length=self.config.model.sequence_len,
            pre_process=pre_process,
            post_process=post_process,
        )
    
    def create_transformer_layer_spec(self) -> ModuleSpec:
        """Create Megatron transformer layer specification matching nanochat architecture"""
        if not MEGATRON_AVAILABLE:
            raise RuntimeError("Megatron Core is not available")
            
        # Use Transformer Engine for optimal H100 performance
        return ModuleSpec(
            module=TransformerLayer,
            submodules=ModuleSpec(
                self_attention=ModuleSpec(
                    module=SelfAttention,
                    params={"attn_mask_type": "causal"},
                    submodules=ModuleSpec(
                        linear_qkv=TEColumnParallelLinear,
                        core_attention=None,  # Use default
                        linear_proj=TERowParallelLinear,
                    ),
                ),
                mlp=ModuleSpec(
                    module=MLP,
                    submodules=ModuleSpec(
                        linear_fc1=TEColumnParallelLinear,
                        linear_fc2=TERowParallelLinear,
                    ),
                ),
                pre_norm=TELayerNorm if self.config.optimization.use_fp8 else None,
                post_norm=TELayerNorm if self.config.optimization.use_fp8 else None,
            ),
        )
    
    def convert_nanochat_to_megatron_state_dict(self, nanochat_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Convert nanochat GPT state dict to Megatron Core format"""
        megatron_state_dict = {}
        
        # Handle embedding layers
        if 'token_embedding.weight' in nanochat_state_dict:
            megatron_state_dict['embedding.word_embeddings.weight'] = nanochat_state_dict['token_embedding.weight']
        
        # Handle output layer (lm_head)
        if 'lm_head.weight' in nanochat_state_dict:
            megatron_state_dict['output_layer.weight'] = nanochat_state_dict['lm_head.weight']
        
        # Handle transformer layers
        for layer_idx in range(self.config.model.n_layer):
            nano_prefix = f'transformer.h.{layer_idx}'
            mega_prefix = f'decoder.layers.{layer_idx}'
            
            # Attention layers
            if f'{nano_prefix}.ln_1.weight' in nanochat_state_dict:
                megatron_state_dict[f'{mega_prefix}.input_layernorm.weight'] = nanochat_state_dict[f'{nano_prefix}.ln_1.weight']
            
            if f'{nano_prefix}.attn.qkv.weight' in nanochat_state_dict:
                # nanochat combines QKV, Megatron might need them split
                qkv_weight = nanochat_state_dict[f'{nano_prefix}.attn.qkv.weight']
                megatron_state_dict[f'{mega_prefix}.self_attention.linear_qkv.weight'] = qkv_weight
            
            if f'{nano_prefix}.attn.proj.weight' in nanochat_state_dict:
                megatron_state_dict[f'{mega_prefix}.self_attention.linear_proj.weight'] = nanochat_state_dict[f'{nano_prefix}.attn.proj.weight']
            
            # MLP layers
            if f'{nano_prefix}.ln_2.weight' in nanochat_state_dict:
                megatron_state_dict[f'{mega_prefix}.pre_mlp_layernorm.weight'] = nanochat_state_dict[f'{nano_prefix}.ln_2.weight']
            
            if f'{nano_prefix}.mlp.fc.weight' in nanochat_state_dict:
                megatron_state_dict[f'{mega_prefix}.mlp.linear_fc1.weight'] = nanochat_state_dict[f'{nano_prefix}.mlp.fc.weight']
            
            if f'{nano_prefix}.mlp.proj.weight' in nanochat_state_dict:
                megatron_state_dict[f'{mega_prefix}.mlp.linear_fc2.weight'] = nanochat_state_dict[f'{nano_prefix}.mlp.proj.weight']
        
        # Final layer norm
        if 'transformer.ln_f.weight' in nanochat_state_dict:
            megatron_state_dict['decoder.final_layernorm.weight'] = nanochat_state_dict['transformer.ln_f.weight']
        
        return megatron_state_dict
    
    def convert_megatron_to_nanochat_state_dict(self, megatron_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Convert Megatron Core state dict to nanochat GPT format"""
        nanochat_state_dict = {}
        
        # Handle embedding layers
        if 'embedding.word_embeddings.weight' in megatron_state_dict:
            nanochat_state_dict['token_embedding.weight'] = megatron_state_dict['embedding.word_embeddings.weight']
        
        # Handle output layer
        if 'output_layer.weight' in megatron_state_dict:
            nanochat_state_dict['lm_head.weight'] = megatron_state_dict['output_layer.weight']
        elif not self.config.model.untied_embeddings and 'embedding.word_embeddings.weight' in megatron_state_dict:
            # If weights are tied, use embedding weights for lm_head
            nanochat_state_dict['lm_head.weight'] = megatron_state_dict['embedding.word_embeddings.weight']
        
        # Handle transformer layers  
        for layer_idx in range(self.config.model.n_layer):
            mega_prefix = f'decoder.layers.{layer_idx}'
            nano_prefix = f'transformer.h.{layer_idx}'
            
            # Attention layers
            if f'{mega_prefix}.input_layernorm.weight' in megatron_state_dict:
                nanochat_state_dict[f'{nano_prefix}.ln_1.weight'] = megatron_state_dict[f'{mega_prefix}.input_layernorm.weight']
            
            if f'{mega_prefix}.self_attention.linear_qkv.weight' in megatron_state_dict:
                nanochat_state_dict[f'{nano_prefix}.attn.qkv.weight'] = megatron_state_dict[f'{mega_prefix}.self_attention.linear_qkv.weight']
            
            if f'{mega_prefix}.self_attention.linear_proj.weight' in megatron_state_dict:
                nanochat_state_dict[f'{nano_prefix}.attn.proj.weight'] = megatron_state_dict[f'{mega_prefix}.self_attention.linear_proj.weight']
            
            # MLP layers
            if f'{mega_prefix}.pre_mlp_layernorm.weight' in megatron_state_dict:
                nanochat_state_dict[f'{nano_prefix}.ln_2.weight'] = megatron_state_dict[f'{mega_prefix}.pre_mlp_layernorm.weight']
            
            if f'{mega_prefix}.mlp.linear_fc1.weight' in megatron_state_dict:
                nanochat_state_dict[f'{nano_prefix}.mlp.fc.weight'] = megatron_state_dict[f'{mega_prefix}.mlp.linear_fc1.weight']
            
            if f'{mega_prefix}.mlp.linear_fc2.weight' in megatron_state_dict:
                nanochat_state_dict[f'{nano_prefix}.mlp.proj.weight'] = megatron_state_dict[f'{mega_prefix}.mlp.linear_fc2.weight']
        
        # Final layer norm
        if 'decoder.final_layernorm.weight' in megatron_state_dict:
            nanochat_state_dict['transformer.ln_f.weight'] = megatron_state_dict['decoder.final_layernorm.weight']
        
        return nanochat_state_dict
    
    def load_nanochat_checkpoint_into_megatron(self, checkpoint_path: str) -> 'MegatronGPTModel':
        """Load a nanochat checkpoint into a Megatron Core model"""
        # Load nanochat checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        nanochat_state_dict = checkpoint.get('model', checkpoint)  # Handle different checkpoint formats
        
        # Create Megatron model
        megatron_model = self.create_megatron_model()
        
        # Convert state dict
        megatron_state_dict = self.convert_nanochat_to_megatron_state_dict(nanochat_state_dict)
        
        # Load into model
        missing_keys, unexpected_keys = megatron_model.load_state_dict(megatron_state_dict, strict=False)
        
        if missing_keys:
            print(f"Warning: Missing keys when loading checkpoint: {missing_keys}")
        if unexpected_keys:
            print(f"Warning: Unexpected keys when loading checkpoint: {unexpected_keys}")
        
        return megatron_model
    
    def save_megatron_as_nanochat(self, megatron_model: 'MegatronGPTModel', save_path: str):
        """Save a Megatron Core model in nanochat checkpoint format"""
        # Convert state dict
        megatron_state_dict = megatron_model.state_dict()
        nanochat_state_dict = self.convert_megatron_to_nanochat_state_dict(megatron_state_dict)
        
        # Create nanochat-compatible config
        nanochat_config = GPTConfig(
            sequence_len=self.config.model.sequence_len,
            vocab_size=self.config.model.vocab_size,
            n_layer=self.config.model.n_layer,
            n_head=self.config.model.n_head,
            n_kv_head=self.config.model.n_kv_head,
            n_embd=self.config.model.n_embd
        )
        
        # Save checkpoint
        checkpoint = {
            'model': nanochat_state_dict,
            'config': nanochat_config,
            'megatron_config': self.config  # Save Megatron config for reference
        }
        
        torch.save(checkpoint, save_path)


def create_model_from_config(config: MegatronTrainingConfig, pre_process: bool = True, post_process: bool = True):
    """Utility function to create a Megatron model from config"""
    bridge = NanoChatMegatronBridge(config)
    return bridge.create_megatron_model(pre_process=pre_process, post_process=post_process)


def estimate_model_parameters(config: MegatronModelConfig) -> int:
    """Estimate the number of parameters for a given model configuration"""
    # Embedding parameters
    embed_params = config.vocab_size * config.n_embd
    
    # Transformer layer parameters
    # Each layer has: attention (qkv + proj) + mlp (fc1 + fc2) + 2 layer norms
    attention_params = config.n_embd * (3 * config.n_embd + config.n_embd)  # QKV + proj
    mlp_params = config.n_embd * config.ffn_hidden_size + config.ffn_hidden_size * config.n_embd  # fc1 + fc2
    layernorm_params = 2 * config.n_embd  # pre_attention_norm + pre_mlp_norm
    
    layer_params = attention_params + mlp_params + layernorm_params
    transformer_params = layer_params * config.n_layer + config.n_embd  # +final layernorm
    
    # Output head parameters (if untied)
    if config.untied_embeddings:
        output_params = config.vocab_size * config.n_embd
    else:
        output_params = 0  # Tied with embedding
    
    total_params = embed_params + transformer_params + output_params
    
    return total_params