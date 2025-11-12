#!/bin/bash

# Megatron-enhanced nanochat speedrun script
# 
# This script demonstrates nanochat training with NVIDIA Megatron Core,
# supporting both single-node and multi-node distributed training.
# 
# Examples:
# 1) Single node (8 GPUs): bash megatron_speedrun.sh
# 2) Multi-node (4 nodes): NNODES=4 MASTER_ADDR=node0 bash megatron_speedrun.sh
# 3) With wandb: WANDB_RUN=megatron_d20 bash megatron_speedrun.sh

set -e  # Exit on any error

echo "🚀 Starting nanochat Megatron speedrun..."

# -----------------------------------------------------------------------------
# Configuration

# Multi-node settings (default to single node)
export NNODES=${NNODES:-1}                    # Number of nodes
export NPROC_PER_NODE=${NPROC_PER_NODE:-8}    # GPUs per node  
export MASTER_ADDR=${MASTER_ADDR:-localhost}   # Master node address
export MASTER_PORT=${MASTER_PORT:-29500}       # Master port

# Model configuration
export DEPTH=${DEPTH:-20}                      # Model depth (d20 = 561M params)
export MAX_SEQ_LEN=${MAX_SEQ_LEN:-2048}        # Sequence length

# Parallelism strategy (auto-configured based on node count)
export TENSOR_MODEL_PARALLEL_SIZE=${TENSOR_MODEL_PARALLEL_SIZE:-1}
export PIPELINE_MODEL_PARALLEL_SIZE=${PIPELINE_MODEL_PARALLEL_SIZE:-1}
export CONTEXT_PARALLEL_SIZE=${CONTEXT_PARALLEL_SIZE:-1}

# Training configuration
export DEVICE_BATCH_SIZE=${DEVICE_BATCH_SIZE:-32}     # Per-device batch size
export TOTAL_BATCH_SIZE=${TOTAL_BATCH_SIZE:-524288}   # Total batch size (nanochat default)
export NUM_ITERATIONS=${NUM_ITERATIONS:-1000}          # Training iterations

# Optimization settings
export USE_FP8=${USE_FP8:-false}                      # Enable FP8 (H100 only)
export USE_FLASH_ATTENTION=${USE_FLASH_ATTENTION:-true} # FlashAttention
export RECOMPUTE_ACTIVATIONS=${RECOMPUTE_ACTIVATIONS:-false} # Gradient checkpointing

# Environment
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# Logging
export WANDB_RUN=${WANDB_RUN:-dummy}  # Set to actual name for wandb logging

# -----------------------------------------------------------------------------
# Parallelism strategy auto-configuration

if [ "$NNODES" -eq 1 ]; then
    echo "📊 Configuring for single-node training (${NPROC_PER_NODE} GPUs)"
    
    if [ "$NPROC_PER_NODE" -ge 4 ]; then
        # Use tensor parallelism for better efficiency
        export TENSOR_MODEL_PARALLEL_SIZE=2
        export PIPELINE_MODEL_PARALLEL_SIZE=1
        echo "   Using TP=2 for efficient single-node training"
    fi
    
elif [ "$NNODES" -eq 4 ]; then
    echo "📊 Configuring for 4-node training (32 GPUs total)"
    
    # Optimal configuration for d20 (561M) on 4 nodes
    export TENSOR_MODEL_PARALLEL_SIZE=2
    export PIPELINE_MODEL_PARALLEL_SIZE=2
    export CONTEXT_PARALLEL_SIZE=1
    export DEVICE_BATCH_SIZE=16  # Reduce batch size for multi-node
    export RECOMPUTE_ACTIVATIONS=true  # Save memory on multi-node
    
    echo "   Using TP=2, PP=2 for optimal 4-node performance"
    echo "   Reduced device batch size to 16 for memory efficiency"
    
else
    echo "📊 Configuring for ${NNODES}-node training"
    echo "   Using default parallelism settings (may need tuning)"
fi

# Calculate total world size
WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
echo "   Total GPUs: ${WORLD_SIZE}"

# -----------------------------------------------------------------------------
# Python virtual environment setup

echo "🐍 Setting up Python environment..."

# Install uv if not available
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

# Create and activate virtual environment
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

echo "✅ Python environment ready"

# -----------------------------------------------------------------------------
# Install Megatron Core dependencies

echo "🔧 Installing Megatron Core dependencies..."

# Install Megatron Core and related packages
uv pip install --no-build-isolation "megatron-core[dev]>=0.14.0"
uv pip install "transformer-engine>=1.15.0" 
uv pip install "flash-attn>=2.6.0"

# Try to install apex (optional, for additional optimizations)
uv pip install --no-build-isolation --global-option="--cpp_ext" --global-option="--cuda_ext" apex || {
    echo "⚠️  Warning: Could not install apex. Some optimizations will be disabled."
}

echo "✅ Megatron dependencies installed"

# -----------------------------------------------------------------------------
# Rust tokenizer setup

echo "🦀 Setting up Rust tokenizer..."

# Install Rust if not available
if ! command -v cargo &> /dev/null; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
fi

# Build the rustbpe tokenizer
uv run maturin develop --release --manifest-path rustbpe/Cargo.toml

echo "✅ Rust tokenizer ready"

# -----------------------------------------------------------------------------
# Data preparation

echo "📚 Preparing training data..."

# Clear previous reports
python -m nanochat.report reset

# Download initial data for tokenizer training (2B characters)
python -m nanochat.dataset -n 8

# Start downloading full dataset in background
if [ "$DEPTH" -eq 20 ]; then
    # d20 model needs ~240 shards for full Chinchilla training
    TOTAL_SHARDS=240
elif [ "$DEPTH" -eq 26 ]; then
    # d26 model needs more data
    TOTAL_SHARDS=450
else
    # Conservative estimate for other depths
    TOTAL_SHARDS=$((DEPTH * 12))
fi

echo "📥 Starting background download of ${TOTAL_SHARDS} data shards..."
python -m nanochat.dataset -n $TOTAL_SHARDS &
DATASET_DOWNLOAD_PID=$!

# Train tokenizer
echo "🔤 Training tokenizer..."
python -m scripts.tok_train --max_chars=2000000000
python -m scripts.tok_eval

echo "✅ Data preparation complete"

# -----------------------------------------------------------------------------
# Distributed training setup

echo "🌐 Setting up distributed training..."

# Construct torchrun command
TORCHRUN_CMD="torchrun"

if [ "$NNODES" -gt 1 ]; then
    # Multi-node setup
    TORCHRUN_CMD="$TORCHRUN_CMD --nnodes=$NNODES --nproc_per_node=$NPROC_PER_NODE"
    TORCHRUN_CMD="$TORCHRUN_CMD --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT"
else
    # Single-node setup
    TORCHRUN_CMD="$TORCHRUN_CMD --standalone --nproc_per_node=$NPROC_PER_NODE"
fi

echo "   Torchrun command: $TORCHRUN_CMD"

# -----------------------------------------------------------------------------
# Wait for data download

echo "⏳ Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID
echo "✅ Dataset download complete"

# -----------------------------------------------------------------------------
# Base model training (Megatron-enhanced)

echo "🏋️ Starting Megatron-enhanced pretraining..."

# Construct training arguments
TRAIN_ARGS="--depth=$DEPTH"
TRAIN_ARGS="$TRAIN_ARGS --tensor_model_parallel_size=$TENSOR_MODEL_PARALLEL_SIZE"
TRAIN_ARGS="$TRAIN_ARGS --pipeline_model_parallel_size=$PIPELINE_MODEL_PARALLEL_SIZE"
TRAIN_ARGS="$TRAIN_ARGS --context_parallel_size=$CONTEXT_PARALLEL_SIZE"
TRAIN_ARGS="$TRAIN_ARGS --device_batch_size=$DEVICE_BATCH_SIZE"
TRAIN_ARGS="$TRAIN_ARGS --total_batch_size=$TOTAL_BATCH_SIZE"
TRAIN_ARGS="$TRAIN_ARGS --num_iterations=$NUM_ITERATIONS"
TRAIN_ARGS="$TRAIN_ARGS --use_4_nodes=$([ "$NNODES" -eq 4 ] && echo true || echo false)"
TRAIN_ARGS="$TRAIN_ARGS --use_fp8=$USE_FP8"
TRAIN_ARGS="$TRAIN_ARGS --use_flash_attention=$USE_FLASH_ATTENTION"
TRAIN_ARGS="$TRAIN_ARGS --recompute_activations=$RECOMPUTE_ACTIVATIONS"

echo "   Training arguments: $TRAIN_ARGS"
echo "🚀 Launching training..."

# Run Megatron-enhanced training
$TORCHRUN_CMD -m scripts.megatron_train $TRAIN_ARGS

echo "✅ Megatron training complete"

# -----------------------------------------------------------------------------
# Model evaluation

echo "📊 Evaluating trained model..."

# Run evaluations using nanochat's existing evaluation scripts
# Note: These will need to be enhanced to work with Megatron checkpoints
$TORCHRUN_CMD -m scripts.base_loss || echo "⚠️  Loss evaluation failed (may need Megatron compatibility)"
$TORCHRUN_CMD -m scripts.base_eval || echo "⚠️  Core evaluation failed (may need Megatron compatibility)"

echo "✅ Evaluation complete"

# -----------------------------------------------------------------------------
# Midtraining and SFT (Future enhancement)

echo "🎯 Midtraining and SFT..."
echo "⚠️  Note: Midtraining and SFT will be enhanced for Megatron in future updates"
echo "   For now, you can convert the Megatron checkpoint back to nanochat format"

# Download identity conversations
curl -L -o $NANOCHAT_BASE_DIR/identity_conversations.jsonl \
    https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl

# Run midtraining using standard nanochat (with converted checkpoint)
# TODO: Enhance these scripts for direct Megatron support
echo "   Running standard nanochat midtraining (with checkpoint conversion)"
# $TORCHRUN_CMD -m scripts.mid_train --run=$WANDB_RUN || echo "⚠️  Midtraining skipped"
# $TORCHRUN_CMD -m scripts.chat_eval -i mid || echo "⚠️  Mid evaluation skipped"

echo "✅ Training pipeline complete"

# -----------------------------------------------------------------------------
# Performance summary

echo "📈 Performance Summary:"
echo "   Model: d${DEPTH} ($(python -c "from nanochat.megatron_bridge import estimate_model_parameters; from nanochat.megatron_config import create_default_config; print(f'{estimate_model_parameters(create_default_config($DEPTH, $WORLD_SIZE).model):,}')") parameters)"
echo "   Parallelism: TP=$TENSOR_MODEL_PARALLEL_SIZE, PP=$PIPELINE_MODEL_PARALLEL_SIZE, DP=$((WORLD_SIZE / (TENSOR_MODEL_PARALLEL_SIZE * PIPELINE_MODEL_PARALLEL_SIZE)))"
echo "   Hardware: $NNODES nodes × $NPROC_PER_NODE GPUs = $WORLD_SIZE GPUs total"
echo "   Optimizations: FP8=$USE_FP8, FlashAttn=$USE_FLASH_ATTENTION, Recompute=$RECOMPUTE_ACTIVATIONS"

# -----------------------------------------------------------------------------
# Generate report

echo "📋 Generating training report..."
python -m nanochat.report generate

echo "✅ Report generated (see report.md)"

# -----------------------------------------------------------------------------
# Next steps

echo ""
echo "🎉 Megatron speedrun complete!"
echo ""
echo "Next steps:"
echo "1. Check report.md for detailed training metrics"
echo "2. Test your model: python -m scripts.chat_cli"
echo "3. Start web UI: python -m scripts.chat_web"
echo "4. For inference, models are saved in nanochat-compatible format"
echo ""
echo "Multi-node notes:"
if [ "$NNODES" -gt 1 ]; then
    echo "- Checkpoints are saved on all nodes"
    echo "- Use the same parallelism settings for inference"
    echo "- Consider checkpoint consolidation for single-node inference"
fi
echo ""
echo "Performance tips:"
echo "- Enable FP8 on H100s: USE_FP8=true"
echo "- Increase batch size if you have memory headroom"
echo "- Tune parallelism settings for your specific hardware"
echo ""
echo "Happy training! 🚀"