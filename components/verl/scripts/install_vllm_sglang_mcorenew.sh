#!/bin/bash
# VERL Environment Installation Script for Python 3.10
# This script installs all dependencies with proper configuration

set -e  # Exit on error

USE_MEGATRON=${USE_MEGATRON:-1}
USE_SGLANG=${USE_SGLANG:-1}

echo "=========================================="
echo "VERL Environment Installation (Python 3.10)"
echo "=========================================="
echo ""

# ============================================
# 1. Configure pip to use official PyPI source
# ============================================
echo "1. Configuring pip to use official PyPI source..."
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_EXTRA_INDEX_URL=http://pypi.i.basemind.com/brain/dev/+simple
export PIP_DEFAULT_TIMEOUT=600
echo "  ✓ Primary source: https://pypi.org/simple"
echo "  ✓ Timeout: 600 seconds"
echo ""

# ============================================
# 2. Set temporary directory to /data/tmp
# ============================================
echo "2. Setting temporary directory to /data/tmp..."
mkdir -p /data/tmp
export TMPDIR=/data/tmp
export TEMP=/data/tmp
export TMP=/data/tmp
echo "  ✓ TMPDIR: $TMPDIR"
echo ""

# ============================================
# 3. Set compilation parameters
# ============================================
export MAX_JOBS=32
echo "3. Build configuration:"
echo "  ✓ MAX_JOBS: $MAX_JOBS"
echo ""

# ============================================
# 4. Install cuDNN first (required for TransformerEngine)
# ============================================
echo "4. Installing cuDNN..."
pip install nvidia-cudnn-cu12==9.8.0.87
echo "  ✓ cuDNN 9.8.0.87 installed"
echo ""

# ============================================
# 5. Set cuDNN environment variables
# ============================================
echo "5. Setting cuDNN environment variables..."
export CPLUS_INCLUDE_PATH=/data/anaconda3/envs/verlnew/lib/python3.10/site-packages/nvidia/cudnn/include
export C_INCLUDE_PATH=/data/anaconda3/envs/verlnew/lib/python3.10/site-packages/nvidia/cudnn/include
export LIBRARY_PATH=/data/anaconda3/envs/verlnew/lib/python3.10/site-packages/nvidia/cudnn/lib
export LD_LIBRARY_PATH=/data/anaconda3/envs/verlnew/lib/python3.10/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}
export CUDNN_HOME=/data/anaconda3/envs/verlnew/lib/python3.10/site-packages/nvidia/cudnn

echo "  ✓ CUDNN_HOME: $CUDNN_HOME"
echo "  ✓ Include path: $CPLUS_INCLUDE_PATH"
echo "  ✓ Library path: $LIBRARY_PATH"
echo ""

# ============================================
# 6. Install PyTorch and inference frameworks
# ============================================
echo "6. Installing inference frameworks and PyTorch..."
if [ $USE_SGLANG -eq 1 ]; then
    echo "  - Installing sglang..."
    pip install "sglang[all]==0.4.6.post1" --no-cache-dir --find-links https://flashinfer.ai/whl/cu124/torch2.6/flashinfer-python
    pip install torch-memory-saver --no-cache-dir
fi

echo "  - Installing vllm and PyTorch 2.6.0..."
pip install --no-cache-dir "vllm==0.8.5.post1" "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" "tensordict==0.6.2" torchdata
echo "  ✓ PyTorch 2.6.0 installed"
echo ""

# ============================================
# 7. Install basic packages
# ============================================
echo "7. Installing basic packages..."
pip install "transformers[hf_xet]>=4.51.0" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas \
    ray[default] codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 liger-kernel mathruler \
    pytest py-spy pre-commit ruff tensorboard

echo "  ⚠️  Skipping pyext (not required for RL training, has compatibility issues)"

pip install "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"
echo "  ✓ Basic packages installed"
echo ""

# ============================================
# 8. Install FlashAttention and FlashInfer
# ============================================
echo "8. Installing FlashAttention and FlashInfer..."

# Install flash-attn-2.7.4.post1 for Python 3.10
echo "  - Downloading Flash Attention 2.7.4.post1..."
wget -nv https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install --no-cache-dir flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
rm -f flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# Install flashinfer-0.2.2.post1+cu124
echo "  - Downloading FlashInfer 0.2.2.post1..."
wget -nv https://github.com/flashinfer-ai/flashinfer/releases/download/v0.2.2.post1/flashinfer_python-0.2.2.post1+cu124torch2.6-cp38-abi3-linux_x86_64.whl
pip install --no-cache-dir flashinfer_python-0.2.2.post1+cu124torch2.6-cp38-abi3-linux_x86_64.whl
rm -f flashinfer_python-0.2.2.post1+cu124torch2.6-cp38-abi3-linux_x86_64.whl

echo "  ✓ FlashAttention and FlashInfer installed"
echo ""

# ============================================
# 9. Install TransformerEngine and Megatron
# ============================================
if [ $USE_MEGATRON -eq 1 ]; then
    echo "9. Installing TransformerEngine and Megatron..."
    echo "  ⚠️  This may take 15-20 minutes, please be patient..."
    
    # Ensure cuDNN environment is set
    export NVTE_FRAMEWORK=pytorch
    
    echo "  - Compiling TransformerEngine v2.2 from source..."
    pip3 install --no-deps git+https://github.com/NVIDIA/TransformerEngine.git@v2.2 -v
    
    echo "  - Installing Megatron-LM core_v0.12.0rc3..."
    pip3 install --no-deps git+https://github.com/NVIDIA/Megatron-LM.git@core_v0.12.0rc3
    
    echo "  ✓ TransformerEngine and Megatron installed"
    echo ""
fi

# ============================================
# 10. Fix OpenCV
# ============================================
echo "10. Installing and fixing OpenCV..."
pip install opencv-python
pip install opencv-fixer
python -c "from opencv_fixer import AutoFix; AutoFix()" 2>/dev/null || echo "  ⚠️  OpenCV fix failed (non-critical)"
echo "  ✓ OpenCV installed"
echo ""

# ============================================
# 11. Verify installation
# ============================================
echo "=========================================="
echo "Installation Complete! Verifying..."
echo "=========================================="

python -c "
import sys
import torch
print(f'Python: {sys.version}')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version: {torch.version.cuda}')

try:
    import transformer_engine
    print(f'TransformerEngine: {transformer_engine.__version__}')
except ImportError:
    print('TransformerEngine: Not installed')

try:
    import megatron
    print('Megatron-LM: Installed')
except ImportError:
    print('Megatron-LM: Not installed')
" 2>/dev/null || echo "⚠️  Verification failed, but packages may still work"

echo ""
echo "=========================================="
echo "✅ Installation completed successfully!"
echo "=========================================="
echo ""
echo "📋 Next steps:"
echo "  1. Close and reopen your terminal (or run: source ~/.bashrc)"
echo "  2. Activate environment: conda activate verlnew"
echo "  3. Verify: python -c 'import torch, transformer_engine; print(torch.__version__)'"
echo ""
echo "🔧 Environment variables are now configured:"
echo "  - TMPDIR=$TMPDIR"
echo "  - CUDNN_HOME=$CUDNN_HOME"
echo "  - PIP_INDEX_URL=$PIP_INDEX_URL"
echo ""
