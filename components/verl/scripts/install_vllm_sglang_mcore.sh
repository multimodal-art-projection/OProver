#!/bin/bash

USE_MEGATRON=${USE_MEGATRON:-1}
USE_SGLANG=${USE_SGLANG:-1}

export MAX_JOBS=32

# Use official PyPI to avoid mirror timeout issues
echo "Configuring pip to use official PyPI..."
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_EXTRA_INDEX_URL=http://pypi.i.basemind.com/brain/dev/+simple
export PIP_DEFAULT_TIMEOUT=600
echo "  - Primary source: https://pypi.org/simple"
echo "  - Extra source: http://pypi.i.basemind.com/brain/dev/+simple"
echo "  - Timeout: 600 seconds"
echo ""

# Set cudnn paths for TransformerEngine compilation (Python 3.12)
echo "Setting cudnn environment variables..."
export CPLUS_INCLUDE_PATH=/data/anaconda3/envs/verl/lib/python3.12/site-packages/nvidia/cudnn/include
export C_INCLUDE_PATH=/data/anaconda3/envs/verl/lib/python3.12/site-packages/nvidia/cudnn/include
export LIBRARY_PATH=/data/anaconda3/envs/verl/lib/python3.12/site-packages/nvidia/cudnn/lib
export LD_LIBRARY_PATH=/data/anaconda3/envs/verl/lib/python3.12/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
export CUDNN_HOME=/data/anaconda3/envs/verl/lib/python3.12/site-packages/nvidia/cudnn
echo "  - CUDNN_HOME: $CUDNN_HOME"
echo ""

echo "0. Pre-install large packages (avoid timeout during TransformerEngine build)"
echo "Installing cuDNN..."
pip install nvidia-cudnn-cu12==9.10.2.21

echo "Installing jaxlib and jax (required for TransformerEngine)..."
pip install jaxlib==0.8.0
pip install jax[cuda12]==0.8.0
echo "✓ Pre-installation completed"
echo ""

echo "1. install inference frameworks and pytorch they need"
if [ $USE_SGLANG -eq 1 ]; then
    pip install "sglang[all]==0.5.2" --no-cache-dir && pip install torch-memory-saver --no-cache-dir
fi
pip install --no-cache-dir "vllm==0.11.0"

echo "2. install basic packages"
pip install "transformers[hf_xet]>=4.51.0" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas "tensordict>=0.8.0,<=0.10.0,!=0.9.0" torchdata \
    ray[default] codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 liger-kernel mathruler \
    pytest py-spy pre-commit ruff tensorboard 

echo "pyext is lack of maintainace and cannot work with python 3.12."
echo "if you need it for prime code rewarding, please install using patched fork:"
echo "pip install git+https://github.com/ShaohonChen/PyExt.git@py311support"

pip install "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"


echo "3. install FlashAttention and FlashInfer"
# Install flash-attn-2.8.1 (cxx11abi=False)
wget -nv https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl && \
    pip install --no-cache-dir flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl

pip install --no-cache-dir flashinfer-python==0.3.1


if [ $USE_MEGATRON -eq 1 ]; then
    echo "4. install TransformerEngine and Megatron"
    echo "Notice that TransformerEngine installation can take very long time, please be patient"
    pip install "onnxscript==0.3.1"
    # Install TransformerEngine (will use official PyPI for build dependencies due to global env vars)
    NVTE_FRAMEWORK=pytorch pip3 install --no-deps git+https://github.com/NVIDIA/TransformerEngine.git@v2.6
    pip3 install --no-deps git+https://github.com/NVIDIA/Megatron-LM.git@core_v0.13.1
fi


echo "5. May need to fix opencv"
pip install opencv-python
pip install opencv-fixer && \
    python -c "from opencv_fixer import AutoFix; AutoFix()"


echo "Successfully installed all packages"