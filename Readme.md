# 🦠 DeepX
Somthing my cracked mind is creating

## 🚀 Quick Start

```bash


# Create conda env
conda create -n deepx python=3.10
conda activate deepx

# Install dependencies
pip install -r requirements.txt

# Download datasets
python scripts/download_data.py

# Train model
jupyter notebook notebooks/04_train_gan.ipynb

# Inference
python infer.py --checkpoint checkpoints/generator_90.pth