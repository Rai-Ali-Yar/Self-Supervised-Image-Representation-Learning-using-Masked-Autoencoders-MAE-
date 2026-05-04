# 🧠 Self-Supervised Image Representation Learning using Masked Autoencoders (MAE)

## 📌 Overview
This project implements a Masked Autoencoder (MAE) using pure PyTorch for self-supervised image learning.  
The model reconstructs images where 75% of patches are masked, enabling it to learn strong visual representations without labels.

---

## 🎯 Objective
- Mask 75% of image patches
- Train model to reconstruct missing content
- Learn meaningful image representations
- Use Transformer-based encoder-decoder architecture

---

## ⚙️ Environment Setup

### Platform
- Kaggle Notebook

### Hardware
- GPU: T4 x2 (Dual GPU)

### Dataset
- TinyImageNet  
https://www.kaggle.com/datasets/akash2sharma/tiny-imagenet

---

## 🏗️ Model Architecture

### 🔷 Encoder (ViT-Base)
- Patch Size: 16 × 16  
- Image Size: 224 × 224  
- Hidden Dimension: 768  
- Layers: 12  
- Heads: 12  
- Parameters: ~86M  

**Details:**
- Takes only 25% visible patches  
- No mask tokens used  
- Adds positional embeddings  
- Outputs latent tokens  

---

### 🔶 Decoder (ViT-Small)
- Patch Size: 16 × 16  
- Hidden Dimension: 384  
- Layers: 12  
- Heads: 6  
- Parameters: ~22M  

**Details:**
- Takes encoder output + mask tokens  
- Reconstructs full image  
- Outputs pixel-level patches  

---

## 🧩 Implementation

### Patchification & Masking
- Total patches: 196  
- Visible patches: 49 (25%)  
- Masked patches: 147 (75%)  

---

### Forward Pass
1. Extract visible patches  
2. Pass through encoder  
3. Project to decoder dimension  
4. Add mask tokens  
5. Decode full sequence  
6. Reconstruct image  

---

## 🏋️ Training Setup

### Loss Function
- Mean Squared Error (MSE)  
- Applied only on masked patches  

### Optimizer
- AdamW  

### Scheduler
- Cosine Learning Rate Scheduler  

---

## 🚀 Training Techniques
- Mixed Precision (torch.cuda.amp)  
- Batch size: 32–64  
- Weight decay  
- Optional gradient clipping  

---

## 📊 Evaluation Metrics
- Reconstruction Loss  
- PSNR  
- SSIM  

---

## 🖼️ Visualization
The model displays:
- Masked Input  
- Reconstructed Image  
- Original Image  

At least 5 sample reconstructions are shown.

---

## 📁 Project Structure
