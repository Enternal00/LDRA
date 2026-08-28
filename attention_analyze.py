"""
ViT Attention Redundancy Analysis (COCO version - Enhanced with local model loading)
-------------------------------------------------------------------------------------
This script loads a pretrained ViT (vit_base_patch16_224) from timm, either from
Hugging Face (online) or from a local checkpoint file, processes images from a
COCO folder, captures attention maps, and analyzes token-wise similarity.

Features:
- Proper ImageNet preprocessing (Resize 256 + CenterCrop 224)
- Average attention across multiple images for heatmap
- PCA on patch tokens only (exclude CLS)
- High-similarity ratio (>0.7) metric
- Attention rank analysis (SVD)
- Supports loading from a local model file (avoid network issues)
- Output figures as PDF vector graphics

Usage:
    python attention_analyze.py
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import types
import warnings
import random
warnings.filterwarnings('ignore')

# -------------------- Configuration --------------------
MODEL_NAME = 'vit_base_patch16_224'          # ViT model from timm
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Path to COCO images (modify this to your actual folder)
COCO_IMAGE_DIR = 'F://liuyi//yolo//dataset//coco//images//train2017'   # <-- CHANGE THIS

# Optional: local pretrained model file (full path)
# If set and file exists, load from local instead of downloading.
LOCAL_MODEL_PATH = './vit16/pytorch_model.bin'   # e.g., '/path/to/vit_base_patch16_224.pth' or 'pytorch_model.bin'

NUM_IMAGES = 100                               # number of test images to use (standard)
BATCH_SIZE = 10                                # adjust based on GPU memory
OUTPUT_DIR = 'attention_analysis'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Layer indices to visualize (0-based)
TARGET_LAYER = 5                               # 6th layer (0-indexed)
TARGET_HEAD = 0                                 # first head

# Image transformations: ImageNet standard preprocessing
transform = transforms.Compose([
    transforms.Resize(256),                     # Resize shorter side to 256
    transforms.CenterCrop(224),                  # Center crop to 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -------------------- Custom Dataset for COCO images --------------------
class ImageFolderDataset(Dataset):
    """Load images from a folder (no subfolders)"""
    def __init__(self, folder, num_images=None, transform=None, seed=42):
        self.folder = folder
        self.transform = transform
        # Gather all image files
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
        self.image_paths = [os.path.join(folder, f) for f in os.listdir(folder)
                            if f.lower().endswith(valid_extensions)]
        if not self.image_paths:
            raise RuntimeError(f"No images found in {folder}")
        # Optionally select a subset
        if num_images is not None and num_images < len(self.image_paths):
            random.seed(seed)
            self.image_paths = random.sample(self.image_paths, num_images)
        print(f"Loaded {len(self.image_paths)} images from {folder}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image (black) if loading fails
            image = Image.new('RGB', (224, 224), color=0)
        if self.transform:
            image = self.transform(image)
        # Return dummy label 0 (not used)
        return image, 0

# 将主程序逻辑放入 if __name__ == '__main__' 以防止多进程重复执行
if __name__ == '__main__':
    # -------------------- Create Dataset and DataLoader --------------------
    dataset = ImageFolderDataset(COCO_IMAGE_DIR, num_images=NUM_IMAGES, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    print(f"Using {len(dataset)} images from COCO folder.")

    # -------------------- Load Pretrained ViT --------------------
    print(f"Loading {MODEL_NAME}...")
    if LOCAL_MODEL_PATH and os.path.isfile(LOCAL_MODEL_PATH):
        print(f"Loading from local file: {LOCAL_MODEL_PATH}")
        # 创建无预训练权重的模型
        model = timm.create_model(MODEL_NAME, pretrained=False)
        # 加载本地权重
        state_dict = torch.load(LOCAL_MODEL_PATH, map_location='cpu')
        # 处理可能的嵌套字典（如 Hugging Face 格式）
        if 'model' in state_dict:
            state_dict = state_dict['model']
        model.load_state_dict(state_dict, strict=False)
        print("Local model loaded successfully.")
    else:
        if LOCAL_MODEL_PATH:
            print(f"Local file {LOCAL_MODEL_PATH} not found, falling back to online download.")
        else:
            print("No local path provided, downloading from Hugging Face (may require proxy/mirror).")
        model = timm.create_model(MODEL_NAME, pretrained=True)

    model = model.to(DEVICE)
    model.eval()

    num_layers = len(model.blocks)
    print(f"Model has {num_layers} transformer layers.")

    # -------------------- Prepare Attention Capture --------------------
    attn_maps = [[] for _ in range(num_layers)]

    def make_custom_forward(layer_idx, storage_list):
        """
        Returns a new forward method for an Attention module that:
          - Computes attention exactly as original
          - Appends the attention matrix to storage_list[layer_idx]
          - Returns the original output (value projection)
        """
        def custom_forward(self, x):
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]   # shape: (B, H, N, head_dim)

            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)

            # Save the attention map (detach, move to CPU to save GPU memory)
            storage_list[layer_idx].append(attn.detach().cpu())

            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x
        return custom_forward

    print("Hooking attention modules...")
    for i, block in enumerate(model.blocks):
        attn_module = block.attn
        new_forward = make_custom_forward(i, attn_maps)
        attn_module.forward = types.MethodType(new_forward, attn_module)

    # -------------------- Run Inference and Collect Attention --------------------
    print("Running inference on images...")
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(DEVICE)
            _ = model(images)   # forward pass, attention maps are saved in attn_maps

    # After all batches, concatenate along batch dimension
    for layer in range(num_layers):
        if attn_maps[layer]:
            attn_maps[layer] = torch.cat(attn_maps[layer], dim=0)
        else:
            attn_maps[layer] = torch.tensor([])
        print(f"Layer {layer}: attention shape {attn_maps[layer].shape}")

    # -------------------- Compute Token Similarity --------------------
    def token_similarity(attn):
        """
        attn: (H, N, N) tensor, attention weights for all heads.
        Returns: (H,) tensor, average token similarity per head.
        """
        H, N, _ = attn.shape
        sims = []
        for h in range(H):
            rows = attn[h]  # (N, N)
            # Normalize rows to unit length for cosine similarity
            row_norm = rows / rows.norm(dim=1, keepdim=True).clamp(min=1e-12)
            sim_matrix = row_norm @ row_norm.T  # (N, N) cosine similarities
            # Exclude diagonal (self similarity)
            mask = torch.ones(N, N, dtype=torch.bool).fill_diagonal_(0)
            sim_values = sim_matrix[mask]
            sims.append(sim_values.mean().item())
        return torch.tensor(sims)

    layer_similarities = []   # average over images and heads for each layer
    high_sim_ratios = []      # percentage of pairs with similarity > 0.7

    for layer in range(num_layers):
        attn = attn_maps[layer]   # (I, H, N, N)
        I, H, N, _ = attn.shape
        per_image_sim = []
        per_image_high = []
        for i in range(I):
            sim_per_head = token_similarity(attn[i])   # (H,)
            per_image_sim.append(sim_per_head.mean().item())   # average over heads

            # Compute high similarity ratio for this image (over all heads)
            high_ratio = 0
            for h in range(H):
                rows = attn[i, h]
                row_norm = rows / rows.norm(dim=1, keepdim=True).clamp(min=1e-12)
                sim_matrix = row_norm @ row_norm.T
                mask = torch.ones(N, N, dtype=torch.bool).fill_diagonal_(0)
                sim_vals = sim_matrix[mask]
                high_ratio += (sim_vals > 0.7).float().mean().item()
            per_image_high.append(high_ratio / H)

        avg_sim = np.mean(per_image_sim)
        avg_high = np.mean(per_image_high)
        layer_similarities.append(avg_sim)
        high_sim_ratios.append(avg_high)
        print(f"Layer {layer:2d}: avg token similarity = {avg_sim:.4f}, >0.7 ratio = {avg_high:.4f}")

    # -------------------- Plot Layer-wise Similarity --------------------
    plt.figure(figsize=(8, 5))
    plt.bar(range(num_layers), layer_similarities, color='steelblue')
    plt.xlabel('Layer')
    plt.ylabel('Average Token Similarity')
    plt.title('Token Attention Similarity Across Layers')
    plt.xticks(range(num_layers))
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'layer_similarity.pdf'))
    plt.show()

    # -------------------- Visualization for a Specific Layer/Head --------------------
    # Average attention across all images for stability
    attn_target = attn_maps[TARGET_LAYER]   # (I, H, N, N)
    I, H, N, _ = attn_target.shape
    print(f"Target layer {TARGET_LAYER} shape: {attn_target.shape}")

    # Average over images (dim=0) -> (H, N, N)
    attn_avg = attn_target.mean(dim=0)
    attn_img = attn_avg[TARGET_HEAD]   # (N, N)

    # 1. Heatmap of token-token similarity (averaged)
    rows = attn_img
    row_norm = rows / rows.norm(dim=1, keepdim=True).clamp(min=1e-12)
    sim_matrix = row_norm @ row_norm.T   # (N, N)

    plt.figure(figsize=(10, 8))
    sns.heatmap(sim_matrix.numpy(), cmap='viridis', cbar=True,
                xticklabels=50, yticklabels=50)
    plt.title(f'Token Similarity Heatmap (Layer {TARGET_LAYER}, Head {TARGET_HEAD}, Avg over {I} images)')
    plt.xlabel('Token Index')
    plt.ylabel('Token Index')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'heatmap.pdf'))
    plt.show()

    # 2. Histogram of similarity values (excluding diagonal)
    sim_values = sim_matrix[~torch.eye(N, dtype=torch.bool)].numpy()
    plt.figure(figsize=(8, 5))
    plt.hist(sim_values, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    plt.xlabel('Cosine Similarity')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of Token Similarities (Layer {TARGET_LAYER}, Head {TARGET_HEAD})')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'histogram.pdf'))
    plt.show()

    # 3. PCA projection of attention vectors (skip CLS token)
    all_attn_vectors = []   # list of (N-1,) vectors (patch tokens only)
    # token_types not needed now, we skip CLS

    for i in range(I):
        attn_img_i = attn_target[i, TARGET_HEAD]   # (N, N)
        # Exclude CLS token (index 0)
        for t in range(1, N):
            all_attn_vectors.append(attn_img_i[t].numpy())

    X = np.array(all_attn_vectors)   # (I*(N-1), N)
    print(f"PCA on {X.shape[0]} patch token vectors of dimension {X.shape[1]}")

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c='blue', s=10, alpha=0.5, label='Patch tokens')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
    plt.title(f'PCA of Attention Vectors (Layer {TARGET_LAYER}, Head {TARGET_HEAD}, Patch tokens only)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'pca.pdf'))
    plt.show()

    # ==================== Layer Redundancy Analysis ====================

    def compute_attention_focus(attn):
        """
        attn: (H, N, N) tensor, attention weights for all heads.
        Returns focus vector (N,) averaged over heads and over query tokens.
        """
        attn_mean = attn.mean(dim=0)          # (N, N)
        focus = attn_mean.mean(dim=0)         # (N,)
        return focus

    print("\n--- Layer Attention Focus Similarity ---")
    N_total = attn_maps[0].shape[3]            # number of tokens (including CLS)
    layer_focus_vectors = []                   # list of (N_total,) tensors

    for layer in range(num_layers):
        attn = attn_maps[layer]                # (I, H, N, N)
        I, H, N, _ = attn.shape
        focus_list = []
        for i in range(I):
            focus = compute_attention_focus(attn[i])
            focus_list.append(focus)
        focus_mean = torch.stack(focus_list).mean(dim=0)
        layer_focus_vectors.append(focus_mean)

    # Similarity between consecutive layers
    layer_focus_similarities = []
    for i in range(num_layers - 1):
        sim = F.cosine_similarity(
            layer_focus_vectors[i].unsqueeze(0),
            layer_focus_vectors[i+1].unsqueeze(0)
        ).item()
        layer_focus_similarities.append(sim)
        print(f"Layer {i} vs {i+1} similarity: {sim:.4f}")

    # Plot similarity curve
    plt.figure(figsize=(8, 5))
    plt.plot(range(num_layers - 1), layer_focus_similarities,
             marker='o', linewidth=2, color='forestgreen')
    plt.xlabel("Layer Pair (l vs l+1)")
    plt.ylabel("Cosine Similarity")
    plt.title("Layer-wise Attention Focus Similarity")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "layer_focus_similarity.pdf"))
    plt.show()

    # -------------------- Attention Focus Heatmaps --------------------
    print("\n--- Attention Focus Heatmaps ---")
    SELECTED_LAYERS = [0, 3, 6, 9, 11]          # adjust as needed
    patch_size = int(np.sqrt(N_total - 1))      # 14 for ViT-B/16
    assert patch_size * patch_size == N_total - 1, "Unexpected number of patch tokens"

    for layer in SELECTED_LAYERS:
        if layer >= num_layers:
            continue
        focus = layer_focus_vectors[layer]      # (N_total,)
        focus_patch = focus[1:]                  # exclude CLS
        focus_map = focus_patch.reshape(patch_size, patch_size).numpy()

        plt.figure(figsize=(4, 4))
        sns.heatmap(focus_map, cmap="viridis", cbar=True,
                    square=True, xticklabels=False, yticklabels=False)
        plt.title(f"Layer {layer} Attention Focus")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"focus_layer_{layer}.pdf"))
        plt.show()

    # -------------------- Attention Center Analysis --------------------
    print("\n--- Attention Center Analysis ---")
    centers = []   # (x, y) coordinates of maximum focus

    for layer in range(num_layers):
        focus = layer_focus_vectors[layer]
        focus_patch = focus[1:]
        focus_map = focus_patch.reshape(patch_size, patch_size).numpy()
        y, x = np.unravel_index(np.argmax(focus_map), focus_map.shape)
        centers.append((x, y))
        print(f"Layer {layer:2d}: center at ({x}, {y})")

    # Plot center trace
    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]

    plt.figure(figsize=(5, 5))
    plt.plot(xs, ys, 'o-', color='darkorange', markersize=6, linewidth=2)
    plt.gca().invert_yaxis()                     # image coordinates: origin top-left
    plt.xlim(-0.5, patch_size - 0.5)
    plt.ylim(patch_size - 0.5, -0.5)
    plt.xlabel("X (column)")
    plt.ylabel("Y (row)")
    plt.title("Attention Center Trace Across Layers")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "attention_center_trace.pdf"))
    plt.show()

    # ==================== 新增：CLS Attention 层间相似度分析 ====================
    print("\n--- CLS Attention Similarity Across Layers ---")
    layer_cls_vectors = []  # 每层的平均 CLS attention 向量 (N,)

    for layer in range(num_layers):
        attn = attn_maps[layer]  # (I, H, N, N)
        I, H, N, _ = attn.shape
        # 提取 CLS token 对应的行 (索引0)
        cls_attn = attn[:, :, 0, :]  # (I, H, N)
        # 对头取平均
        cls_attn_mean = cls_attn.mean(dim=1)  # (I, N)
        # 对图像取平均
        cls_attn_avg = cls_attn_mean.mean(dim=0)  # (N,)
        layer_cls_vectors.append(cls_attn_avg)

    # 计算相邻层相似度
    cls_adjacent_sims = []
    for i in range(num_layers - 1):
        sim = F.cosine_similarity(
            layer_cls_vectors[i].unsqueeze(0),
            layer_cls_vectors[i + 1].unsqueeze(0)
        ).item()
        cls_adjacent_sims.append(sim)
        print(f"CLS: Layer {i} vs {i + 1} similarity = {sim:.4f}")

    # 绘制相邻层相似度曲线
    plt.figure(figsize=(8, 5))
    plt.plot(range(num_layers - 1), cls_adjacent_sims,
             marker='o', linewidth=2, color='purple')
    plt.xlabel("Layer Pair (l vs l+1)")
    plt.ylabel("Cosine Similarity")
    plt.title("CLS Attention Similarity Between Consecutive Layers")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cls_adjacent_similarity.pdf"))
    plt.show()

    # 计算所有层对相似度矩阵
    cls_sim_matrix = torch.zeros(num_layers, num_layers)
    for i in range(num_layers):
        for j in range(num_layers):
            sim = F.cosine_similarity(
                layer_cls_vectors[i].unsqueeze(0),
                layer_cls_vectors[j].unsqueeze(0)
            ).item()
            cls_sim_matrix[i, j] = sim

    # 绘制热力图
    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(cls_sim_matrix.numpy(), annot=False, cmap='viridis',
                     xticklabels=range(num_layers), yticklabels=range(num_layers))
    ax.invert_yaxis()  # 反转 y 轴，使底部为 0，顶部为 11
    plt.xlabel('Layer')
    plt.ylabel('Layer')
    plt.title('CLS Attention Similarity Matrix (All Pairs)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cls_similarity_matrix.pdf"))
    plt.show()

    # 可选：相似度 vs 层间距离
    distances, sims = [], []
    for i in range(num_layers):
        for j in range(i + 1, num_layers):
            distances.append(j - i)
            sims.append(cls_sim_matrix[i, j].item())
    plt.figure(figsize=(8, 5))
    plt.scatter(distances, sims, alpha=0.6, color='purple')
    plt.xlabel('Layer Distance (|i-j|)')
    plt.ylabel('Cosine Similarity')
    plt.title('CLS Attention Similarity vs. Layer Distance')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "cls_similarity_vs_distance.pdf"))
    plt.show()

    print(f"All plots saved to {OUTPUT_DIR}/")