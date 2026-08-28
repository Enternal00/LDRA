import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# RGB-LCG
# ============================================================

class RGB_LCG(nn.Module):

    def __init__(self, c1=3, k=3, alpha_init=2.5, eps=1e-6):
        super().__init__()

        self.eps = eps

        self.act = nn.SiLU()

        self.mean_conv = nn.Conv2d(
            c1,
            c1,
            kernel_size=k,
            padding=k // 2,
            groups=c1,
            bias=False
        )

        self.mean_conv.weight.data.fill_(1.0 / (k * k))
        self.mean_conv.weight.requires_grad = False

        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, x):

        m = torch.abs(self.act(x)) + self.eps

        mu = self.mean_conv(m)

        contrast = m - mu

        w = 1.0 + self.alpha * contrast

        out = x * w

        return out, contrast


# ============================================================
# Parameters
# ============================================================

img_path = r'./assets/coco_indoor/0.jpg'

output_dir = r'./output/SCI_LCG'

os.makedirs(output_dir, exist_ok=True)

KERNEL_SIZE = 3
ALPHA = 9.5


# ============================================================
# Load Image
# ============================================================

img_bgr = cv2.imread(img_path)

if img_bgr is None:
    raise FileNotFoundError(img_path)

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

img_tensor = (
    torch.from_numpy(img_rgb)
    .float()
    .permute(2, 0, 1)
    .unsqueeze(0)
    / 255.0
)


# ============================================================
# Build Model
# ============================================================

model = RGB_LCG(
    c1=3,
    k=KERNEL_SIZE,
    alpha_init=ALPHA
)

model.eval()


# ============================================================
# Forward
# ============================================================

with torch.no_grad():

    enhanced, contrast = model(img_tensor)


# ============================================================
# Enhanced Image
# ============================================================

enhanced_img = (
    enhanced.squeeze(0)
    .permute(1, 2, 0)
    .numpy()
)

enhanced_img = np.clip(enhanced_img, 0, 1)


# ============================================================
# Contrast Response
# ============================================================

contrast_map = (
    contrast.mean(1)
    .squeeze(0)
    .numpy()
)

# smooth response for SCI visualization
contrast_map = cv2.GaussianBlur(
    contrast_map,
    (7, 7),
    0
)

# normalize
contrast_norm = (
    contrast_map - contrast_map.min()
) / (
    contrast_map.max() - contrast_map.min() + 1e-8
)


# ============================================================
# Soft Response-aware Overlay
# ============================================================

# inferno heatmap
heatmap = plt.cm.inferno(contrast_norm)[..., :3]

# response mask
# suppress weak background activation
mask = contrast_norm.copy()

# nonlinear enhancement
mask = np.power(mask, 1.8)

# threshold weak response
mask[mask < 0.25] = 0

# smooth mask
mask = cv2.GaussianBlur(mask, (11, 11), 0)

# expand to 3-channel
mask_3 = np.repeat(mask[..., None], 3, axis=2)

# normalized RGB
img_float = img_rgb / 255.0

# adaptive blending
overlay = (
    img_float * (1 - 0.55 * mask_3) +
    heatmap * (0.55 * mask_3)
)

overlay = np.clip(overlay, 0, 1)

# ============================================================
# Save Single Images
# ============================================================

plt.imsave(
    os.path.join(output_dir, "original.png"),
    img_rgb
)

plt.imsave(
    os.path.join(output_dir, "enhanced.png"),
    enhanced_img
)

plt.imsave(
    os.path.join(output_dir, "contrast_response.png"),
    contrast_norm,
    cmap='inferno'
)

plt.imsave(
    os.path.join(output_dir, "overlay_soft.png"),
    overlay
)


# ============================================================
# Publication Figure Panel
# ============================================================

fig, axes = plt.subplots(
    1,
    4,
    figsize=(18, 5)
)

titles = [
    "Input Image",
    "LCG Enhanced",
    "Contrast Response",
    "Response Overlay"
]

images = [
    img_rgb,
    enhanced_img,
    contrast_norm,
    overlay
]

cmaps = [
    None,
    None,
    'inferno',
    None
]

for ax, title, im, cmap in zip(axes, titles, images, cmaps):

    if cmap is None:
        ax.imshow(im)
    else:
        ax.imshow(im, cmap=cmap)

    ax.set_title(
        title,
        fontsize=15,
        fontweight='bold'
    )

    ax.axis('off')

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "figure_panel.png"),
    dpi=600,
    bbox_inches='tight'
)

plt.close()


# ============================================================
# Finish
# ============================================================

print("\nSaved to:", output_dir)

print(" - original.png")
print(" - enhanced.png")
print(" - contrast_response.png")
print(" - overlay_soft.png")
print(" - figure_panel.png")