# ============================================================
# CAP 5516 – Medical Image Computing
# Assignment 3: Parameter-Efficient Fine-Tuning for
# Nuclei Instance Segmentation (NuInsSeg)
#
# Model: MobileSAM (TinyViT Backbone)
# Method: LoRA (Low-Rank Adaptation)
#
# Task:
# - Nuclei Instance Segmentation on H&E Histology Images
# - Parameter-efficient fine-tuning using LoRA
#
# Evaluation:
# - 5-Fold Cross Validation
# - Metrics: Dice, AJI, PQ (Table 3 Alignment)
#
# Key Contributions:
# - LoRA applied to attention projection layers (qkv, proj)
# - Frozen backbone with lightweight trainable adapters
# - Efficient adaptation of foundation model to medical domain
#
# Author: Jamal Mapp
# ============================================================


!pip install -q torch torchvision tqdm numpy opencv-python scikit-image albumentations matplotlib scikit-learn scipy
!pip install -q git+https://github.com/ChaoningZhang/MobileSAM.git

import os
import cv2
import math
import numpy as np
import matplotlib.pyplot as plt

from glob import glob
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment
from skimage.measure import label

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold

from albumentations import Compose, Resize, Normalize, HorizontalFlip, VerticalFlip
from albumentations.pytorch import ToTensorV2

# -----------------------------
# Kaggle Authentication
# -----------------------------
KAGGLE_USERNAME = 'jamalmapp'
KAGGLE_KEY = 'PASTE_YOUR_KAGGLE_KEY_HERE'

os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
os.environ["KAGGLE_KEY"] = KAGGLE_KEY

# -----------------------------
# Download Dataset
# -----------------------------
!mkdir -p ./data
!kaggle datasets download -d ipateam/nuinsseg -p ./data --force
!unzip -q -o ./data/nuinsseg.zip -d ./data

# -----------------------------
# Dataset Pairing
# -----------------------------
BASE_DIR = "./data"

def list_files_recursive(folder):
    exts = [".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".npy"]
    files = []
    if not os.path.isdir(folder):
        return files

    for root, _, filenames in os.walk(folder):
        for f in filenames:
            if os.path.splitext(f)[1].lower() in exts:
                files.append(os.path.join(root, f))

    return sorted(files)

def get_image_mask_pairs(base_dir="./data"):
    pairs = []

    organ_dirs = [
        d for d in glob(os.path.join(base_dir, "*"))
        if os.path.isdir(d)
    ]

    print(f"Organ folders found: {len(organ_dirs)}")

    for organ_dir in organ_dirs:
        tissue_dir = os.path.join(organ_dir, "tissue images")

        possible_mask_dirs = [
            os.path.join(organ_dir, "label masks modify"),
            os.path.join(organ_dir, "label masks"),
            os.path.join(organ_dir, "mask binary"),
            os.path.join(organ_dir, "mask binary without border"),
            os.path.join(organ_dir, "mask binary without border erode"),
        ]

        if not os.path.isdir(tissue_dir):
            continue

        image_paths = list_files_recursive(tissue_dir)

        chosen_mask_dir = None
        mask_paths = []

        for md in possible_mask_dirs:
            temp_masks = list_files_recursive(md)
            if len(temp_masks) > 0:
                chosen_mask_dir = md
                mask_paths = temp_masks
                break

        print(
            f"{os.path.basename(organ_dir)} | "
            f"Images: {len(image_paths)} | "
            f"Masks: {len(mask_paths)} | "
            f"Mask folder: {os.path.basename(chosen_mask_dir) if chosen_mask_dir else 'None'}"
        )

        for i in range(min(len(image_paths), len(mask_paths))):
            pairs.append((image_paths[i], mask_paths[i]))

    return pairs

pairs = get_image_mask_pairs(BASE_DIR)

print(f"\nTotal paired image/mask samples found: {len(pairs)}")
print("Example pair:", pairs[0] if len(pairs) > 0 else "No pairs found")

assert len(pairs) > 0, "No image/mask pairs found."

# -----------------------------
# Dataset Class
# -----------------------------
class NuInsSegDataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def read_mask(self, mask_path):
        ext = os.path.splitext(mask_path)[1].lower()

        if ext == ".npy":
            mask = np.load(mask_path)
        else:
            mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        if mask is None:
            raise ValueError(f"Could not read mask: {mask_path}")

        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        return mask

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Could not read image: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        instance_mask = self.read_mask(mask_path)
        binary_mask = (instance_mask > 0).astype(np.uint8)

        if self.transform:
            aug = self.transform(image=image, mask=binary_mask)
            image = aug["image"]
            mask = aug["mask"].float().unsqueeze(0)
        else:
            image = torch.tensor(image / 255.0, dtype=torch.float32).permute(2, 0, 1)
            mask = torch.tensor(binary_mask, dtype=torch.float32).unsqueeze(0)

        return image, mask

train_transform = Compose([
    Resize(1024, 1024),
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.5),
    Normalize(),
    ToTensorV2()
])

val_transform = Compose([
    Resize(1024, 1024),
    Normalize(),
    ToTensorV2()
])

print(f"Dataset ready: {len(pairs)} samples")

# -----------------------------
# MobileSAM Load
# -----------------------------
from mobile_sam import sam_model_registry

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

!wget -q -O mobile_sam.pt https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt

sam_model = sam_model_registry["vit_t"](checkpoint="mobile_sam.pt")
sam_model.to(device)

# -----------------------------
# LoRA
# -----------------------------
class LoRALinear(nn.Module):
    def __init__(self, original_layer, r=8, alpha=16, dropout=0.0):
        super().__init__()

        self.original = original_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)

        in_features = original_layer.in_features
        out_features = original_layer.out_features

        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        for p in self.original.parameters():
            p.requires_grad = False

    def forward(self, x):
        base = self.original(x)
        update = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return base + self.scaling * update

def replace_linear_with_lora(module, target_keywords=("qkv", "proj"), r=8, alpha=16):
    count = 0

    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and any(k in name.lower() for k in target_keywords):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha))
            count += 1
        else:
            count += replace_linear_with_lora(child, target_keywords, r, alpha)

    return count

for p in sam_model.parameters():
    p.requires_grad = False

num_lora_layers = replace_linear_with_lora(
    sam_model.image_encoder,
    target_keywords=("qkv", "proj"),
    r=8,
    alpha=16
)

# Train LoRA + mask decoder
for p in sam_model.mask_decoder.parameters():
    p.requires_grad = True

total_params = sum(p.numel() for p in sam_model.parameters())
trainable_params = sum(p.numel() for p in sam_model.parameters() if p.requires_grad)

print(f"LoRA layers inserted: {num_lora_layers}")
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Trainable percentage: {100 * trainable_params / total_params:.4f}%")

# -----------------------------
# MobileSAM Wrapper
# -----------------------------
class MobileSAMBinarySeg(nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.sam = sam

    def forward(self, images):
        image_embeddings = self.sam.image_encoder(images)

        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
            points=None,
            boxes=None,
            masks=None
        )

        low_res_masks, _ = self.sam.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False
        )

        masks = F.interpolate(
            low_res_masks,
            size=(images.shape[-2], images.shape[-1]),
            mode="bilinear",
            align_corners=False
        )

        return masks

model = MobileSAMBinarySeg(sam_model).to(device)

# -----------------------------
# Loss + Metrics
# -----------------------------
THRESHOLD = 0.3

def dice_loss_with_bce(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)

    probs = torch.sigmoid(logits)
    intersection = (probs * target).sum(dim=(1,2,3))
    union = probs.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))

    dice = (2 * intersection + 1e-7) / (union + 1e-7)
    dice_loss = 1 - dice.mean()

    return 0.5 * bce + 0.5 * dice_loss

def dice_score_binary(logits, target, threshold=THRESHOLD):
    pred = (torch.sigmoid(logits) > threshold).float()
    target = (target > 0.5).float()

    intersection = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))

    return ((2 * intersection + 1e-7) / (union + 1e-7)).mean().item()

def compute_aji(gt_binary, pred_binary):
    gt = label(gt_binary.astype(np.uint8))
    pred = label(pred_binary.astype(np.uint8))

    gt_ids = [i for i in np.unique(gt) if i != 0]
    pred_ids = [i for i in np.unique(pred) if i != 0]

    if len(gt_ids) == 0 and len(pred_ids) == 0:
        return 1.0
    if len(gt_ids) == 0 or len(pred_ids) == 0:
        return 0.0

    intersection_sum = 0
    union_sum = 0
    used_pred = set()

    for gid in gt_ids:
        g = gt == gid
        best_iou = 0
        best_pid = None
        best_inter = 0
        best_union = 0

        for pid in pred_ids:
            if pid in used_pred:
                continue

            p = pred == pid
            inter = np.logical_and(g, p).sum()
            union = np.logical_or(g, p).sum()
            iou = inter / (union + 1e-7)

            if iou > best_iou:
                best_iou = iou
                best_pid = pid
                best_inter = inter
                best_union = union

        if best_pid is not None:
            used_pred.add(best_pid)
            intersection_sum += best_inter
            union_sum += best_union
        else:
            union_sum += g.sum()

    for pid in pred_ids:
        if pid not in used_pred:
            union_sum += (pred == pid).sum()

    return intersection_sum / (union_sum + 1e-7)

def compute_pq(gt_binary, pred_binary, iou_threshold=0.5):
    gt = label(gt_binary.astype(np.uint8))
    pred = label(pred_binary.astype(np.uint8))

    gt_ids = [i for i in np.unique(gt) if i != 0]
    pred_ids = [i for i in np.unique(pred) if i != 0]

    if len(gt_ids) == 0 and len(pred_ids) == 0:
        return 1.0
    if len(gt_ids) == 0 or len(pred_ids) == 0:
        return 0.0

    iou_matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float32)

    for i, gid in enumerate(gt_ids):
        g = gt == gid
        for j, pid in enumerate(pred_ids):
            p = pred == pid
            inter = np.logical_and(g, p).sum()
            union = np.logical_or(g, p).sum()
            iou_matrix[i, j] = inter / (union + 1e-7)

    gt_match, pred_match = linear_sum_assignment(-iou_matrix)

    tp = 0
    sum_iou = 0.0
    used_gt = set()
    used_pred = set()

    for i, j in zip(gt_match, pred_match):
        if iou_matrix[i, j] >= iou_threshold:
            tp += 1
            sum_iou += iou_matrix[i, j]
            used_gt.add(i)
            used_pred.add(j)

    fp = len(pred_ids) - len(used_pred)
    fn = len(gt_ids) - len(used_gt)

    return sum_iou / (tp + 0.5 * fp + 0.5 * fn + 1e-7)

# -----------------------------
# Train One Fold
# -----------------------------
def train_one_fold(fold, train_idx, val_idx, epochs=5, batch_size=1, lr=1e-4):
    print(f"\n========== Fold {fold} ==========")

    train_pairs = [pairs[i] for i in train_idx]
    val_pairs = [pairs[i] for i in val_idx]

    train_ds = NuInsSegDataset(train_pairs, transform=train_transform)
    val_ds = NuInsSegDataset(val_pairs, transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, masks in tqdm(train_loader, desc=f"Fold {fold} Epoch {epoch+1}/{epochs}"):
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            loss = dice_loss_with_bce(logits, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Fold {fold} Epoch {epoch+1} Loss: {total_loss / len(train_loader):.4f}")

    model.eval()
    dice_list, aji_list, pq_list = [], [], []

    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc=f"Validating Fold {fold}"):
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            dice_list.append(dice_score_binary(logits, masks, THRESHOLD))

            pred_np = (torch.sigmoid(logits)[0,0].cpu().numpy() > THRESHOLD).astype(np.uint8)
            gt_np = (masks[0,0].cpu().numpy() > 0.5).astype(np.uint8)

            aji_list.append(compute_aji(gt_np, pred_np))
            pq_list.append(compute_pq(gt_np, pred_np))

    results = {
        "fold": fold,
        "dice": float(np.mean(dice_list)),
        "aji": float(np.mean(aji_list)),
        "pq": float(np.mean(pq_list))
    }

    print(results)
    return results, val_ds

# -----------------------------
# Five-Fold Cross Validation
# -----------------------------
EPOCHS = 5
BATCH_SIZE = 1
LR = 1e-4

kf = KFold(n_splits=5, shuffle=True, random_state=42)

all_results = []
last_val_ds = None

for fold, (train_idx, val_idx) in enumerate(kf.split(pairs), start=1):
    fold_results, last_val_ds = train_one_fold(
        fold,
        train_idx,
        val_idx,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LR
    )
    all_results.append(fold_results)

print("\n========== FINAL 5-FOLD RESULTS ==========")
for r in all_results:
    print(f"Fold {r['fold']}: Dice={r['dice']:.4f}, AJI={r['aji']:.4f}, PQ={r['pq']:.4f}")

avg_dice = np.mean([r["dice"] for r in all_results])
avg_aji = np.mean([r["aji"] for r in all_results])
avg_pq = np.mean([r["pq"] for r in all_results])

print("\nAverage Results:")
print(f"Dice: {avg_dice:.4f}")
print(f"AJI:  {avg_aji:.4f}")
print(f"PQ:   {avg_pq:.4f}")

print("\nParameter Report:")
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Trainable percentage: {100 * trainable_params / total_params:.4f}%")

# -----------------------------
# Visual Results
# -----------------------------
def show_prediction_examples(dataset, n=5):
    model.eval()

    for i in range(min(n, len(dataset))):
        image, mask = dataset[i]
        image_input = image.unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(image_input)
            pred = (torch.sigmoid(logits)[0,0].cpu().numpy() > THRESHOLD).astype(np.uint8)

        img_np = image.permute(1,2,0).cpu().numpy()
        gt_np = mask[0].cpu().numpy()

        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-7)

        plt.figure(figsize=(14,4))

        plt.subplot(1,3,1)
        plt.imshow(img_np)
        plt.title("Input H&E Image")
        plt.axis("off")

        plt.subplot(1,3,2)
        plt.imshow(gt_np, cmap="gray")
        plt.title("Ground Truth Mask")
        plt.axis("off")

        plt.subplot(1,3,3)
        plt.imshow(pred, cmap="gray")
        plt.title("Predicted Mask")
        plt.axis("off")

        plt.show()

print("\nShowing visual prediction examples from last validation fold...")
show_prediction_examples(last_val_ds, n=5)