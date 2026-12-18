# Nuclei Instance Segmentation – MobileSAM + LoRA Fine-Tuning

This project implements a deep learning pipeline for nuclei segmentation in histopathology images using a foundation model approach. The workflow applies parameter-efficient fine-tuning to MobileSAM using Low-Rank Adaptation (LoRA) on the NuInsSeg dataset.

The project evaluates segmentation performance using Dice, Aggregated Jaccard Index (AJI), and Panoptic Quality (PQ), while analyzing generalization through 5-fold cross-validation.

## The workflow includes:

* Download and prepare the NuInsSeg dataset from Kaggle.
* Automatically detect and pair tissue images with corresponding segmentation masks.
* Apply preprocessing and augmentation using Albumentations.

Train a parameter-efficient segmentation model:

* MobileSAM (TinyViT backbone)
* LoRA applied to attention projection layers (qkv, proj)
* Frozen backbone with lightweight trainable adapters
* Fine-tuning with BCE + Dice loss
* 5-fold cross-validation for robust evaluation
* Compute Dice, AJI, and PQ metrics
* Generate visual comparisons between predictions and ground truth masks

## Dataset

The dataset used is from Kaggle: NuInsSeg – Nuclei Instance Segmentation Dataset

* Contains H&E-stained histological images
* Pixel-wise annotated nuclei segmentation masks
* Covers multiple human and mouse organs

Dataset download is handled programmatically using the Kaggle API.

## Setup

You can install dependencies using either **conda** or **pip**:

### Option 1: Conda (recommended for reproducibility)

```bash
conda env create -f environment.yml
conda activate nuinsseg-lora-mobilesam
```

### Option 2: pip (Colab / lightweight setup)

```bash
pip install -r requirements.txt
```

### Configuration

Kaggle Authentication

This project requires Kaggle API credentials to download the dataset.
Open `nuinsseg_lora_mobilesam.py` and replace:

```python
KAGGLE_USERNAME = "YOUR_USERNAME"
KAGGLE_KEY = "YOUR_KAGGLE_KEY"
```

## Usage

Run the main script `nuinsseg_lora_mobilesam.py` to:

* Download and extract the NuInsSeg dataset
* Initialize the MobileSAM model
* Apply LoRA for parameter-efficient fine-tuning
* Train the model using 5-fold cross-validation (5 epochs per fold)
* Compute segmentation metrics (Dice, AJI, PQ)
* Visualize predicted masks vs ground truth

The script outputs:

* Fold-wise segmentation performance (Dice, AJI, PQ)
* Average performance across all folds
* Parameter statistics (total vs trainable parameters)
* Example segmentation visualizations

## Output

Segmentation Results:

* Dice Score
* Aggregated Jaccard Index (AJI)
* Panoptic Quality (PQ)

Cross-Validation:

* 5-fold evaluation demonstrating model generalization

Visual Results:

* Input H&E image
* Ground truth segmentation mask
* Predicted segmentation mask

Comparative analysis demonstrating the effectiveness of parameter-efficient fine-tuning using LoRA for adapting a foundation model to medical image segmentation.

## Results (as reported in the project report)

From Table 1 of [`NuInsSeg_MobileSAM_LoRA.pdf`](./NuInsSeg_MobileSAM_LoRA.pdf):

| Fold | Dice | AJI | PQ |
|-----:|-----:|----:|---:|
| 1 | 0.6481 | 0.3693 | 0.3334 |
| 2 | 0.6489 | 0.4095 | 0.3661 |
| 3 | 0.6689 | 0.4495 | 0.3962 |
| 4 | 0.7317 | 0.4757 | 0.4331 |
| 5 | 0.7395 | 0.4897 | 0.4364 |
| **Average** | **0.6874** | **0.4388** | **0.3930** |

The report also gives total parameters 10,219,180, trainable parameters 4,147,428 (40.58%).

> **Evidence class.** These values are as reported in the project report. The fold outputs are not stored in this repository, so they have not been independently recomputed. A separate review of this pipeline's metric definitions and cross-validation procedure is still open, so treat these numbers as provisional until that review is closed.

## Qualitative Results

Each figure shows the input H&E image, the ground-truth mask, and the predicted mask:

| | |
|---|---|
| ![Example 1](Figures/prediction_example_1.png) | ![Example 2](Figures/prediction_example_2.png) |
| ![Example 3](Figures/prediction_example_3.png) | ![Example 4](Figures/prediction_example_4.png) |
| ![Example 5](Figures/prediction_example_5.png) | |

---

## Repository Contents

| File | Description |
|------|-------------|
| `nuinsseg_lora_mobilesam.py` | Training and evaluation script. It was written for Google Colab and contains `!` shell commands. |
| `NuInsSeg_MobileSAM_LoRA.pdf` | Project report (3 pages). |
| `Figures/prediction_example_1.png` … `prediction_example_5.png` | Prediction examples (previously named `Unknown*.png`). |
| `requirements.txt`, `environment.yml` | Dependencies. MobileSAM is installed from GitHub and is not pinned to a commit. |
| `CITATION.cff` | Citation metadata. |
| `LICENSE` | MIT License. |
