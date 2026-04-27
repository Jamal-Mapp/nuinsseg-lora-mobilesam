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
Open the notebook/script and replace:

```python
KAGGLE_USERNAME = "YOUR_USERNAME"
KAGGLE_KEY = "YOUR_KAGGLE_KEY"
```

## Usage

Run the main notebook/script to:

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
