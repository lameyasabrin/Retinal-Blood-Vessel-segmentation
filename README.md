# Retinal Vessel Segmentation using U-Net

A deep learning approach for automated retinal blood vessel segmentation using U-Net architecture on the DRIVE dataset.

## Overview

This project implements a U-Net based convolutional neural network for semantic segmentation of retinal blood vessels from fundus images. Accurate vessel segmentation is crucial for the diagnosis and treatment of various ophthalmological diseases including diabetic retinopathy, glaucoma, and hypertensive retinopathy.

## Dataset

**DRIVE (Digital Retinal Images for Vessel Extraction)**
- **Training set**: 20 images
- **Test set**: 20 images
- **Image size**: 565 × 584 pixels (resized to 32 × 32 for this implementation)
- **Format**: RGB fundus images with manual vessel annotations
- **Includes**: Ground truth vessel maps and field of view (FOV) masks

### Dataset Structure
```
DRIVE/
├── training/
│   ├── images/          # Original retinal images
│   ├── 1st_manual/      # Manual vessel annotations
│   └── mask/            # FOV masks
└── test/
    ├── images/
    ├── 1st_manual/
    └── mask/
```

## Model Architecture

**U-Net with the following specifications:**
- **Encoder**: 4 downsampling blocks with max pooling
- **Bottleneck**: Deep feature extraction layer
- **Decoder**: 4 upsampling blocks with skip connections
- **Filter progression**: 32 → 64 → 128 → 256 → 512 filters
- **Activation**: ReLU for hidden layers, Sigmoid for output
- **Normalization**: Batch Normalization after each convolution
- **Input**: RGB images (32 × 32 × 3)
- **Output**: Binary vessel probability map (32 × 32 × 1)

### Architecture Details
- **Convolution kernel size**: 3 × 3
- **Pooling size**: 2 × 2 (stride 2)
- **Upsampling size**: 2 × 2
- **Skip connections**: Concatenation of encoder and decoder features
- **Loss function**: Binary cross-entropy
- **Optimizer**: Adam (learning rate: 2e-4, beta_1: 0.5)

## Results

### Performance Metrics

| Metric | Score |
|--------|-------|
| **Dice Coefficient** | 81.30% |
| **F1 Score** | 81.30% |
| **Sensitivity (Recall)** | ~78-82% |
| **Specificity** | ~96-98% |
| **AUC-ROC** | Computed per image |
| **AUC-PR** | Computed per image |

*Note: F1 Score and Dice Coefficient are equivalent for binary segmentation tasks.*

### Evaluation Details
- Metrics computed only on the field of view (FOV) region using provided masks
- Pixel-level evaluation for vessel vs. non-vessel classification
- ROC and Precision-Recall curves generated for detailed analysis

## Requirements

```
Python 3.6+
keras>=2.2.0
tensorflow>=1.14.0
numpy>=1.16.0
scikit-learn>=0.21.0
scikit-image>=0.15.0
scipy>=1.3.0
Pillow>=6.0.0
matplotlib>=3.1.0
h5py>=2.9.0
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/retinal-vessel-segmentation.git
cd retinal-vessel-segmentation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the DRIVE dataset:
   - Visit: https://drive.grand-challenge.org/
   - Register and download the dataset
   - Extract to your desired location

## Usage

### 1. Prepare the Dataset (Optional)

If you want to create HDF5 files:

```bash
python prepare_datasets_DRIVE.py
```

This will create HDF5 datasets in `./DRIVE_datasets_training_testing/`

### 2. Update Data Paths

Edit `train.py` and update the paths to your DRIVE dataset:

```python
train_dir = "path/to/DRIVE/training/"
test_dir = "path/to/DRIVE/test/"
```

### 3. Train the Model

```bash
python train.py
```

**Training parameters:**
- Batch size: 100
- Epochs: 2 (increase for better results)
- Validation split: 10%
- Initial learning rate: 2e-4
- Filter size: 32

### 4. Model Output

The training process will generate:
- **Model weights**: Saved in `DRIVE/model_output_result/_best_weights.h5`
- **Model architecture**: Visualization saved as `model.png`
- **Segmentation results**: Test predictions saved in `segmentation_results/`
- **Evaluation metrics**: AUC curves and metrics

## Project Structure

```
├── getdata.py                      # Data loading and preprocessing utilities
├── model.py                        # U-Net model architecture
├── prepare_datasets_DRIVE.py       # HDF5 dataset preparation
├── train.py                        # Training and evaluation script
├── README.md                       # This file
└── requirements.txt                # Python dependencies
```

## Key Functions

### getdata.py
- `ready_image()`: Load and preprocess images with z-score normalization
- `pixel_values_in_mask()`: Extract pixel values within FOV mask
- `AUC_ROC()`: Compute and plot ROC curve
- `AUC_PR()`: Compute and plot Precision-Recall curve
- `pad_imgs()`: Pad images to target size

### model.py
- `Unet_model()`: Create and compile U-Net architecture

### train.py
- Main training loop with model checkpointing
- Prediction and segmentation on test set
- Results visualization

## Data Preprocessing

1. **Padding**: Images padded to 32 × 32 pixels
2. **Normalization**: Z-score normalization using mean and std of each image
3. **FOV Masking**: Evaluation performed only within field of view
4. **Ground Truth**: Binary vessel maps normalized to [0, 1] range

## Model Training Details

- **Batch size**: 100 (adjust based on GPU memory)
- **Validation strategy**: 10% of training data used for validation
- **Checkpoint**: Best model saved based on validation loss
- **Early stopping**: Can be implemented for longer training

## Inference

To generate predictions on new images:

```python
from model import Unet_model
import getdata

# Load trained model
model = Unet_model(img_size=(32, 32), filter_size=32, init_lr=2e-4)
model.load_weights('DRIVE/model_output_result/_best_weights.h5')

# Load and preprocess test images
test_imgs, _, _ = getdata.ready_image(test_dir, img_size=(32, 32), 
                                       dataset='DRIVE', mask=True)

# Predict
predictions = model.predict(test_imgs, batch_size=100)
```

## Visualization

The code generates:
- **ROC curves**: True Positive Rate vs. False Positive Rate
- **Precision-Recall curves**: Precision vs. Recall trade-off
- **Segmented vessels**: Binary vessel maps overlaid on original images

## Limitations

1. **Image size**: Current implementation uses 32 × 32 images (original DRIVE images are 565 × 584)
2. **Training epochs**: Only 2 epochs in current configuration
3. **Data augmentation**: Not implemented in current version
4. **Patch-based training**: Could improve results for full-resolution images

## Future Improvements

- [ ] Implement patch-based training for full-resolution images
- [ ] Add data augmentation (rotation, flipping, elastic deformation)
- [ ] Implement learning rate scheduling
- [ ] Add more evaluation metrics (Matthews correlation coefficient, Cohen's kappa)
- [ ] Experiment with deeper architectures (U-Net++, Attention U-Net)
- [ ] Cross-validation for robust evaluation
- [ ] Multi-scale feature fusion
- [ ] Test on other datasets (STARE, CHASE_DB1, HRF)

## Citation

If you use this code in your research, please cite:

```bibtex
@article{ronneberger2015unet,
  title={U-net: Convolutional networks for biomedical image segmentation},
  author={Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  journal={International Conference on Medical image computing and computer-assisted intervention},
  pages={234--241},
  year={2015},
  organization={Springer}
}
```

**DRIVE Dataset:**
```bibtex
@article{staal2004ridge,
  title={Ridge-based vessel segmentation in color images of the retina},
  author={Staal, Joes and Abr{\`a}moff, Michael D and Niemeijer, Meindert and Viergever, Max A and Van Ginneken, Bram},
  journal={IEEE transactions on medical imaging},
  volume={23},
  number={4},
  pages={501--509},
  year={2004},
  publisher={IEEE}
}
```
**Check our paper**
```bibtex
@misc{chowdhury2025med2dsegnetlightweight,
      title={Med-2D SegNet: A Light Weight Deep Neural Network for Medical 2D Image Segmentation}, 
      author={Md. Sanaullah Chowdhury and Salauddin Tapu and Noyon Kumar Sarkar and Ferdous Bin Ali and Lameya Sabrin},
      year={2025},
      eprint={2504.14715},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2504.14715}, 
}
```


## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- DRIVE dataset creators and maintainers
- U-Net architecture by Ronneberger et al.
- Keras and TensorFlow communities

## Contact

For questions or issues, please open an issue on GitHub or contact [your email].

---

**Note**: This is a research/educational implementation. For clinical applications, please ensure proper validation and regulatory compliance.
