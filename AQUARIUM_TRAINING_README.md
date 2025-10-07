# Training RF-DETR with Aquarium Dataset (COCO Format)

This guide explains how to train RF-DETR using your Aquarium dataset in COCO format.

## Dataset Structure

### COCO Format (Roboflow)
Your Aquarium dataset in COCO format:

```
datasets/coco/Aquarium Combined.v2-raw-1024.coco/
├── train/
│   ├── _annotations.coco.json  # COCO annotations for training
│   └── [image files...]
├── valid/
│   ├── _annotations.coco.json  # COCO annotations for validation
│   └── [image files...]
└── test/
    ├── _annotations.coco.json  # COCO annotations for testing (optional)
    └── [image files...]
```

### YOLO Format
Your Aquarium dataset in YOLO format:

```
datasets/yolo/Aquarium Combined.v2-raw-1024.yolov8/
├── data.yaml              # Dataset configuration with class names
├── train/
│   ├── images/           # Training images
│   └── labels/           # YOLO format annotation files (.txt)
├── valid/                # Note: uses 'valid' not 'val'
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## Key Configuration

### Dataset Settings
- **dataset_file**: `"roboflow"` for COCO format or `"yolo"` for YOLO format
- **dataset_dir**: Path to your dataset root directory (containing data.yaml for YOLO)
- **num_classes**: Automatically detected from annotation files (7 for Aquarium)
- **class_names**: Automatically detected from annotation files

### Model Configuration
- **encoder**: Choose from available backbones (dinov2_windowed_small, dinov2_windowed_base)
- **resolution**: Input image resolution (560 for base model)
- **num_classes**: Must match your dataset's class count

### Training Settings
- **lr**: Learning rate (1e-4 is a good starting point)
- **batch_size**: Batch size per GPU (4 for base model)
- **grad_accum_steps**: Gradient accumulation steps (4 = effective batch size of 16)
- **epochs**: Number of training epochs (10-100 depending on dataset size)

## Running Training

### Option 1: Using the Provided Scripts

I've created training scripts for both COCO and YOLO formats:

**For COCO format:**
```bash
python train_aquarium.py
```

**For YOLO format:**
```bash
python train_aquarium_yolo.py
```

### Option 2: Manual Setup

**For COCO format:**
```python
from rfdetr.config import RFDETRBaseConfig, TrainConfig
from rfdetr import RFDETRBase

# Model configuration
model_config = RFDETRBaseConfig()

# Training configuration
train_config = TrainConfig(
    dataset_file="roboflow",
    dataset_dir="/path/to/your/aquarium/coco/dataset",
    lr=1e-4,
    batch_size=4,
    grad_accum_steps=4,
    epochs=10,
    output_dir="/path/to/output/directory",
    multi_scale=True,
    expanded_scales=True,
    square_resize_div_64=True,
    tensorboard=True
)

# Initialize and train
model = RFDETRBase(config=model_config)
model.train(**train_config.dict())
```

**For YOLO format:**
```python
from rfdetr.config import RFDETRBaseConfig, TrainConfig
from rfdetr import RFDETRBase

# Model configuration
model_config = RFDETRBaseConfig()

# Training configuration
train_config = TrainConfig(
    dataset_file="yolo",
    dataset_dir="/path/to/your/aquarium/yolo/dataset",
    lr=1e-4,
    batch_size=4,
    grad_accum_steps=4,
    epochs=10,
    output_dir="/path/to/output/directory",
    multi_scale=True,
    expanded_scales=True,
    square_resize_div_64=True,
    tensorboard=True
)

# Initialize and train
model = RFDETRBase(config=model_config)
model.train(**train_config.dict())
```

### Option 3: Command Line Interface

You can also use the CLI if available:

```bash
python -m rfdetr.cli.main train \
    --dataset_file roboflow \
    --dataset_dir /path/to/your/aquarium/dataset \
    --output_dir /path/to/output \
    --num_classes 7 \
    --class_names fish jellyfish penguin puffin shark starfish stingray \
    --epochs 10 \
    --batch_size 4 \
    --lr 1e-4
```

## Aquarium Dataset Classes

The Aquarium dataset contains 7 classes:
1. fish
2. jellyfish
3. penguin
4. puffin
5. shark
6. starfish
7. stingray

## Training Tips

### Hardware Requirements
- **GPU Memory**: RF-DETR Base requires ~8GB VRAM with batch_size=4
- **System RAM**: ~16GB recommended for large datasets
- **Storage**: ~10GB for model weights and logs

### Performance Optimization
- **Multi-scale training**: `multi_scale=True` improves robustness
- **Square resize**: `square_resize_div_64=True` optimizes for DINOv2
- **Gradient accumulation**: Use `grad_accum_steps` to simulate larger batches
- **Mixed precision**: Automatic with `amp=True` (default)

### Monitoring Training
- **TensorBoard**: Set `tensorboard=True` for detailed logging
- **Validation**: Runs automatically after each epoch
- **Early stopping**: Configure patience if needed

## Output Structure

```
output/aquarium_training/
├── checkpoints/
│   ├── checkpoint_best.pth       # Best validation model
│   ├── checkpoint_latest.pth     # Latest model
│   └── checkpoint_*.pth          # Epoch checkpoints
├── tensorboard/                  # Training logs
├── test_results/                 # Test set predictions
└── logs/                         # Training logs
```

## Troubleshooting

### Common Issues

1. **Out of Memory**
   - Reduce `batch_size` to 2 or 1
   - Increase `grad_accum_steps` proportionally
   - Use a smaller model variant (Nano/Small)

2. **Slow Training**
   - Reduce `multi_scale` to `False`
   - Set `expanded_scales=False`
   - Use `square_resize_div_64=False`

3. **Dataset Not Found**
   - Verify `dataset_dir` path is correct
   - Check that annotation files exist in train/valid folders
   - Ensure images are in the same directories as annotations

### Getting Help

If you encounter issues:
1. Check the training logs in `output/aquarium_training/logs/`
2. Verify your dataset structure matches the expected format
3. Ensure all dependencies are installed
4. Check GPU memory usage during training

## Next Steps

After training completes:
1. Evaluate the model on your test set
2. Fine-tune hyperparameters based on validation results
3. Deploy the model using the provided export tools
4. Consider ensemble training with different model sizes

The trained model will be saved as `checkpoint_best.pth` in your output directory and can be used for inference or further fine-tuning.
