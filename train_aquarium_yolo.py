#!/usr/bin/env python3
"""
Training script for RF-DETR with Aquarium dataset in YOLO format
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rfdetr.config import RFDETRBaseConfig, TrainConfig
from rfdetr import RFDETRBase

def main():
    # Configuration for RF-DETR Base model
    model_config = RFDETRBaseConfig()

    # Training configuration
    train_config = TrainConfig(
        # Dataset settings - use YOLO format
        dataset_file="yolo",  # Use YOLO format loader
        dataset_dir="/Users/bahadirakdemir/workspace/rf-detr/datasets/yolo/Aquarium Combined.v2-raw-1024.yolov8",

        # Training hyperparameters
        lr=1e-4,
        batch_size=4,
        grad_accum_steps=4,
        epochs=10,

        # Output settings
        output_dir="/Users/bahadirakdemir/workspace/rf-detr/output/aquarium_yolo_training",

        # Training optimizations
        multi_scale=True,
        expanded_scales=True,
        square_resize_div_64=True,

        # Logging
        tensorboard=True,
        run_test=True
    )

    # Initialize model
    model = RFDETRBase(config=model_config)

    # Start training
    model.train(
        dataset_dir=train_config.dataset_dir,
        epochs=train_config.epochs,
        batch_size=train_config.batch_size,
        grad_accum_steps=train_config.grad_accum_steps,
        lr=train_config.lr,
        output_dir=train_config.output_dir,
        dataset_file=train_config.dataset_file,
        multi_scale=train_config.multi_scale,
        expanded_scales=train_config.expanded_scales,
        square_resize_div_64=train_config.square_resize_div_64,
        tensorboard=train_config.tensorboard,
        run_test=train_config.run_test
    )

if __name__ == "__main__":
    main()
