# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""
YOLO format dataset loader with attribute support.
Supports both standard YOLO format and YOLO with attributes.
"""

import os
import yaml
import torch
import torchvision.transforms.functional as F
from pathlib import Path
from PIL import Image

import rfdetr.datasets.transforms as T
from rfdetr.datasets.coco import make_coco_transforms, make_coco_transforms_square_div_64
import torch


class ConvertYolo(object):
    """Convert YOLO annotations to the format expected by the training engine."""

    def __init__(self):
        pass

    def _process_attributes(self, anno, keep_mask):
        """
        Process attributes from annotations.
        Supports classification (categorical strings) and regression (numerical) attributes only.
        String-to-number mapping is handled at the COCO format level.
        Handles sparse attributes by padding with default values.

        Args:
            anno: List of annotation objects
            keep_mask: Boolean mask for valid annotations

        Returns:
            dict: Dictionary with attribute names as keys and processed tensors as values
        """
        if not anno:
            return {}

        attributes = {}
        # First pass: discover all attribute names, types, and classification categories
        attr_info = {}
        for obj in anno:
            if "attributes" in obj:
                for attr_name, attr_value in obj["attributes"].items():
                    if attr_name not in attr_info:
                        # Determine attribute type
                        if isinstance(attr_value, (int, float)):
                            attr_info[attr_name] = {"type": "regression", "categories": None}
                        elif isinstance(attr_value, str):
                            attr_info[attr_name] = {"type": "classification", "categories": {}}
                        else:
                            continue  # Skip unsupported types

                    # Build category mapping for classification attributes
                    if attr_info[attr_name]["type"] == "classification":
                        if attr_value not in attr_info[attr_name]["categories"]:
                            # Assign a new integer ID for the new category
                            attr_info[attr_name]["categories"][attr_value] = len(attr_info[attr_name]["categories"])

        # If no attributes are found in any annotation, return empty dict
        if not attr_info:
            return {}

        # Second pass: create tensors, populating with defaults for missing attributes
        for attr_name, info in attr_info.items():
            values = []
            attr_type = info["type"]

            for obj in anno:
                # Get the attribute value, or a default if missing
                attr_value = obj.get("attributes", {}).get(attr_name)

                if attr_type == "regression":
                    # Default to 0.0 for missing regression attributes
                    values.append(float(attr_value) if attr_value is not None else 0.0)

                elif attr_type == "classification":
                    # Default to -1 for missing classification attributes
                    if attr_value is not None:
                        category_id = info["categories"][attr_value]
                        values.append(category_id)
                    else:
                        values.append(-1)

            # Convert the full list to a tensor
            if attr_type == "regression":
                attr_tensor = torch.tensor(values, dtype=torch.float32)
            elif attr_type == "classification":
                attr_tensor = torch.tensor(values, dtype=torch.int64)

            # Now, filter the tensor using the keep_mask
            attributes[attr_name] = attr_tensor[keep_mask]

            # Store the category mapping for classification attributes
            if info["categories"] is not None:
                attributes[f"{attr_name}_categories"] = info["categories"]

        return attributes

    def __call__(self, image, target):
        # Fallback for image_id
        image_id = target.get("image_id", torch.tensor([0]))

        # Get image dimensions
        if isinstance(image, Image.Image):
            w, h = image.size
        elif hasattr(image, 'shape'):
            # Assumes tensor in CHW format
            h, w = image.shape[-2:]
        else:
            # Fallback if type is unknown
            w, h = 640, 640

        anno = target.get("annotations", [])

        # Filter out invalid or empty annotations
        anno = [obj for obj in anno if obj.get("bbox") and (obj.get("iscrowd", 0) == 0)]

        if not anno:
            # Handle case with no valid annotations
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros(0, dtype=torch.int64),
                "image_id": image_id,
                "area": torch.zeros(0, dtype=torch.float32),
                "iscrowd": torch.zeros(0, dtype=torch.int64),
                "orig_size": torch.as_tensor([int(h), int(w)]),
                "size": torch.as_tensor([int(h), int(w)])
            }
            return image, target

        # Extract annotations
        boxes = [obj["bbox"] for obj in anno]
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)

        # Convert from XYWH to XYXY
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        # Add area and iscrowd
        area = torch.tensor([obj.get("area", 0) for obj in anno], dtype=torch.float32)
        iscrowd = torch.tensor([obj.get("iscrowd", 0) for obj in anno], dtype=torch.int64)

        # Filter out zero-area boxes
        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])

        target = {}
        target["boxes"] = boxes[keep]
        target["labels"] = classes[keep]
        target["image_id"] = image_id
        target["area"] = area[keep]
        target["iscrowd"] = iscrowd[keep]

        # Process attributes
        attributes = self._process_attributes(anno, keep)
        if attributes:
            target["attributes"] = attributes

        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])

        return image, target


class YoloDetection(torch.utils.data.Dataset):
    """
    YOLO format dataset loader with attribute support.

    Expected directory structure:
    dataset_dir/
    ├── train/
    │   ├── images/          # Image files
    │   └── labels/          # .txt annotation files
    ├── val/
    │   ├── images/
    │   └── labels/
    └── data.yaml            # Dataset config with attribute definitions
    """

    def __init__(self, root, image_set, transforms, attribute_config=None):
        self.root = Path(root)
        self.image_set = image_set
        self.transforms = transforms
        self.attribute_config = attribute_config or {}
        self.prepare = ConvertYolo()

        # Load attribute definitions from YAML if provided
        self.attribute_definitions = {}
        if attribute_config:
            self._load_attribute_definitions()

        # Get image and annotation paths
        self.image_dir = self.root / image_set / "images"
        self.label_dir = self.root / image_set / "labels"

        if not self.image_dir.exists() or not self.label_dir.exists():
            raise ValueError(f"YOLO dataset structure not found in {self.root / image_set}")

        # Get all image files
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        self.image_files = []
        for ext in image_extensions:
            self.image_files.extend(list(self.image_dir.glob(f"*{ext}")))
            self.image_files.extend(list(self.image_dir.glob(f"*{ext.upper()}")))

        if not self.image_files:
            raise ValueError(f"No image files found in {self.image_dir}")

        # Sort for consistency
        self.image_files.sort()

    def _load_attribute_definitions(self):
        """Load attribute definitions from YAML config."""
        try:
            if isinstance(self.attribute_config, str):
                with open(self.attribute_config, 'r') as f:
                    config = yaml.safe_load(f)
            else:
                config = self.attribute_config

            # Extract attribute definitions
            if 'attributes' in config:
                for attr_name, attr_def in config['attributes'].items():
                    if isinstance(attr_def, dict) and 'categories' in attr_def:
                        # Classification attribute with categories
                        self.attribute_definitions[attr_name] = {
                            'type': 'classification',
                            'categories': attr_def['categories']  # dict: string -> int
                        }
                    elif isinstance(attr_def, dict) and 'type' in attr_def:
                        # Other attribute types (regression, etc.)
                        self.attribute_definitions[attr_name] = attr_def
                    else:
                        # Default to classification
                        if isinstance(attr_def, list):
                            # List of category names
                            self.attribute_definitions[attr_name] = {
                                'type': 'classification',
                                'categories': {name: i for i, name in enumerate(attr_def)}
                            }
                        elif isinstance(attr_def, dict):
                            # Dict of name -> id
                            self.attribute_definitions[attr_name] = {
                                'type': 'classification',
                                'categories': attr_def
                            }

        except Exception as e:
            print(f"Warning: Could not load attribute definitions: {e}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        img = Image.open(img_path).convert('RGB')

        # Get corresponding label file
        label_path = self.label_dir / f"{img_path.stem}.txt"

        # Parse annotations
        annotations = []
        if label_path.exists():
            annotations = self._parse_yolo_annotation(label_path, img.size)

        # Create target dict
        target = {
            "annotations": annotations,
            "image_id": torch.tensor([idx])  # Add image_id
        }

        # Apply transforms
        if self.transforms is not None:
            img, target = self.transforms(img, target)

        # Convert YOLO format to expected training format
        img, target = self.prepare(img, target)

        return img, target

    def _parse_yolo_annotation(self, label_path, img_size):
        """Parse YOLO annotation file with attribute support."""
        annotations = []

        try:
            with open(label_path, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue

                    parts = line.split()
                    if len(parts) < 5:
                        print(f"Warning: Invalid annotation format in {label_path}:{line_num}")
                        continue

                    # Parse standard YOLO fields
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        # Convert from normalized YOLO format to pixel coordinates
                        img_w, img_h = img_size
                        x = (x_center - width/2) * img_w
                        y = (y_center - height/2) * img_h
                        w = width * img_w
                        h = height * img_h

                        annotation = {
                            "bbox": [x, y, w, h],
                            "category_id": class_id,
                            "area": w * h,
                            "iscrowd": 0
                        }

                        # Parse attributes if present
                        if len(parts) > 5:
                            attributes = self._parse_attributes(parts[5:])
                            if attributes:
                                annotation["attributes"] = attributes

                        annotations.append(annotation)

                    except (ValueError, IndexError) as e:
                        print(f"Warning: Could not parse line {line_num} in {label_path}: {e}")
                        continue

        except FileNotFoundError:
            # No annotation file - empty annotations
            pass
        except Exception as e:
            print(f"Warning: Error reading {label_path}: {e}")

        return annotations

    def _parse_attributes(self, attr_parts):
        """Parse attribute values from YOLO annotation line."""
        if not attr_parts or not self.attribute_definitions:
            return {}

        attributes = {}
        attr_idx = 0

        for attr_name, attr_def in self.attribute_definitions.items():
            if attr_idx >= len(attr_parts):
                break

            try:
                attr_value = attr_parts[attr_idx]

                if attr_def['type'] == 'classification':
                    # Classification: value should be numerical ID
                    attr_id = int(float(attr_value))
                    # Convert back to string if we have the mapping
                    if 'categories' in attr_def:
                        categories = attr_def['categories']
                        # Find the string key for this ID
                        for str_key, int_id in categories.items():
                            if int_id == attr_id:
                                attributes[attr_name] = str_key
                                break
                        else:
                            # Unknown ID, store as-is
                            attributes[attr_name] = attr_id
                    else:
                        attributes[attr_name] = attr_id

                elif attr_def['type'] == 'regression':
                    # Regression: store as float
                    attributes[attr_name] = float(attr_value)

                attr_idx += 1

            except (ValueError, IndexError) as e:
                print(f"Warning: Could not parse attribute {attr_name}: {e}")
                attr_idx += 1
                continue

        return attributes


def build(image_set, args, resolution):
    """Build YOLO dataset with attribute support."""
    root = Path(args.dataset_dir)
    assert root.exists(), f'provided YOLO dataset path {root} does not exist'

    # Handle both 'val' and 'valid' folder names for validation set
    actual_image_set = image_set
    if image_set == "val":
        # Check if 'val' folder exists, otherwise use 'valid'
        if not (root / "val").exists() and (root / "valid").exists():
            actual_image_set = "valid"

    # Check for data.yaml file (optional)
    yaml_path = root / "data.yaml"
    attribute_config = None
    if yaml_path.exists():
        try:
            with open(yaml_path, 'r') as f:
                config = yaml.safe_load(f)
                if 'attributes' in config:
                    attribute_config = yaml_path
        except Exception as e:
            print(f"Warning: Could not load {yaml_path}: {e}")

    # Choose transforms based on settings
    try:
        square_resize = args.square_resize
    except:
        square_resize = False

    try:
        square_resize_div_64 = args.square_resize_div_64
    except:
        square_resize_div_64 = False

    if square_resize_div_64:
        transforms = make_coco_transforms_square_div_64(image_set, resolution,
                                                         multi_scale=args.multi_scale,
                                                         expanded_scales=args.expanded_scales)
    else:
        transforms = make_coco_transforms(image_set, resolution,
                                           multi_scale=args.multi_scale,
                                           expanded_scales=args.expanded_scales)

    return YoloDetection(root, actual_image_set, transforms, attribute_config)


def analyze_yolo_dataset_attributes(dataset_path):
    """
    Analyze a YOLO dataset to discover attribute information.

    Args:
        dataset_path (str): Path to YOLO dataset directory

    Returns:
        dict: Dictionary containing attribute analysis results
    """
    root = Path(dataset_path)
    analysis = {
        "total_images": 0,
        "total_annotations": 0,
        "total_categories": 0,
        "attributes_found": {},
        "attribute_types": {},
        "attribute_examples": {},
        "attribute_definitions": {}
    }

    # Count images
    for split in ["train", "val", "test"]:
        image_dir = root / split / "images"
        if image_dir.exists():
            image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
            for ext in image_extensions:
                analysis["total_images"] += len(list(image_dir.glob(f"*{ext}")))
                analysis["total_images"] += len(list(image_dir.glob(f"*{ext.upper()}")))

    # Analyze labels for attributes
    for split in ["train", "val", "test"]:
        label_dir = root / split / "labels"
        if label_dir.exists():
            for label_file in label_dir.glob("*.txt"):
                with open(label_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue

                        parts = line.split()
                        if len(parts) >= 5:
                            analysis["total_annotations"] += 1

                            # Check for attributes
                            if len(parts) > 5:
                                # We have attributes - analyze them
                                attr_parts = parts[5:]

                                # Try to load attribute definitions from YAML
                                yaml_path = root / "data.yaml"
                                if yaml_path.exists() and not analysis["attribute_definitions"]:
                                    try:
                                        with open(yaml_path, 'r') as f:
                                            config = yaml.safe_load(f)
                                            if 'attributes' in config:
                                                analysis["attribute_definitions"] = config['attributes']
                                    except:
                                        pass

                                # Analyze attribute values
                                if analysis["attribute_definitions"]:
                                    attr_idx = 0
                                    for attr_name, attr_def in analysis["attribute_definitions"].items():
                                        if attr_idx >= len(attr_parts):
                                            break

                                        try:
                                            attr_value = attr_parts[attr_idx]

                                            if attr_name not in analysis["attributes_found"]:
                                                analysis["attributes_found"][attr_name] = 0
                                                analysis["attribute_examples"][attr_name] = []

                                                if isinstance(attr_def, dict) and 'categories' in attr_def:
                                                    analysis["attribute_types"][attr_name] = "classification"
                                                else:
                                                    analysis["attribute_types"][attr_name] = "regression"

                                            analysis["attributes_found"][attr_name] += 1

                                            if len(analysis["attribute_examples"][attr_name]) < 3:
                                                analysis["attribute_examples"][attr_name].append(attr_value)

                                        except (ValueError, IndexError):
                                            pass

                                        attr_idx += 1

    return analysis


def create_example_yolo_dataset():
    """Create an example YOLO dataset with attributes for testing."""

    # Example data.yaml
    data_yaml = """
train: ./train
val: ./val

# Number of classes
nc: 2

# Class names
names: ['person', 'car']

# Attribute definitions
attributes:
  color:
    categories:
      red: 0
      blue: 1
      green: 2
  size:
    categories:
      small: 0
      medium: 1
      large: 2
  occlusion:
    type: regression
    min: 0.0
    max: 1.0
"""

    # Example annotations with attributes
    train_labels = """
0 0.5 0.5 0.2 0.2 0 2 0.3    # person, red, large, occlusion=0.3
1 0.3 0.4 0.1 0.1 1 1 0.1    # car, blue, medium, occlusion=0.1
"""

    val_labels = """
0 0.6 0.6 0.15 0.15 2 0 0.2  # person, green, small, occlusion=0.2
"""

    return {
        "data_yaml": data_yaml,
        "train_labels": train_labels,
        "val_labels": val_labels
    }


def demonstrate_yolo_attributes():
    """Demonstrate YOLO format with attributes."""
    print("=== YOLO Format with Attributes Demo ===")

    # Create example data
    example = create_example_yolo_dataset()

    print("1. Example data.yaml (attribute definitions):")
    print(example["data_yaml"])

    print("\n2. Example annotation files:")
    print("train/image1.txt:")
    print(example["train_labels"])

    print("val/image2.txt:")
    print(example["val_labels"])

    print("\n3. How it works:")
    print("• data.yaml defines attribute mappings (string → numerical ID)")
    print("• .txt files store numerical values (for both classification and regression)")
    print("• Supports both standard YOLO and YOLO with attributes")
    print("• Backward compatible with datasets that don't have attributes")

    print("\n4. Key Features:")
    print("✅ Standard YOLO format: class_id x_center y_center width height")
    print("✅ YOLO with attributes: class_id x y w h attr1 attr2 ...")
    print("✅ YAML config defines attribute types and mappings")
    print("✅ Automatic type detection (classification/regression)")
    print("✅ Graceful handling of missing attributes")


if __name__ == "__main__":
    demonstrate_yolo_attributes()
