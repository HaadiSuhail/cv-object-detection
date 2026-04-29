AI / Machine Learning Engineer – Technical Assessment  
Computer Vision Object Detection Pipeline


1. Introduction

This project implements an end-to-end computer vision pipeline for object detection using the Pascal VOC dataset. The objective is to demonstrate practical ML engineering skills including data preprocessing, model training, evaluation, and deployment-ready inference.

The solution focuses on building a clean, reproducible pipeline under realistic compute constraints.

2. Problem Definition

Task: Object Detection

Selected Classes:
- Person
- Car
- Dog

Objective:
Detect and localize objects in real-world images using bounding boxes and class predictions.

Rationale:
These classes were selected to balance realism and computational efficiency while maintaining multi-class detection complexity.

3. Data Understanding & Preparation
3.1 — Dataset Overview

Dataset: Pascal VOC 2012

Dataset Size:
- Total Images: ~11,500 (train + val)
- Training: [5717]
- Validation: [5823]

Label Format:
- Original: XML (Pascal VOC format)
- Converted: YOLO format (normalized bounding boxes)

Class Distribution:
- There were a lot more person emages then there were car and dog images. 
- For example this was the result of the class_diversity.py script  
- where person = 0, car = 1, dog = 2 -> {0: 5019, 1: 1191, 2: 768}

3.2 — Preprocessing
Steps:
- Converted XML annotations → YOLO format
- Filtered dataset to selected classes
- Removed irrelevant labels
- Organized into train/val splits

Image preprocessing:
- Resized to 640x640 during training
- Normalization handled internally by YOLO

3.3 — Data Augmentation
YOLO default augmentations were used:
- Mosaic augmentation
- Horizontal flipping
- HSV color augmentation

Rationale:
Improves generalization and robustness without manual augmentation design.

3.4 — Dataset Challenges
Class Imbalance:
- Person class dominates dataset
- Dog and car less frequent

Background Images:
- Large number of images with no target classes (~40–50%)

Impact:
- May reduce learning efficiency
- Bias towards dominant class

Noisy Labels
- No explicit noisy labels were observed, as Pascal VOC is a well-curated dataset.
- However, filtering to a subset of classes introduces implicit label noise, where unlabeled objects are treated as background.

4. Model Selection & Training
4.1 — Model 1 — Baseline

Architecture:
- YOLOv8n (nano variant)

Setup:
- Pretrained weights (COCO)
- No fine-tuning applied

Purpose:
- Establish a reference performance level
- Evaluate generalization capability of a large-scale pretrained model

Observation:
- Strong performance due to training on diverse dataset

The baseline model benefits from exposure to a large and diverse dataset (COCO), allowing it to generalize well to unseen objects and varied scenes.

4.2 — Model 2 — Fine-Tuned Model

Architecture:
- YOLOv8n

Training Setup:
- Epochs: 10
- Image size: 640
- Batch size: 16
- Device: GPU (RTX 3070 Ti)

Transfer Learning:
- Initialized with pretrained COCO weights
- Fine-tuned on Pascal VOC subset (3 classes)

Purpose:
- Adapt model to task-specific classes
- Improve performance on selected categories

Transfer learning was used to reduce training time and computational requirements while leveraging pretrained feature representations.

4.3 — Why Yolov8n was selected as a model? 

YOLOv8n was selected due to its balance between performance and computational efficiency.

- Lightweight architecture suitable for limited compute environments
- Fast training and inference
- Strong performance for real-time object detection tasks

This aligns with the assignment constraint of avoiding reliance on high-end GPUs.

4.4 — Compute Considerations

The solution is designed to run on modest hardware.

- Training can run on CPU (slower)
- GPU used for faster experimentation
- Lightweight model (YOLOv8n) selected

Tradeoff:
Speed vs performance vs resource usage

4.5 — Hyperparameter Tuning

Basic hyperparameter tuning was performed:

- Epochs: Selected to balance performance and training time
- Confidence threshold (0.25): Chosen to balance recall and precision
- Batch size: Adjusted for available GPU memory

Due to compute constraints, extensive tuning was not performed.

4.6 Unexpected result

Interestingly, the baseline and fine-tuned models exhibited different strengths.

The pretrained baseline model generally showed stronger overall confidence scores and better generalization, likely due to being trained on a large and diverse dataset (COCO).

However, the fine-tuned model demonstrated more confident and consistent predictions in certain cases where the object clearly belonged to one of the target classes. For example, predictions for classes such as “person” and “car” were often assigned relatively high confidence scores when the objects were prominent and unambiguous.

In contrast, performance on the “dog” class was less consistent, likely due to its lower representation in the training data, highlighting the impact of class imbalance.

These observations suggest that while the baseline model benefits from broad generalization, the fine-tuned model shows signs of task-specific adaptation, particularly for well-represented classes.

5. Evaluation & Error Analysis

5.1 — Train / Validation Split

The dataset was split using the official Pascal VOC train and validation splits.

- Training set: 5,717 images  
- Validation set: 5,823 images  

This ensures consistency with standard evaluation protocols and avoids data leakage.

5.2 — Metrics

Evaluation was performed using standard object detection metrics:

- mAP@0.5 (mAP50): Measures detection accuracy at IoU threshold 0.5  
- mAP@0.5:0.95: More strict metric averaging multiple IoU thresholds  
- Precision: Measures correctness of detections  
- Recall: Measures completeness of detections  

These metrics provide a balanced view of model performance.

5.3 — Quantitative Observations

The model achieved:

- mAP50: 0.66  
- mAP50-95: 0.43  
- Precision: 0.71  
- Recall: 0.58  

Performance was strongest on the “person” class, moderate on “car”, and weaker on “dog”.

This aligns with the observed class imbalance in the dataset.

5.4 — Qualitative Analysis

1. Out-of-Distribution Errors
The model exhibited closed-set behavior when encountering objects outside the selected classes.

For example, a cow was misclassified as a “dog” with moderate confidence. This occurs because the model is restricted to predicting only the available classes, forcing it to assign the closest known label.

This highlights a limitation in handling out-of-distribution objects.

2. Missed Detections (False Negatives)
Some small or partially occluded objects were not detected.

This is likely due to:
- Limited representation of such cases in training data
- Difficulty in detecting small-scale features

3. Localization Errors
In certain cases, bounding boxes were imprecise or loosely fitted.
This was more noticeable for small or distant objects, indicating limitations in localization accuracy.

4. Class Imbalance Effects
The model performed best on the “person” class, which had the highest representation (~5000 instances), and struggled more with “dog” (~768 instances).

This demonstrates the impact of class imbalance on model performance.

5. Background Influence
A large proportion (~47.8%) of training images contained no target objects.
While useful for learning background suppression, this may reduce effective learning signal and slow convergence.

5.5 — Baseline vs Fine-Tuned Comparison

Comparison of Models:

The pretrained baseline model demonstrated strong generalization, often producing higher confidence predictions due to exposure to a large and diverse dataset.

The fine-tuned model showed improved task-specific behavior for clearly defined objects within the selected classes, particularly for “person” and “car”.

However, performance on the “dog” class was less consistent, likely due to its lower representation in the training data.

Overall, this highlights the tradeoff between generalization (baseline) and specialization (fine-tuned model).

5.6 — Improvement Hypotheses

Potential Improvements:

- Increase training epochs to allow better convergence  
- Expand dataset to include more classes and samples  
- Address class imbalance through resampling or weighting  
- Reduce proportion of background-only images  
- Use a larger model (e.g., YOLOv8m) if compute allows  
- Perform more extensive hyperparameter tuning  

6. Inference & Deployment
6.1 — Inference Pipeline

Inference Pipeline:

The system follows a structured inference pipeline:

1. Input:
   - Image provided via API request or local file

2. Preprocessing:
   - Image resizing handled internally by YOLO
   - Normalization applied automatically

3. Model:
   - Trained YOLOv8n model loaded from saved weights

4. Output:
   - Bounding boxes
   - Class labels
   - Confidence scores

This pipeline ensures consistent and reproducible predictions.

6.2 — Python Inference Script

A standalone Python inference script was implemented to perform predictions on image directories.

This script:
- Loads the trained model
- Runs inference on input images
- Saves output images with bounding boxes

This allows quick local testing and validation.

6.3 — FastAPI Deployment

A REST API was implemented using FastAPI to expose the model for inference.

Endpoint:
POST /predict

Input:
- Image file upload

Output:
- JSON response containing:
  - Detected class labels
  - Confidence scores
  - Bounding box coordinates

6.4 — Model Loading

The model is explicitly loaded during application startup:

- Model weights are loaded once
- Reused across requests

This avoids repeated initialization and improves performance.

6.5 — Example output

{
  "detections": [
    {
      "class": "person",
      "confidence": 0.7116066813468933,
      "bbox": [
        [
          9.209275245666504,
          94.20063781738281,
          354.1541442871094,
          375
        ]
      ]
    },
    {
      "class": "person",
      "confidence": 0.3284301459789276,
      "bbox": [
        [
          3.7922143936157227,
          169.29576110839844,
          218.10047912597656,
          373.0486755371094
        ]
      ]
    },
    {
      "class": "person",
      "confidence": 0.28392359614372253,
      "bbox": [
        [
          97.25971221923828,
          172.04090881347656,
          214.99476623535156,
          371.5187683105469
        ]
      ]
    }
  ]
}

6.6 — Reproducibility

The inference system is fully reproducible:

- Model weights are saved and versioned
- Configurations are centralized
- The pipeline can be executed with minimal setup

This ensures consistency across environments.

7. Engineering Design
7.1 — Project Structure

cv-object-detection/
│
├── data/
│   ├── raw/                # Original Pascal VOC dataset
│   └── processed/          # YOLO-formatted dataset
│
├── src/
│   ├── data/               # Dataset processing scripts
│   ├── models/             # Training scripts
│   ├── inference/          # Prediction + API
│   ├── scripts/            # Analysis utilities (class distribution, background stats)
│
├── configs/                # Configuration files (e.g., data.yaml)
├── runs/                   # Training outputs (auto-generated)
├── requirements.txt
├── README.md
└── REPORT.md

7.2 — Separation of Concerns
The project follows a clear separation of concerns:

- Data Processing:
  Handles dataset conversion and preparation

- Model Training:
  Responsible for training and evaluation

- Inference:
  Handles predictions and API deployment

This modular structure improves maintainability and scalability.

7.3 — Configurability

Key parameters are configurable through external files and scripts, including:

- Dataset paths
- Class definitions
- Model configuration

This allows easy modification without changing core code.

7.4 — Logging & Monitoring

Training and inference logs are provided via the Ultralytics framework, including:

- Training progress
- Loss values
- Evaluation metrics

This provides visibility into model performance and debugging.

7.5 — Reproducibility

The project is designed to be reproducible:

- Clear setup instructions provided
- Dataset preparation script included
- Model weights saved after training
- Deterministic training settings used where possible

This ensures results can be replicated across environments.

7.6 — Code Quality

Code is organized into modular scripts with clear responsibilities.

- Readable structure
- Minimal duplication
- Logical separation of functionality

This improves maintainability and ease of extension.

7.7 — Production Mindset

The solution reflects a production-oriented approach:

- Separation of training and inference pipelines
- API-based model serving using FastAPI
- Structured outputs for downstream consumption

This demonstrates readiness for real-world deployment scenarios.

## Final Note

This project was developed under realistic compute and time constraints, focusing on engineering clarity and practical decision-making rather than maximizing raw performance.

If additional compute resources were available, the following improvements would be explored:

### Scaling Training
- Train for more epochs to allow better convergence
- Use larger model variants (e.g., YOLOv8m or YOLOv8l)
- Perform more extensive hyperparameter tuning
- Utilize distributed or multi-GPU training for faster experimentation

### Model & Data Improvements
- Expand dataset to include more object classes for better generalization
- Increase dataset size and diversity
- Address class imbalance using resampling or class weighting
- Reduce proportion of background-only images
- Improve annotation quality or include additional datasets

These improvements would likely enhance both generalization and class-wise performance while maintaining a production-ready pipeline.