# Rice Classification Deep Vision

Welcome to the **Rice Classification Deep Vision** project. This repository contains an advanced, modular pipeline for automated classification of rice grain varieties using deep learning. Originally structured as a monolithic notebook, the codebase has been extensively refactored into a scalable, production-ready module architecture.

## Overview

This project provides an end-to-end pipeline that combines **Zero-Shot Learning (CLIP)** with **Confident Learning (ACT)** to perform weakly supervised label generation and robust deep model training. A beautiful Streamlit-based dashboard makes the model accessible to end users without requiring a dataset upfront.

## Key Features

- **Automated Labeling via CLIP**: Automatically generate weak labels using semantic textual embeddings and OpenAI's CLIP model.
- **Robust Training (Co-Teaching/ACT)**: Train noise-resilient models using Co-teaching mechanics on noisy data constraints.
- **Ensemble Predictions**: Uses MobileNet and ResNet-18 as backbones, combining their outputs for highly accurate ensemble predictions.
- **Dynamic Frontend Dashboard**: A modern, glassmorphism-themed web application to seamlessly upload data, generate concepts via Gemini, train, and infer results instantly.
- **Modular & Configurable**: Clean separation of data loading, modeling, UI, and business logic into isolated components.

## Repository Structure

```text
Rice_Classification/
├── app.py                      # UI Wrapper Entrypoint
├── train.py                    # Training Wrapper Entrypoint
├── configs/
│   └── concepts.json           # Concept definitions for CLIP zero-shot labeling
├── frontend/
│   ├── streamlit_app.py        # Streamlit Main Application
│   ├── ui_components.py        # Custom styled UI blocks & elements
│   └── styles.css              # Custom global CSS (Dark mode, glassmorphism)
├── scripts/
│   └── train_pipeline.py       # Full training pipeline execution script
└── src/rice_classification/    # Core Package
    ├── core/                   # Shared configurations and constants
    ├── data/                   # Data transforms, indexing, and PyTorch Datasets
    ├── models/                 # Model builders (ResNet, MobileNet) & Co-Teaching Loss
    ├── pipelines/              # Orchestrator for Labeling and Training 
    └── services/               # Specific bounded contexts (Inference, ACT)
```

## Getting Started

Please refer to the detailed **[INSTRUCTION.md](INSTRUCTION.md)** file for a comprehensive guide on:

1. Setting up the virtual environment
2. Installing dependencies
3. Running the UI Dashboard
4. Preparing a custom dataset
5. Executing the local training pipeline

## Methodology

1. **Upload & Specify**: Users upload unlabeled images and define semantic class names (e.g., *Arborio, Basmati, Jasmine*).
2. **LLM Concept Generation**: Google's Gemini API is used to automatically generate textual descriptors corresponding to the specified rice varieties.
3. **Weak Supervision**: The images and text descriptions are embedded using CLIP to assign "weak" probability distributions.
4. **ACT Confidence Optimization**: Training a robust ensemble (MobileNet & ResNet18) that filters noise and self-corrects label inconsistencies.
5. **Ensemble Inference**: Delivering state-of-the-art inference results on test samples locally.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
