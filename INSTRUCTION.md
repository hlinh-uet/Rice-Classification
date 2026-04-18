# User Instructions

This document provides a comprehensive guide for setting up the environment, launching the application, and running model training pipelines for the **Rice Classification Deep Vision** project.

---

## 1. Prerequisites System Setup

Ensure you have the following installed on your machine:
- **Python 3.8+**
- Git

## 2. Installation Details

Follow these steps to set up the project environment:

### Create and Activate Virtual Environment

```bash
# Move into the project directory
cd Rice_Classification

# Create the virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate  # On macOS/Linux
# Or windows: .venv\Scripts\activate
```

### Install Dependencies

Upgrade PIP and install the project dependencies, including making the local modules accessible:

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

---

## 3. Running the Dashboard (Frontend)

The application includes an advanced, dynamic Streamlit web user interface. With this interface, you do **not** need a pre-existing dataset.

### Starting the UI Server

Simply execute the following command:
```bash
streamlit run frontend/streamlit_app.py
```
This will start a local server, usually accessible via `http://localhost:8501`.

### Understanding the Dashboard Flow

The streamlined user experience works as follows:
1. **Model Configuration**: Check the sidebar for Technical Mode if you wish to adjust the Gemini API Key or change the models.
2. **Label Entry**: Under the Label Matrix section, enter the target rice variants (one per line, e.g., Arborio, Basmati, etc.).
3. **Image Upload**: Upload individual pictures or bulk `.zip` archives containing rice images directly.
4. **Execution**: Click "Run Labeling and Prediction". The pipeline will:
    - Invoke CLIP for weak labeling.
    - Start real-time underlying ACT Model training seamlessly.
    - Yield the latest, high-confidence Ensemble Prediction.

---

## 4. Manual Model Training (Local Pipeline)

If you are a developer aiming to train a distinct model on a heavy dataset independently of the UI:

### Prepare Dataset Structure

Your training dataset should be strictly organized into class folders representing the categories:
```text
Rice_Image_Dataset/
├── Arborio/         # Contains Arborio variant *.jpg
├── Basmati/         # Contains Basmati variant *.jpg
├── Ipsala/          # Contains Ipsala variant *.jpg
├── Jasmine/         # Contains Jasmine variant *.jpg
└── Karacadag/       # Contains Karacadag variant *.jpg
```

### Trigger the Training Script

Execute the training pipeline using the script module, modifying the arguments as necessary to reflect your local dataset path:

```bash
python scripts/train_pipeline.py \
  --dataset-dir "/absolute/path/to/Rice_Image_Dataset" \
  --concepts-file configs/concepts.json \
  --output-dir artifacts \
  --epochs 50 \
  --batch-size 64 \
  --lr 1e-5
```

### Expected Outputs

Upon completion of the training process, an `artifacts/` folder will be generated locally. It will secure:
- `noisy_samples.csv` - Details of dataset items flagged as noise.
- `labeled_dataset.csv` - Data indexing summary.
- `mobilenet_act_rice.pth` - Serialized state of the trained MobileNet model.
- `resnet18_act_rice.pth` - Serialized state of the trained ResNet-18 model.

These `.pth` artifacts can subsequently be used within the UI explicitly under `Inference Mode: Use pretrained ACT (.pth)`.
