from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from rice_classification.core.constants import CLASSES
from rice_classification.data.transforms import build_transforms
from rice_classification.models.ensemble import create_ensemble_models


def load_ensemble_models(model_dir, device):
    model_dir = Path(model_dir)
    candidates = []

    # 1) Provided directory
    candidates.append((model_dir / "mobilenet_act_rice.pth", model_dir / "resnet18_act_rice.pth"))
    # 2) Project root
    candidates.append((Path("mobilenet_act_rice.pth"), Path("resnet18_act_rice.pth")))
    # 3) artifacts folder
    candidates.append((Path("artifacts/mobilenet_act_rice.pth"), Path("artifacts/resnet18_act_rice.pth")))

    model1_path, model2_path = None, None
    for m1, m2 in candidates:
        if m1.exists() and m2.exists():
            model1_path, model2_path = m1, m2
            break

    if model1_path is None or model2_path is None:
        raise FileNotFoundError(
            "Missing model weights. Expected mobilenet_act_rice.pth and resnet18_act_rice.pth "
            "in the configured directory, project root, or artifacts/."
        )

    model1, model2 = create_ensemble_models(device, use_imagenet_weights=False)
    model1.load_state_dict(torch.load(model1_path, map_location=device))
    model2.load_state_dict(torch.load(model2_path, map_location=device))
    model1.eval()
    model2.eval()
    return model1, model2


def predict_image(image, model1, model2, device):
    _, eval_transform = build_transforms()
    tensor = eval_transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model1(tensor) + model2(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    return {
        "pred_idx": pred_idx,
        "pred_label": CLASSES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {name: float(probs[i]) for i, name in enumerate(CLASSES)},
    }


def predict_folder(folder_path, model1, model2, device):
    folder_path = Path(folder_path)
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    image_paths = sorted(
        [p for p in folder_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    rows = []
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        result = predict_image(image, model1, model2, device)
        rows.append(
            {
                "image_name": image_path.name,
                "pred_label": result["pred_label"],
                "confidence": result["confidence"],
            }
        )
    return pd.DataFrame(rows)
