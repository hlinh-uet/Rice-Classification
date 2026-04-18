import glob
from pathlib import Path

import pandas as pd

from rice_classification.core.constants import CLASSES


def build_dataset_index(dataset_dir, random_seed):
    dataset_dir = Path(dataset_dir)
    class_to_idx = {name: i for i, name in enumerate(CLASSES)}
    records = []

    for class_name in CLASSES:
        image_glob = dataset_dir / class_name / "*.jpg"
        for image_path in glob.glob(str(image_glob)):
            records.append({"image_path": image_path, "true_label": class_to_idx[class_name]})

    full_df = pd.DataFrame(records)
    if full_df.empty:
        raise ValueError("Dataset is empty. Check dataset_dir and folder structure.")

    df = full_df.copy()
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    df["weak_label"] = -1
    return df
