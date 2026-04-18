import numpy as np
import torch
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from rice_classification.core.concepts import load_concepts
from rice_classification.core.constants import CLASSES


def generate_weak_labels(df, config, device):
    short_concepts = load_concepts(config.concepts_path)
    clip_model = CLIPModel.from_pretrained(config.model_name).to(device)
    clip_processor = CLIPProcessor.from_pretrained(config.model_name)
    clip_model.eval()

    class_text_embeddings = []
    with torch.no_grad():
        for class_name in CLASSES:
            if class_name not in short_concepts:
                raise KeyError(f"Missing concepts for class: {class_name}")
            prompts = [config.prompt_template.format(c) for c in short_concepts[class_name]]
            text_inputs = clip_processor(text=prompts, return_tensors="pt", padding=True).to(device)
            dummy_images = torch.zeros(len(prompts), 3, 224, 224, device=device)
            outputs = clip_model(
                input_ids=text_inputs["input_ids"],
                attention_mask=text_inputs["attention_mask"],
                pixel_values=dummy_images,
            )
            text_features = outputs.text_embeds
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            mean_text_feature = text_features.mean(dim=0)
            mean_text_feature = mean_text_feature / mean_text_feature.norm(p=2, dim=-1)
            class_text_embeddings.append(mean_text_feature)

    text_weight = torch.stack(class_text_embeddings).to(device)
    dummy_text = clip_processor(text=["dummy text"], return_tensors="pt", padding=True).to(device)

    embeddings = []
    weak_labels = []
    with torch.no_grad():
        for path in tqdm(df["image_path"], desc="CLIP zero-shot labeling"):
            image = Image.open(path).convert("RGB")
            inputs = clip_processor(images=image, return_tensors="pt").to(device)
            outputs = clip_model(
                pixel_values=inputs["pixel_values"],
                input_ids=dummy_text["input_ids"],
                attention_mask=dummy_text["attention_mask"],
            )
            image_embedding = outputs.image_embeds
            image_embedding = image_embedding / image_embedding.norm(p=2, dim=-1, keepdim=True)
            embeddings.append(image_embedding.cpu().numpy().flatten())

            logits_per_image = 100.0 * image_embedding @ text_weight.T
            weak_labels.append(torch.argmax(logits_per_image, dim=-1).item())

    embeddings = np.vstack(embeddings)
    df = df.copy()
    df["weak_label"] = weak_labels
    return df, embeddings


def split_clean_noisy(df, embeddings, n_neighbors, threshold):
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    knn.fit(embeddings)
    _, indices = knn.kneighbors(embeddings)

    consensus_scores = []
    labels = df["weak_label"].values
    for i in range(len(df)):
        neighbor_labels = labels[indices[i]]
        consensus_scores.append(np.mean(neighbor_labels == labels[i]))

    df = df.copy()
    df["consensus"] = consensus_scores
    clean_df = df[df["consensus"] >= threshold].copy()
    noisy_df = df[df["consensus"] < threshold].copy()
    return df, clean_df, noisy_df
