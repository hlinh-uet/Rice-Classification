import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def load_clip_model(model_name, device):
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()
    return model, processor


def build_text_weight(model, processor, concepts_by_label, labels, prompt_template, device):
    class_text_embeddings = []
    with torch.no_grad():
        for label in labels:
            concepts = concepts_by_label[label]
            prompts = [prompt_template.format(concept) for concept in concepts]
            text_inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
            dummy_images = torch.zeros(len(prompts), 3, 224, 224, device=device)
            outputs = model(
                input_ids=text_inputs["input_ids"],
                attention_mask=text_inputs["attention_mask"],
                pixel_values=dummy_images,
            )
            text_features = outputs.text_embeds
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            mean_text_feature = text_features.mean(dim=0)
            mean_text_feature = mean_text_feature / mean_text_feature.norm(p=2, dim=-1)
            class_text_embeddings.append(mean_text_feature)

    return torch.stack(class_text_embeddings).to(device)


def predict_image_zero_shot(image, model, processor, text_weight, labels, device):
    if not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")

    dummy_text = processor(text=["dummy text"], return_tensors="pt", padding=True).to(device)
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(
            pixel_values=inputs["pixel_values"],
            input_ids=dummy_text["input_ids"],
            attention_mask=dummy_text["attention_mask"],
        )
        image_embedding = outputs.image_embeds
        image_embedding = image_embedding / image_embedding.norm(p=2, dim=-1, keepdim=True)
        logits = 100.0 * image_embedding @ text_weight.T
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    return {
        "pred_idx": pred_idx,
        "pred_label": labels[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {label: float(probs[i]) for i, label in enumerate(labels)},
    }
