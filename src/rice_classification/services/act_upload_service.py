import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import Compose, Normalize, Resize, ToTensor


class UploadedImageDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
        self.transform = Compose(
            [
                Resize((224, 224)),
                ToTensor(),
                Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx].convert("RGB")
        return self.transform(image), torch.tensor(self.labels[idx], dtype=torch.long)


def collect_weak_labels_and_embeddings(images, clip_model, clip_processor, text_weight, device):
    weak_labels = []
    embeddings = []
    dummy_text = clip_processor(text=["dummy text"], return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        for image in images:
            inputs = clip_processor(images=image.convert("RGB"), return_tensors="pt").to(device)
            outputs = clip_model(
                pixel_values=inputs["pixel_values"],
                input_ids=dummy_text["input_ids"],
                attention_mask=dummy_text["attention_mask"],
            )
            image_embedding = outputs.image_embeds
            image_embedding = image_embedding / image_embedding.norm(p=2, dim=-1, keepdim=True)
            logits = 100.0 * image_embedding @ text_weight.T
            weak_labels.append(torch.argmax(logits, dim=-1).item())
            embeddings.append(image_embedding.squeeze(0).cpu().numpy())

    return weak_labels, np.vstack(embeddings)


def _create_models(num_classes, device):
    model1 = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model1.classifier[1] = torch.nn.Linear(model1.last_channel, num_classes)
    model1 = model1.to(device)

    model2 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model2.fc = torch.nn.Linear(model2.fc.in_features, num_classes)
    model2 = model2.to(device)
    return model1, model2


def _coteaching_loss(logits1, logits2, labels, forget_rate):
    loss1 = F.cross_entropy(logits1, labels, reduction="none")
    loss2 = F.cross_entropy(logits2, labels, reduction="none")
    ind1_sorted = torch.argsort(loss1)
    ind2_sorted = torch.argsort(loss2)
    remember_rate = 1.0 - forget_rate
    num_remember = max(1, int(remember_rate * len(labels)))
    ind1_update = ind1_sorted[:num_remember]
    ind2_update = ind2_sorted[:num_remember]
    loss1_update = F.cross_entropy(logits1[ind2_update], labels[ind2_update])
    loss2_update = F.cross_entropy(logits2[ind1_update], labels[ind1_update])
    return loss1_update, loss2_update


def train_act_with_weak_labels(images, weak_labels, num_classes, device, epochs=8, batch_size=16, lr=1e-4):
    dataset = UploadedImageDataset(images, weak_labels)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=True)
    model1, model2 = _create_models(num_classes, device)

    optimizer1 = torch.optim.Adam(model1.parameters(), lr=lr)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=lr)

    for epoch in range(epochs):
        forget_rate = min(0.2, (epoch / max(1, epochs)) * 0.2)
        model1.train()
        model2.train()
        for batch_images, batch_labels in loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)

            optimizer1.zero_grad()
            optimizer2.zero_grad()

            logits1 = model1(batch_images)
            logits2 = model2(batch_images)
            loss1, loss2 = _coteaching_loss(logits1, logits2, batch_labels, forget_rate)

            loss1.backward()
            optimizer1.step()

            loss2.backward()
            optimizer2.step()

    return model1.eval(), model2.eval()


def predict_with_act_ensemble(images, model1, model2, labels, device):
    transform = Compose(
        [
            Resize((224, 224)),
            ToTensor(),
            Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    rows = []
    first_probs = None
    with torch.no_grad():
        for image, name in images:
            tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            logits = model1(tensor) + model2(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            pred_idx = int(np.argmax(probs))
            rows.append(
                {
                    "ten_anh": name,
                    "du_doan": labels[pred_idx],
                    "do_tin_cay": round(float(probs[pred_idx]) * 100, 2),
                }
            )
            if first_probs is None:
                first_probs = {label: float(probs[i]) for i, label in enumerate(labels)}
    return rows, first_probs
