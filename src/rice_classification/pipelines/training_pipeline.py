from sklearn.metrics import classification_report
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rice_classification.core.constants import CLASSES
from rice_classification.data.dataset import RiceDataset
from rice_classification.data.transforms import build_transforms
from rice_classification.models.coteaching import get_forget_rate, loss_asymmetric_coteaching
from rice_classification.models.ensemble import create_ensemble_models


def train_asymmetric_coteaching(df, config, device):
    train_transform, eval_transform = build_transforms()
    mixed_loader = DataLoader(
        RiceDataset(df, train_transform, "weak_label"),
        batch_size=config.batch_size,
        shuffle=True,
    )
    eval_loader = DataLoader(
        RiceDataset(df, eval_transform, "weak_label"),
        batch_size=config.batch_size,
        shuffle=False,
    )

    model1, model2 = create_ensemble_models(device)

    optimizer1 = torch.optim.Adam(model1.parameters(), lr=config.learning_rate)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=config.learning_rate)

    for epoch in range(config.epochs):
        model1.train()
        model2.train()
        running_loss1 = 0.0
        running_loss2 = 0.0
        forget_rate = get_forget_rate(epoch, config.estimated_noise_rate, config.num_gradual)

        loop = tqdm(mixed_loader, desc=f"Epoch {epoch + 1}/{config.epochs} drop={forget_rate:.2f}")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            optimizer1.zero_grad()
            optimizer2.zero_grad()

            logits1 = model1(images)
            logits2 = model2(images)
            loss1, loss2 = loss_asymmetric_coteaching(logits1, logits2, labels, forget_rate)

            loss1.backward()
            optimizer1.step()

            loss2.backward()
            optimizer2.step()

            running_loss1 += loss1.item()
            running_loss2 += loss2.item()

        print(
            f"Epoch {epoch + 1}: "
            f"MobileNet loss={running_loss1 / len(mixed_loader):.4f} | "
            f"ResNet loss={running_loss2 / len(mixed_loader):.4f}"
        )

    return model1, model2, eval_loader


def evaluate_ensemble(model1, model2, eval_loader, true_labels, device):
    model1.eval()
    model2.eval()
    final_labels = []
    with torch.no_grad():
        for images, _ in tqdm(eval_loader, desc="Ensemble pseudo-labeling"):
            images = images.to(device)
            ensemble_outputs = model1(images) + model2(images)
            preds = torch.argmax(ensemble_outputs, dim=1)
            final_labels.extend(preds.cpu().numpy())

    report = classification_report(true_labels, final_labels, target_names=CLASSES)
    return final_labels, report
