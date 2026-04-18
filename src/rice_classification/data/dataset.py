import torch
from PIL import Image
from torch.utils.data import Dataset


class RiceDataset(Dataset):
    def __init__(self, dataframe, transform, label_col):
        self.dataframe = dataframe
        self.transform = transform
        self.label_col = label_col

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx]["image_path"]
        image = Image.open(img_path).convert("RGB")
        label = self.dataframe.iloc[idx][self.label_col]
        return self.transform(image), torch.tensor(label, dtype=torch.long)
