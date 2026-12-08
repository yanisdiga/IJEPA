from datasets import load_dataset
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class CIFAR10HFDataset(Dataset):
    def __init__(self, split="train", transform=None):
        # Chargement du dataset depuis Hugging Face
        self.ds = load_dataset("uoft-cs/cifar10", split=split)
        # Si le transform n'est pas donné on le fait nous même
        if transform is None:
            self.transform = T.Compose([
                T.ToTensor(),
                T.Normalize(
                    mean=(0.4914, 0.4822, 0.4465),
                    std=(0.2470, 0.2435, 0.2616),
                ),
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item["img"].convert("RGB")
        label = int(item["label"])
        if self.transform is not None:
            img = self.transform(img)
        return img, label