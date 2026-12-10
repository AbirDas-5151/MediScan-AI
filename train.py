"""Train the MediScan classifier on HAM10000.

Example:
  python train.py --metadata data/HAM10000_metadata.csv \
      --images data/HAM10000_images_part_1 data/HAM10000_images_part_2
"""
import argparse

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

from models.train_model import create_model, train
from utils.classes import NUM_CLASSES
from utils.dataset_loader import HAM10000Dataset


def main():
    parser = argparse.ArgumentParser(description="Train MediScan on HAM10000")
    parser.add_argument("--metadata", required=True, help="Path to HAM10000_metadata.csv")
    parser.add_argument("--images", nargs="+", required=True, help="One or more image folders")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="weights/resnet50_medical.pth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    dataset = HAM10000Dataset(csv_file=args.metadata, image_dirs=args.images, transform=transform)

    train_size = int(0.8 * len(dataset))
    train_set, val_set = random_split(dataset, [train_size, len(dataset) - train_size])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    model = create_model(NUM_CLASSES)
    train(model, train_loader, val_loader, num_epochs=args.epochs, lr=args.lr, out_path=args.out)


if __name__ == "__main__":
    main()
