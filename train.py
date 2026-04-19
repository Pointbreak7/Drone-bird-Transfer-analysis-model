"""
Drone vs Bird """
import os
import shutil
import argparse
import random
from pathlib import Path
def prepare_dataset(raw_dir: str, output_dir: str, val_split: float = 0.15, test_split: float = 0.05):
    raw_dir    = Path(raw_dir)
    output_dir = Path(output_dir)
    classes = ["bird", "drone"]
    for split in ["train", "val", "test"]:
        for cls in classes:
            (output_dir / split / cls).mkdir(parents=True, exist_ok=True)
    for cls in classes:
        cls_dir = raw_dir / cls
        files = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png"))
        random.seed(42)
        random.shuffle(files)
        n = len(files)
        n_test = int(n * test_split)
        n_val  = int(n * val_split)
        splits = {
            "test":  files[:n_test],
            "val":   files[n_test:n_test + n_val],
            "train": files[n_test + n_val:],
        }
        for split, split_files in splits.items():
            for f in split_files:
                shutil.copy(f, output_dir / split / cls / f.name)
        print(f"  [{cls}] train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    print(f"\nDataset prepared -> {output_dir}")
def train(dataset_dir: str, epochs: int = 50, imgsz: int = 224, batch: int = 32,
          model_name: str = "resnet50", project: str = "runs/dvb"):
    try:
        import torch
        import torchvision
        from torchvision import datasets, transforms, models
        from torch.utils.data import DataLoader
        import torch.nn as nn
        import torch.optim as optim
    except ImportError:
        raise ImportError("Run: pip install torch torchvision")
    dataset_dir = Path(dataset_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Model : {model_name} | Epochs: {epochs} | ImgSize: {imgsz} | Batch: {batch}\n")
    train_tf = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(dataset_dir / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(dataset_dir / "val",   transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=batch, shuffle=False, num_workers=2)
    print(f"Classes: {train_ds.classes}")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}\n")
    if model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    elif model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    save_dir = Path(project) / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss, train_correct = 0.0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss    += loss.item() * imgs.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()
        scheduler.step()
        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss    += loss.item() * imgs.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
        train_acc = train_correct / len(train_ds)
        val_acc   = val_correct   / len(val_ds)
        print(f"Epoch [{epoch:3d}/{epochs}]  "
              f"Train Loss: {train_loss/len(train_ds):.4f}  Train Acc: {train_acc:.4f}  |  "
              f"Val Loss: {val_loss/len(val_ds):.4f}  Val Acc: {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_dir / "best.pt")
            print(f"  --> Saved best model (val_acc={best_acc:.4f})")
    torch.save(model.state_dict(), save_dir / "last.pt")
    print(f"\nTraining complete. Best val acc: {best_acc:.4f}")
    print(f"Weights saved to: {save_dir}")
def evaluate(weights: str, dataset_dir: str, model_name: str = "resnet50",
             imgsz: int = 224, batch: int = 32):
    import torch
    from torchvision import datasets, transforms, models
    from torch.utils.data import DataLoader
    import torch.nn as nn
    dataset_dir = Path(dataset_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_ds     = datasets.ImageFolder(dataset_dir / "test", transform=tf)
    test_loader = DataLoader(test_ds, batch_size=batch, shuffle=False, num_workers=2)
    if model_name == "resnet50":
        model = models.resnet50()
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif model_name == "resnet18":
        model = models.resnet18()
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0()
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    elif model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small()
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
    model.load_state_dict(torch.load(weights, map_location=device))
    model = model.to(device)
    model.eval()
    correct, total = 0, 0
    class_correct = [0, 0]
    class_total   = [0, 0]
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds   = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
            for c in range(2):
                mask = labels == c
                class_correct[c] += (preds[mask] == labels[mask]).sum().item()
                class_total[c]   += mask.sum().item()
    print(f"\n--- Test Results ---")
    print(f"  Overall Accuracy : {correct/total:.4f}")
    print(f"  Bird Accuracy    : {class_correct[0]/class_total[0]:.4f}  ({class_correct[0]}/{class_total[0]})")
    print(f"  Drone Accuracy   : {class_correct[1]/class_total[1]:.4f}  ({class_correct[1]}/{class_total[1]})")
def predict(weights: str, source: str, model_name: str = "resnet50", imgsz: int = 224):
    import torch
    from torchvision import transforms, models
    import torch.nn as nn
    from PIL import Image
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = ["bird", "drone"]
    tf = transforms.Compose([
        transforms.Resize((imgsz, imgsz)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    if model_name == "resnet50":
        model = models.resnet50()
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif model_name == "resnet18":
        model = models.resnet18()
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0()
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    elif model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small()
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
    model.load_state_dict(torch.load(weights, map_location=device))
    model = model.to(device)
    model.eval()
    import torch.nn.functional as F
    source = Path(source)
    image_paths = [source] if source.is_file() else list(source.glob("*.jpg")) + list(source.glob("*.png"))
    with torch.no_grad():
        for img_path in image_paths:
            img    = Image.open(img_path).convert("RGB")
            tensor = tf(img).unsqueeze(0).to(device)
            logits = model(tensor)
            probs  = F.softmax(logits, dim=1)[0]
            pred   = classes[probs.argmax().item()]
            conf   = probs.max().item()
            print(f"  {img_path.name:<40} -> {pred.upper():<6} ({conf:.2%})")
def parse_args():
    p = argparse.ArgumentParser(description="Drone vs Bird - Classification Pipeline")
    sub = p.add_subparsers(dest="command")
    prep = sub.add_parser("prepare")
    prep.add_argument("--raw_dir",    required=True)
    prep.add_argument("--output_dir", default="dataset/dvb_cls")
    prep.add_argument("--val_split",  type=float, default=0.15)
    prep.add_argument("--test_split", type=float, default=0.05)
    tr = sub.add_parser("train")
    tr.add_argument("--dataset_dir", default="dataset/dvb_cls")
    tr.add_argument("--model",       default="resnet50", help="resnet18/resnet50/efficientnet_b0/mobilenet_v3_small")
    tr.add_argument("--epochs",      type=int, default=50)
    tr.add_argument("--imgsz",       type=int, default=224)
    tr.add_argument("--batch",       type=int, default=32)
    tr.add_argument("--project",     default="runs/dvb")
    ev = sub.add_parser("eval")
    ev.add_argument("--weights",     required=True)
    ev.add_argument("--dataset_dir", default="dataset/dvb_cls")
    ev.add_argument("--model",       default="resnet50")
    pr = sub.add_parser("predict")
    pr.add_argument("--weights", required=True)
    pr.add_argument("--source",  required=True, help="image file or folder")
    pr.add_argument("--model",   default="resnet50")
    full = sub.add_parser("full")
    full.add_argument("--raw_dir",    required=True)
    full.add_argument("--output_dir", default="dataset/dvb_cls")
    full.add_argument("--model",      default="resnet50")
    full.add_argument("--epochs",     type=int, default=50)
    full.add_argument("--batch",      type=int, default=32)
    return p.parse_args()
if __name__ == "__main__":
    args = parse_args()
    if args.command == "prepare":
        prepare_dataset(args.raw_dir, args.output_dir, args.val_split, args.test_split)
    elif args.command == "train":
        train(args.dataset_dir, args.epochs, batch=args.batch,
              model_name=args.model, project=args.project)
    elif args.command == "eval":
        evaluate(args.weights, args.dataset_dir, model_name=args.model)
    elif args.command == "predict":
        predict(args.weights, args.source, model_name=args.model)
    elif args.command == "full":
        prepare_dataset(args.raw_dir, args.output_dir)
        train(args.output_dir, args.epochs, batch=args.batch,
              model_name=args.model)
    else:
        print("Use: python train.py [prepare|train|eval|predict|full] --help")