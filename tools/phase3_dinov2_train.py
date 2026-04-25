import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
import random
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = Path('E:/Mineral Prediction Project/data')
SAVE_DIR = Path('E:/Mineral Prediction Project/saved_model_dinov2')
SAVE_DIR.mkdir(exist_ok=True, parents=True)
CLASSES = sorted(['Basalt', 'Bauxite', 'Chalk', 'Clay_Soil', 'Coal', 'Granite', 'Iron_Ore', 'Laterite', 'Limestone', 'Manganese', 'Sandstone', 'Silicate_Mineral', 'Unclassified'])
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

class CleanedMineralDataset(Dataset):

    def __init__(self, split_file, transform=None):
        self.img_paths = []
        self.labels = []
        with open(split_file, 'r', encoding='utf-8') as f:
            for line in f:
                path = line.strip()
                if path:
                    self.img_paths.append(path)
                    cls_name = Path(path).parent.name
                    self.labels.append(CLASS_TO_IDX[cls_name])
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return (img, self.labels[idx])
norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
train_tf = transforms.Compose([transforms.Resize((256, 256)), transforms.RandomResizedCrop(224, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(15), transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1), transforms.ToTensor(), norm])
val_tf = transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor(), norm])

class FocalLoss(nn.Module):

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, inp, tgt):
        ce = nn.CrossEntropyLoss(reduction='none')(inp, tgt)
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

class DINOv2Classifier(nn.Module):

    def __init__(self, num_classes):
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        in_features = 384
        self.head = nn.Sequential(nn.Linear(in_features, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.5), nn.Linear(512, num_classes))

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features)

def train_epoch(model, loader, crit, opt, scaler):
    model.train()
    tot_loss = correct = total = 0
    for x, y in tqdm(loader, desc='  Train', leave=False):
        x, y = (x.to(DEVICE), y.to(DEVICE))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            out = model(x)
            loss = crit(out, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            _, preds = out.max(1)
            tot_loss += loss.item() * x.size(0)
            correct += preds.eq(y).sum().item()
            total += x.size(0)
    return (tot_loss / total, correct / total)

@torch.no_grad()
def validate(model, loader, crit):
    model.eval()
    tot_loss = correct = total = 0
    all_preds = []
    all_labels = []
    with torch.autocast('cuda', dtype=torch.float16):
        for x, y in tqdm(loader, desc='  Val', leave=False):
            x, y = (x.to(DEVICE), y.to(DEVICE))
            out = model(x)
            loss = crit(out, y)
            tot_loss += loss.item() * x.size(0)
            _, preds = out.max(1)
            correct += preds.eq(y).sum().item()
            total += x.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
    bal_acc = report['macro avg']['recall']
    return (tot_loss / total, bal_acc)

def main():
    print('=' * 60)
    print('  Phase 3: DINOv2 ViT Base Linear Probing & Fine-Tuning')
    print('=' * 60)
    train_ds = CleanedMineralDataset(DATA_DIR / 'split_train.txt', train_tf)
    val_ds = CleanedMineralDataset(DATA_DIR / 'split_val.txt', val_tf)
    test_ds = CleanedMineralDataset(DATA_DIR / 'split_test.txt', val_tf)
    counts = np.bincount(train_ds.labels, minlength=len(CLASSES))
    weights = [1.0 / counts[l] if counts[l] > 0 else 0 for l in train_ds.labels]
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.float), len(weights))
    train_ld = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=0, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_ld = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    model = DINOv2Classifier(num_classes=len(CLASSES)).to(DEVICE)
    crit = FocalLoss(gamma=2.0)
    scaler = torch.amp.GradScaler('cuda')
    print('\n>>> STAGE 1: Freezing Transformer, Tuning Linear Head')
    for param in model.backbone.parameters():
        param.requires_grad = False
    opt_head = optim.AdamW(model.head.parameters(), lr=0.0005, weight_decay=0.0001)
    sched_head = optim.lr_scheduler.ReduceLROnPlateau(opt_head, mode='max', factor=0.5, patience=3)
    best_bal_acc = 0.0
    for epoch in range(1, 13):
        tr_loss, tr_acc = train_epoch(model, train_ld, crit, opt_head, scaler)
        vl_loss, vl_bal_acc = validate(model, val_ld, crit)
        sched_head.step(vl_bal_acc)
        tag = ''
        if vl_bal_acc > best_bal_acc:
            best_bal_acc = vl_bal_acc
            torch.save(model.state_dict(), SAVE_DIR / 'dinov2_stage1_best.pth')
            tag = ' ✅ BEST'
        print(f'[Stage 1] Ep {epoch:02d}/12 | Tr Loss:{tr_loss:.4f} Acc:{tr_acc:.2%} | Vl Loss:{vl_loss:.4f} BalAcc:{vl_bal_acc:.2%} {tag}')
    model.load_state_dict(torch.load(SAVE_DIR / 'dinov2_stage1_best.pth', map_location=DEVICE))
    print('\n>>> STAGE 2: Unfreezing Vision Transformer for Fine-Tuning')
    for param in model.backbone.parameters():
        param.requires_grad = True
    opt_full = optim.AdamW([{'params': model.backbone.parameters(), 'lr': 1e-06}, {'params': model.head.parameters(), 'lr': 0.0001}], weight_decay=0.0001)
    patience_cnt = 0
    for epoch in range(1, 16):
        tr_loss, tr_acc = train_epoch(model, train_ld, crit, opt_full, scaler)
        vl_loss, vl_bal_acc = validate(model, val_ld, crit)
        tag = ''
        if vl_bal_acc > best_bal_acc:
            best_bal_acc = vl_bal_acc
            patience_cnt = 0
            torch.save(model.state_dict(), SAVE_DIR / 'dinov2_final_best.pth')
            tag = ' ⭐ NEW BEST'
        else:
            patience_cnt += 1
        print(f'[Stage 2] Ep {epoch:02d}/15 | Tr Loss:{tr_loss:.4f} Acc:{tr_acc:.2%} | Vl Loss:{vl_loss:.4f} BalAcc:{vl_bal_acc:.2%} {tag}')
        if patience_cnt >= 5:
            print('  -> Early stopping triggered.')
            break
    print('\n' + '=' * 60 + '\nPhase 4: Evaluating DINOv2 on Unseen Test Dataset\n')
    model.load_state_dict(torch.load(SAVE_DIR / 'dinov2_final_best.pth', map_location=DEVICE))
    model.eval()
    test_preds, test_labels = ([], [])
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            for x, y in tqdm(test_ld, desc='Test Check'):
                x, y = (x.to(DEVICE), y.to(DEVICE))
                preds = model(x).argmax(axis=1)
                test_preds.extend(preds.cpu().numpy())
                test_labels.extend(y.cpu().numpy())
    test_preds = np.array(test_preds)
    test_labels = np.array(test_labels)
    acc = (test_preds == test_labels).mean()
    report = classification_report(test_labels, test_preds, target_names=CLASSES, digits=4)
    with open(SAVE_DIR / 'test_report_dinov2.txt', 'w') as f:
        f.write(report)
        f.write(f'\nOverall Final Accuracy: {acc:.2%}')
    print('\n' + '=' * 60)
    print(f'      ⭐⭐ DINOv2 FINAL ACCURACY: {acc:.2%} ⭐⭐')
    print('=' * 60)
    print(report)
if __name__ == '__main__':
    main()