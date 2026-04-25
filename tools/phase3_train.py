import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
from PIL import Image
import timm
import os
import math
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = Path('E:/Mineral Prediction Project/data')
SAVE_DIR = Path('E:/Mineral Prediction Project/saved_model_v8')
SAVE_DIR.mkdir(exist_ok=True, parents=True)
CLASSES = sorted(['Basalt', 'Bauxite', 'Chalk', 'Clay_Soil', 'Coal', 'Granite', 'Iron_Ore', 'Laterite', 'Limestone', 'Manganese', 'Sandstone', 'Silicate_Mineral', 'Unclassified'])
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}
MANGANESE_IDX = CLASS_TO_IDX['Manganese']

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
train_tf = transforms.Compose([transforms.Resize((300, 300)), transforms.RandomResizedCrop(260, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(15), transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
val_tf = transforms.Compose([transforms.Resize((300, 300)), transforms.CenterCrop(260), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    B, C, H, W = x.size()
    idx = torch.randperm(B, device=x.device)
    cut_rat = math.sqrt(1.0 - lam)
    cw, ch = (int(W * cut_rat), int(H * cut_rat))
    cx, cy = (random.randint(0, W), random.randint(0, H))
    x1, x2 = (max(cx - cw // 2, 0), min(cx + cw // 2, W))
    y1, y2 = (max(cy - ch // 2, 0), min(cy + ch // 2, H))
    mixed = x.clone()
    mixed[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return (mixed, y, y[idx], lam)

def mixup_data(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    mixed = lam * x + (1 - lam) * x[idx, :]
    return (mixed, y, y[idx], lam)

class FocalLoss(nn.Module):

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, inp, tgt):
        ce = nn.CrossEntropyLoss(reduction='none')(inp, tgt)
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()

def mixed_crit(crit, pred, ya, yb, lam):
    return lam * crit(pred, ya) + (1 - lam) * crit(pred, yb)

def build_model():
    model = timm.create_model('tf_efficientnetv2_m.in21k', pretrained=True, num_classes=0)
    in_features = model.num_features
    model.global_pool = nn.Identity()
    model.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(in_features, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, len(CLASSES)))
    return model.to(DEVICE)

def train_epoch(model, loader, crit, opt, scaler):
    model.train()
    tot_loss = correct = total = 0
    for x, y in tqdm(loader, desc='  Train', leave=False):
        x, y = (x.to(DEVICE), y.to(DEVICE))
        opt.zero_grad(set_to_none=True)
        r = random.random()
        with torch.autocast('cuda', dtype=torch.float16):
            if r < 0.5:
                x, ya, yb, lam = cutmix_data(x, y, alpha=1.0)
                out = model(x)
                loss = mixed_crit(crit, out, ya, yb, lam)
            elif r < 0.8:
                x, ya, yb, lam = mixup_data(x, y, alpha=0.4)
                out = model(x)
                loss = mixed_crit(crit, out, ya, yb, lam)
            else:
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
    all_preds, all_labels = ([], [])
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
    print('Phase 3: Training EfficientNetV2-M with Balanced Sampler')
    train_ds = CleanedMineralDataset(DATA_DIR / 'split_train.txt', train_tf)
    val_ds = CleanedMineralDataset(DATA_DIR / 'split_val.txt', val_tf)
    test_ds = CleanedMineralDataset(DATA_DIR / 'split_test.txt', val_tf)
    counts = np.bincount(train_ds.labels, minlength=len(CLASSES))
    weights = [1.0 / counts[l] if counts[l] > 0 else 0 for l in train_ds.labels]
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.float), len(weights))
    train_ld = DataLoader(train_ds, batch_size=16, sampler=sampler, num_workers=0, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    test_ld = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)
    model = build_model()
    crit = FocalLoss(gamma=2.0)
    opt = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=5)
    scaler = torch.amp.GradScaler('cuda')
    best_bal_acc = 0.0
    patience_cnt = 0
    tr_losses, vl_losses = ([], [])
    for epoch in range(1, 61):
        tr_loss, tr_acc = train_epoch(model, train_ld, crit, opt, scaler)
        vl_loss, vl_bal_acc = validate(model, val_ld, crit)
        sched.step(vl_bal_acc)
        tr_losses.append(tr_loss)
        vl_losses.append(vl_loss)
        tag = ''
        if vl_bal_acc > best_bal_acc:
            best_bal_acc = vl_bal_acc
            patience_cnt = 0
            torch.save(model.state_dict(), SAVE_DIR / 'efficientnetv2m_best.pth')
            tag = ' ✅ NEW BEST'
        else:
            patience_cnt += 1
        print(f'Ep {epoch:02d}/60 | Tr Loss:{tr_loss:.4f} Acc:{tr_acc:.2%} | Vl Loss:{vl_loss:.4f} BalAcc:{vl_bal_acc:.2%} {tag}')
        if patience_cnt >= 15:
            print('Early stopping triggered!')
            break
    plt.plot(tr_losses, label='Train Loss')
    plt.plot(vl_losses, label='Val Loss')
    plt.legend()
    plt.savefig(SAVE_DIR / 'training_curves.png')
    plt.close()
    print('\n' + '=' * 60 + '\nPhase 4: Manganese Threshold Tuning\n')
    model.load_state_dict(torch.load(SAVE_DIR / 'efficientnetv2m_best.pth'))
    model.eval()
    val_probs, val_labels = ([], [])
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            for x, y in tqdm(val_ld, desc='Val Sweep'):
                p = torch.softmax(model(x.to(DEVICE)), dim=1)
                val_probs.extend(p.cpu().numpy())
                val_labels.extend(y.numpy())
    val_probs = np.array(val_probs)
    val_labels = np.array(val_labels)
    max_f1 = 0
    best_th = 0.5
    for th in np.arange(0.1, 0.99, 0.01):
        preds = np.copy(val_probs).argmax(axis=1)
        mang_mask = (preds == MANGANESE_IDX) & (val_probs[:, MANGANESE_IDX] < th)
        temp_probs = np.copy(val_probs)
        temp_probs[:, MANGANESE_IDX] = -1
        preds[mang_mask] = temp_probs.argmax(axis=1)[mang_mask]
        f1 = f1_score(val_labels, preds, average='macro')
        if f1 > max_f1:
            max_f1 = f1
            best_th = th
    print(f'  Best Manganese Threshold found: {best_th:.2f} (Macro F1={max_f1:.4f})')
    print('\n' + '=' * 60 + '\nPhase 5: Evaluating on Test Set\n')
    test_probs, test_labels = ([], [])
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            for x, y in tqdm(test_ld, desc='Test Check'):
                p = torch.softmax(model(x.to(DEVICE)), dim=1)
                test_probs.extend(p.cpu().numpy())
                test_labels.extend(y.numpy())
    test_probs = np.array(test_probs)
    test_labels = np.array(test_labels)
    base_preds = test_probs.argmax(axis=1)
    base_acc = (base_preds == test_labels).mean()
    base_report = classification_report(test_labels, base_preds, target_names=CLASSES, digits=4)
    with open(SAVE_DIR / 'test_report_v8.txt', 'w') as f:
        f.write(base_report)
    tuned_preds = np.copy(base_preds)
    mang_mask = (tuned_preds == MANGANESE_IDX) & (test_probs[:, MANGANESE_IDX] < best_th)
    temp_probs = np.copy(test_probs)
    temp_probs[:, MANGANESE_IDX] = -1
    tuned_preds[mang_mask] = temp_probs.argmax(axis=1)[mang_mask]
    tuned_acc = (tuned_preds == test_labels).mean()
    tuned_report = classification_report(test_labels, tuned_preds, target_names=CLASSES, digits=4)
    with open(SAVE_DIR / 'test_report_v8_threshold_tuned.txt', 'w') as f:
        f.write(tuned_report)
    cm = confusion_matrix(test_labels, tuned_preds)
    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f'Tuned CM (Acc: {tuned_acc:.2%})')
    plt.tight_layout()
    plt.savefig(SAVE_DIR / 'confusion_matrix_v8.png')
    plt.close()
    print('=' * 60)
    print('      ⭐⭐ FINAL PERFORMANCE SUMMARY ⭐⭐')
    print('=' * 60)
    print(f'Original Ensemble Baseline:        55.24%')
    print(f'New Phase 3 Unified Baseline:      {base_acc:.2%}')
    print(f'New Phase 4 Tuned Unified Base:    {tuned_acc:.2%}')
    print('=' * 60)
    print('All tasks complete. Model stored in saved_model_v8/')
if __name__ == '__main__':
    main()