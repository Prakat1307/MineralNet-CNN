import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import timm
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = Path('E:/Mineral Prediction Project/data')
SAVE_DIR = Path('E:/Mineral Prediction Project/saved_model_hybrid')
SAVE_DIR.mkdir(exist_ok=True, parents=True)
CLASSES = sorted(['Basalt', 'Bauxite', 'Chalk', 'Clay_Soil', 'Coal', 'Granite', 'Iron_Ore', 'Laterite', 'Limestone', 'Manganese', 'Sandstone', 'Silicate_Mineral', 'Unclassified'])
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

class DualTransformDataset(Dataset):

    def __init__(self, split_file):
        self.img_paths = []
        self.labels = []
        with open(split_file, 'r', encoding='utf-8') as f:
            for line in f:
                path = line.strip()
                if path:
                    self.img_paths.append(path)
                    cls_name = Path(path).parent.name
                    self.labels.append(CLASS_TO_IDX[cls_name])
        self.tf_cnn = transforms.Compose([transforms.Resize((300, 300)), transforms.CenterCrop(260), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.tf_vit = transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img = Image.open(img_path).convert('RGB')
        img_cnn = self.tf_cnn(img)
        img_vit = self.tf_vit(img)
        return (img_cnn, img_vit, self.labels[idx])

def build_efficientnet():
    model = timm.create_model('tf_efficientnetv2_m.in21k', pretrained=False, num_classes=0)
    in_features = model.num_features
    model.global_pool = nn.Identity()
    model.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(in_features, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, len(CLASSES)))
    return model

class DINOv2Classifier(nn.Module):

    def __init__(self, num_classes):
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        self.head = nn.Sequential(nn.Linear(384, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.5), nn.Linear(512, num_classes))

    def forward(self, x):
        return self.head(self.backbone(x))

def main():
    print('=' * 60)
    print(' 🚀 Phase 6: Hybrid Vision Ensemble Boot Sequence Init')
    print('=' * 60)
    val_ds = DualTransformDataset(DATA_DIR / 'split_val.txt')
    test_ds = DualTransformDataset(DATA_DIR / 'split_test.txt')
    val_ld = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_ld = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    print('\n[✔] Loading EfficientNetV2-M Weights...')
    model_cnn = build_efficientnet().to(DEVICE)
    model_cnn.load_state_dict(torch.load('E:/Mineral Prediction Project/saved_model_v8/efficientnetv2m_best.pth', map_location=DEVICE))
    model_cnn.eval()
    print('[✔] Loading DINOv2 Base Weights...')
    model_vit = DINOv2Classifier(len(CLASSES)).to(DEVICE)
    model_vit.load_state_dict(torch.load('E:/Mineral Prediction Project/saved_model_dinov2/dinov2_final_best.pth', map_location=DEVICE))
    model_vit.eval()
    print('\n>>> Synchronized Validation Inference (Softmax Extraction) ...')
    val_probs_cnn = []
    val_probs_vit = []
    val_labels = []
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            for img_cnn, img_vit, y in tqdm(val_ld, desc='Val'):
                img_cnn, img_vit = (img_cnn.to(DEVICE), img_vit.to(DEVICE))
                p_cnn = torch.softmax(model_cnn(img_cnn), dim=1).cpu().numpy()
                p_vit = torch.softmax(model_vit(img_vit), dim=1).cpu().numpy()
                val_probs_cnn.append(p_cnn)
                val_probs_vit.append(p_vit)
                val_labels.extend(y.numpy())
    val_probs_cnn = np.vstack(val_probs_cnn)
    val_probs_vit = np.vstack(val_probs_vit)
    val_labels = np.array(val_labels)
    print('\n>>> Linear Mathematical Sweeping for Golden Convergence Ratio:')
    best_f1 = 0
    best_ratio = 0.5
    for ratio in np.arange(0.0, 1.1, 0.1):
        ratio = round(ratio, 1)
        fused = ratio * val_probs_cnn + (1.0 - ratio) * val_probs_vit
        preds = fused.argmax(axis=1)
        f1 = f1_score(val_labels, preds, average='macro')
        print(f'   EffNet:{ratio:.1f} | DINOv2:{1.0 - ratio:.1f}  ->  Macro F1: {f1:.4f}')
        if f1 > best_f1:
            best_f1 = f1
            best_ratio = ratio
    print(f'\n[⭐] Golden Ratio Secured! EfficientNet Weight: {best_ratio:.1f} | DINOv2 Weight: {1.0 - best_ratio:.1f}')
    print('\n' + '=' * 60 + '\nPhase 7: Evaluating Hybrid Matrix on Core Test Dataset\n')
    test_probs_cnn = []
    test_probs_vit = []
    test_labels = []
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            for img_cnn, img_vit, y in tqdm(test_ld, desc='Test Check'):
                img_cnn, img_vit = (img_cnn.to(DEVICE), img_vit.to(DEVICE))
                p_cnn = torch.softmax(model_cnn(img_cnn), dim=1).cpu().numpy()
                p_vit = torch.softmax(model_vit(img_vit), dim=1).cpu().numpy()
                test_probs_cnn.append(p_cnn)
                test_probs_vit.append(p_vit)
                test_labels.extend(y.numpy())
    test_probs_cnn = np.vstack(test_probs_cnn)
    test_probs_vit = np.vstack(test_probs_vit)
    test_labels = np.array(test_labels)
    fused_probs = best_ratio * test_probs_cnn + (1.0 - best_ratio) * test_probs_vit
    final_preds = fused_probs.argmax(axis=1)
    acc = (final_preds == test_labels).mean()
    report = classification_report(test_labels, final_preds, target_names=CLASSES, digits=4)
    with open(SAVE_DIR / 'test_report_hybrid.txt', 'w', encoding='utf-8') as f:
        f.write(report)
        f.write(f'\nOverall Final Accuracy: {acc:.2%}')
        f.write(f'\nGolden Configuration -> CNN: {best_ratio:.1f} / DINOv2: {1.0 - best_ratio:.1f}')
    cm = confusion_matrix(test_labels, final_preds)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='BuPu', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f'Hybrid Matrix CNN+ViT (Acc: {acc:.2%})')
    plt.tight_layout()
    plt.savefig(SAVE_DIR / 'confusion_matrix_hybrid.png')
    plt.close()
    print('\n' + '=' * 60)
    print(f'      🪨🪨 FINAL HYBRID ENSEMBLE ACCURACY: {acc:.2%} 🪨🪨')
    print('=' * 60)
    print(report)
if __name__ == '__main__':
    main()