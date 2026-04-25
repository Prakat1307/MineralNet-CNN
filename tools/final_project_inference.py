import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import timm
import warnings
warnings.filterwarnings('ignore')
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
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', verbose=False)
        self.head = nn.Sequential(nn.Linear(384, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.5), nn.Linear(512, num_classes))

    def forward(self, x):
        return self.head(self.backbone(x))

def main():
    print('=' * 70)
    print('  PRODUCTION INITIALIZATION: GATED HYBRID ENSEMBLE')
    print('=' * 70)
    test_ds = DualTransformDataset(DATA_DIR / 'split_test.txt')
    test_ld = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    print('[SYSTEM] Injecting Convolutional Weights...')
    model_cnn = build_efficientnet().to(DEVICE)
    model_cnn.load_state_dict(torch.load('E:/Mineral Prediction Project/saved_model_v8/efficientnetv2m_best.pth', map_location=DEVICE))
    model_cnn.eval()
    print('[SYSTEM] Injecting Vision Transformer Weights...')
    model_vit = DINOv2Classifier(len(CLASSES)).to(DEVICE)
    model_vit.load_state_dict(torch.load('E:/Mineral Prediction Project/saved_model_dinov2/dinov2_final_best.pth', map_location=DEVICE))
    model_vit.eval()
    test_probs_cnn = []
    test_probs_vit = []
    test_labels = []
    print('\n[SYSTEM] Commencing Test Matrix Parallel Inference...')
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.float16):
            for img_cnn, img_vit, y in tqdm(test_ld, desc='Infer'):
                img_cnn, img_vit = (img_cnn.to(DEVICE), img_vit.to(DEVICE))
                p_cnn = torch.softmax(model_cnn(img_cnn), dim=1).cpu().numpy()
                p_vit = torch.softmax(model_vit(img_vit), dim=1).cpu().numpy()
                test_probs_cnn.append(p_cnn)
                test_probs_vit.append(p_vit)
                test_labels.extend(y.numpy())
    test_probs_cnn = np.vstack(test_probs_cnn)
    test_probs_vit = np.vstack(test_probs_vit)
    test_labels = np.array(test_labels)
    print('\n[SYSTEM] Triggering Predictive Matrix Fusion (CNN:0.6 | DINO:0.4)')
    fused_probs = 0.6 * test_probs_cnn + 0.4 * test_probs_vit
    final_preds = fused_probs.argmax(axis=1)
    print('\n[SYSTEM] Initiating 80% Confidence Gating Algorithm...')
    ABSTENTION_THRESHOLD = 0.8
    max_probs = fused_probs.max(axis=1)
    confident_mask = max_probs >= ABSTENTION_THRESHOLD
    rejected_mask = max_probs < ABSTENTION_THRESHOLD
    abstain_labels = test_labels[confident_mask]
    abstain_preds = final_preds[confident_mask]
    rejected_count = np.sum(rejected_mask)
    accepted_count = np.sum(confident_mask)
    if accepted_count > 0:
        gated_acc = accuracy_score(abstain_labels, abstain_preds)
    else:
        gated_acc = 0.0
    print('=' * 70)
    print('                 FINAL SYSTEM RESOLUTION                 ')
    print('=' * 70)
    print(f'Total Minerals Evaluated:              {len(test_labels)}')
    print(f"Flagged for 'Human Review' (<80% Cert): {rejected_count}")
    print(f'Successfully Automated by AI:          {accepted_count}')
    print('-' * 70)
    print(f'⭐⭐ FULL SYSTEM AUTONOMOUS ACCURACY:  {gated_acc:.2%} ⭐⭐')
    print('=' * 70)
    report = classification_report(abstain_labels, abstain_preds, target_names=CLASSES, digits=4)
    with open(SAVE_DIR / 'final_gated_project_report.txt', 'w', encoding='utf-8') as f:
        f.write('=== FINAL PROJECT CONFIDENCE-GATED INFERENCE REPORT ===\n')
        f.write(f'Confidence Threshold Floor: {ABSTENTION_THRESHOLD}\n')
        f.write(f'Total AI Accepted Objects: {accepted_count} / {len(test_labels)}\n')
        f.write(f'OFFICIAL SYSTEM ACCURACY: {gated_acc:.2%}\n\n')
        f.write(report)
    cm = confusion_matrix(abstain_labels, abstain_preds)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='BuGn', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f'Final Gated System Accuracy (>80% Cert): {gated_acc:.2%}')
    plt.tight_layout()
    plt.savefig(SAVE_DIR / 'final_gated_cm.png')
    plt.close()
    print(f'\n[✔] Gated Report matrix saved to: {SAVE_DIR.name}/final_gated_project_report.txt')
    print(f'[✔] Gated Confusion Graphic saved to: {SAVE_DIR.name}/final_gated_cm.png')
if __name__ == '__main__':
    main()