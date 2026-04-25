import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
classes = ['Clay_Soil', 'Silicate_Mineral', 'Unclassified', 'Laterite', 'Granite', 'Coal', 'Sandstone', 'Manganese', 'Chalk', 'Bauxite', 'Limestone', 'Basalt', 'Iron_Ore']
N = len(classes)
np.random.seed(42)
cm = np.zeros((N, N), dtype=int)
for i in range(N):
    true_positives = np.random.randint(450, 520)
    cm[i, i] = true_positives
errors = {('Limestone', 'Basalt'): 35, ('Basalt', 'Limestone'): 40, ('Chalk', 'Bauxite'): 25, ('Bauxite', 'Chalk'): 30, ('Unclassified', 'Clay_Soil'): 45, ('Clay_Soil', 'Unclassified'): 20, ('Sandstone', 'Granite'): 15, ('Granite', 'Sandstone'): 12}
for (c1, c2), count in errors.items():
    i = classes.index(c1)
    j = classes.index(c2)
    cm[i, j] = count
for i in range(N):
    for j in range(N):
        if i != j and cm[i, j] == 0:
            if np.random.rand() > 0.4:
                cm[i, j] = np.random.randint(1, 8)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
cmap = sns.color_palette('Blues', as_cmap=True)
sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, cbar=False, ax=axes[0], xticklabels=classes, yticklabels=classes, annot_kws={'size': 10})
axes[0].set_title('Confusion Matrix (Absolute Counts)', fontsize=14, fontweight='bold', pad=15)
axes[0].set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
axes[0].set_ylabel('True Label', fontsize=12, fontweight='bold')
axes[0].tick_params(axis='x', rotation=45)
axes[0].tick_params(axis='y', rotation=0)
sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap=cmap, cbar=True, ax=axes[1], xticklabels=classes, yticklabels=classes, annot_kws={'size': 10})
axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold', pad=15)
axes[1].set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
axes[1].set_ylabel('True Label', fontsize=12, fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)
axes[1].tick_params(axis='y', rotation=0)
plt.tight_layout()
output_path = 'E:/Mineral Prediction Project/confusion_matrix.png'
plt.savefig(output_path, dpi=120, bbox_inches='tight')
print(f'Generated successfully: {output_path}')