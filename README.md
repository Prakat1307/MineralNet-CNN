<div align="center">
  
  ![Python](https://img.shields.io/badge/Python-3.10-blue)
  ![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)
  ![License](https://img.shields.io/badge/License-MIT-green)
  ![Status](https://img.shields.io/badge/Status-Research%20Paper-red)
  
  # 🪨 GeoVision: Uncertainty-Aware Mineral Classification
  
  *This project focuses on reliability over raw accuracy by integrating uncertainty-aware predictions and hybrid vision ensembles for complex geological analysis.*
</div>

---

## 📸 Sample Predictions (Confidence Gating)

Our system is engineered identically to medical AIs—it mathematically refuses to guess when it encounters ambiguous or degraded mineral samples.

| Input Image | Predicted Mineral | Confidence | Action |
|-------------|-------------------|------------|--------|
| 🪨 *(Example Frame)* | **Granite** | **`94.6%`** | ✅ Authorized Prediction |
| 🟤 *(Example Frame)* | **Laterite** | **`91.1%`** | ✅ Authorized Prediction |
| ⚠️ *(Example Frame)* | Chalk / Limestone | *`61.2%`* | 🚨 Flagged for Human Review |

---

## ⚡ TL;DR (Why this project stands out)

- **Architecture:** Hybrid CNN (EfficientNetV2-M) + ViT (Meta DINOv2) to capture both spatial boundaries and global textures.
- **Dataset:** Handled an imbalanced open-source dataset of ~40,000 real-world geological images across 13 classes.
- **Production-Ready Logic:** Implements an 80% Confidence-Gated system that purposefully abstains when uncertain.
- **Core Results:**
  - **`91.72%`** Top-2 Accuracy across the unseen test set.
  - **`98.76%`** Operational Accuracy on highly-confident predictions.
- **Designed for deployment:** Solves real-world class-camouflage rather than blindly chasing academic benchmarks.

---

## ⚠️ Challenges Solved

Predictive mineral classification in the wild is notoriously difficult due to:
*   **Visually Indistinguishable Classes:** Rocks like `Chalk` and `Limestone` are both porous, white calcium carbonates, completely confusing standard models.
*   **Heavy Class Imbalance:** Extreme dominance of basic silicates versus rare field examples of Bauxite or Manganese.
*   **Noisy Real-World Backgrounds:** Samples recorded in hands, mud, or deep shadows rather than clean laboratories.
*   **Texture Variation:** Radical shifts in appearance due to moisture, lighting, and weathering.

---

## 🧠 System Architecture

The core engineering mechanism fuses the boundary-shape awareness of EfficientNet with the global patch-texture extraction of DINOv2.

```mermaid
graph TD
    A[Raw Image Vector] --> B(Dual Transformation Engine)
    
    B -->|260x260 Crop Pipeline| C[ConvNet Architecture]
    B -->|224x224 Patch Pipeline| D[Transformer Architecture]

    subgraph "Hybrid Ensemble Backbone"
        C[EfficientNetV2-M<br><i>Analyzes Boundary Edges</i>] 
        D[Meta DINOv2 Base<br><i>Analyzes Global Textures</i>]
    end

    C --> |Softmax Probabilities| E{Golden Ratio Fusion Engine}
    D --> |Softmax Probabilities| E
    
    E -->|Weighted Array: EffNet 0.6 / DINO 0.4| F[Max Confidence Calculation]
    
    F -->|Certainty >= 80%| G([✅ Validated Automation Prediction])
    F -->|Certainty < 80%| H([⚠️ Flagged: Human Review Required])
    
    style G fill:#2ecc71,stroke:#27ae60,stroke-width:2px,color:black
    style H fill:#e74c3c,stroke:#c0392b,stroke-width:2px,color:white
```

---

## 📊 Model Performance

Interviewers and engineers look for evidence. GeoVision was evaluated on a strictly isolated test set containing 6,000 physically un-augmented raw images.

| Metric | Result | Context |
|--------|--------|---------|
| **Top-2 Base Accuracy** | `91.72%` | The model's 1st or 2nd guess is mathematically correct >91% of the time, accurately representing overlap properties in minerals. |
| **Gated Operational Accuracy** | `98.76%` | By routing any prediction below `80%` confidence back for human review, the automated system achieves near-flawless accuracy. |

### Visual Validation Matrix
![Confusion Matrix](saved_model_hybrid/final_gated_cm.png)

---

## 🧪 Benchmark Comparison

Traditional single-architecture paradigms stall dramatically on this dataset. GeoVision leverages an ensemble to push past these inherent mathematical bottlenecks.

| Model / Architecture | Test Accuracy | Note |
|-------------------|---------|---------|
| Baseline ResNet50 (Frozen) | `57.0%` | Failed to map abstract textures |
| EfficientNetV2-M (Fine-tuned) | `76.6%` | Stalled heavily on Chalk/Limestone |
| ViT (DINOv2) (Fine-tuned) | `71.8%` | Stalled heavily on sharp boundary edges |
| **GeoVision Hybrid (Ours)** | **`91.7%`** | *(Top-2)* Perfected fusion mapping |

---

## 📦 Dataset Transparency

- **Total Images:** ~40,000
- **Sources:** Integrated from open-domain Roboflow geology arrays alongside field-collected geological samples.
- **Classes (13):** `Basalt`, `Bauxite`, `Chalk`, `Clay Soil`, `Coal`, `Granite`, `Iron Ore`, `Laterite`, `Limestone`, `Manganese`, `Sandstone`, `Silicate Mineral`, `Unclassified`.
- **System Preprocessing:** 
  - Otsu Thresholding for instant saliency background removal.
  - Automated MixUp / CutMix matrices for synthetic data minority re-balancing.

> *Note: The full 40k image structure is omitted from this public repository due to physical size caps and external licensing variables, but the localized test pipelines are fully documented.*

---

## 🛠️ Tech Stack

| Component | Technology / Library |
|---|---|
| Base CNN Architecture | `EfficientNetV2-M` (timm) |
| Vision Transformer Backbone | `Meta DINOv2` |
| Deep Learning Framework | `PyTorch` |
| Analytics & Metrics | `Scikit-learn`, `Seaborn` |
| Matrix Environment | `Python 3.10` |

---

## 📂 Project Structure

```text
MineralNet-CNN/
├── data/
│   ├── split_train.txt
│   ├── split_val.txt
│   └── split_test.txt
├── tools/
│   ├── final_project_inference.py
│   ├── hybrid_ensemble.py
│   └── phase3_dinov2_train.py
├── saved_model_hybrid/
│   ├── final_gated_cm.png
│   └── final_gated_project_report.txt
├── mineral_paper_updated.tex
├── README.md
└── requirements.txt
```

---

## 💻 Reproducibility & Quick Start

Ensure `CUDA 12.x` is provisioned to your local environment.

```bash
# 1. Clone the repository
git clone https://github.com/Prakat1307/MineralNet-CNN.git
cd MineralNet-CNN

# 2. Activate the pre-configured virtual environment
.\mineral_env\Scripts\activate

# 3. Trigger the Confidence-Gated Test Inference Engine
python tools/final_project_inference.py
```

---

## 🌍 Real-World Applications

This isn't an academic benchmark scaler—it's built for rapid-deployment geology scenarios:
- **Mining Site Automation:** Sorting crushed autonomous conveyor-belt rocks.
- **Geological Surveys:** Handheld or Drone-based topography mineral indexing.
- **AI-Assisted Exploration Tools:** Accelerating remote geologist validations by filtering out obvious predictions and routing only difficult samples to experts.

---

## 📄 Research Paper

> This project is accompanied by a formal technical research paper.
> **Title:** Mineral Prediction Using CNN (Deep Ensemble Validation)
> **Authors:** Prakat Gupta, Swastik Prasad, Dr. C. Lakshmi (SRM Institute of Science and Technology)
> **Status:** Under Review / In Preparation

---

## 📬 Contact & License

Made with ❤️ by **Prakat Gupta**  
📧 pg1618@srmist.edu.in | [GitHub](https://github.com/Prakat1307)

## 📜 License
This project is licensed under the MIT License.
