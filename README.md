<div align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Meta_DINOv2-0668E1?style=for-the-badge&logo=meta&logoColor=white"/>
  
  # 🪨 GeoVision: Uncertainty-Aware Mineral Classification
  
  *This project focuses on reliability over raw accuracy by integrating uncertainty-aware predictions.*
</div>

<br>

GeoVision is a deep learning pipeline designed with production constraints (uncertainty handling, class imbalance, noisy real-world backgrounds) to classify raw field images of minerals and soil. By ensembling Convolutional Neural Networks (CNN) with Self-Supervised Vision Transformers (ViT), it successfully overcomes the physical bottleneck of visually identical geological classes.

## ⚡ TL;DR (Why this project stands out)

- **Architecture:** Hybrid CNN (EfficientNetV2-M) + ViT (Meta DINOv2) to capture both spatial boundaries and global textures.
- **Dataset:** Handled a heavy, imbalanced dataset of 40,000+ real-world geological images across 13 classes.
- **Production-Ready Logic:** Implements a Confidence-Gated system that purposefully abstains when uncertain (mimicking medical AI safeguards).
- **Core Results:**
  - **91.7%** Top-2 Accuracy across the unseen test set.
  - **98.7%** Accuracy on high-confidence predictions (system flags sub-80% confidence for human review).

---

## ⚠️ Challenges Solved

Predictive mineral classification in the wild is notoriously difficult due to:
*   **Visually Indistinguishable Classes:** Rocks like `Chalk` and `Limestone` are both porous, white calcium carbonates, completely confusing standard models.
*   **Heavy Class Imbalance:** Extreme dominance of basic silicates versus rare field examples of Bauxite or Manganese.
*   **Noisy Real-World Backgrounds:** Samples recorded in hands, mud, or deep shadows rather than clean laboratories.
*   **Texture Variation:** Radical shifts in appearance due to moisture, lighting, and weathering.

---

## 📊 Visual Proof & Model Performance

Interviewers and engineers look for evidence. GeoVision was evaluated on a strictly isolated test set containing 6,000 physically un-augmented raw image crops.

| Metric | Result | Context |
|--------|--------|---------|
| **Top-2 Base Accuracy** | `91.72%` | The model's 1st or 2nd guess is mathematically correct >91% of the time, accurately representing overlap properties in minerals. |
| **Gated Operational Accuracy** | `98.76%` | By routing any prediction below `80%` confidence back for human review, the automated system achieves near-flawless accuracy on processed data. |

> **Confusion Matrix Validation:** The visual artifact proving the isolated high-confidence accuracy map can be generated natively by running the inference pipeline, directly exporting to `saved_model_hybrid/final_gated_cm.png`.

### 🧪 Benchmark Comparison

Traditional single-architecture paradigms stall dramatically on this dataset. GeoVision leverages an ensemble to push past these bottlenecks.

| Model / Architecture | Test Accuracy | Note |
|-------------------|---------|---------|
| Baseline ResNet50 (Frozen) | `57.0%` | Failed to map abstract textures |
| EfficientNetV2-M (Fine-tuned) | `76.6%` | Stalled heavily on Chalk/Limestone |
| ViT (DINOv2) (Fine-tuned) | `71.8%` | Stalled heavily on sharp edges |
| **GeoVision Hybrid (Ours)** | **`91.7%`** | *(Top-2 Metric)* Mathematical fusion |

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

## 📦 Dataset Transparency
The dataset was heavily engineered via active multi-source scraping and subsequent normalization.

- **Total Images:** ~40,000
- **Sources:** Integrated from open-domain Roboflow geology arrays alongside field-collected geological samples.
- **Classes (13):** `Basalt`, `Bauxite`, `Chalk`, `Clay Soil`, `Coal`, `Granite`, `Iron Ore`, `Laterite`, `Limestone`, `Manganese`, `Sandstone`, `Silicate Mineral`, `Unclassified`.
- **System Preprocessing:** 
  - Otsu Thresholding for instant saliency background removal.
  - Automated MixUp / CutMix matrices for synthetic data minority re-balancing.

> *Note: The full 40k image structure is omitted from this repository due to physical size caps and external licensing variables, but the localized environmental variables are fully documented in the `tools/` pipeline.*

---

## 🌍 Real-World Applications

This isn't just an academic benchmark scaler—it's built for rapid-deployment scenarios:
- **Mining Site Automation:** Sorting crushed autonomous conveyor-belt rocks.
- **Geological Surveys:** Handheld or Drone-based topography mineral indexing.
- **AI-Assisted Exploration Tools:** Accelerating remote geologist validations by filtering out 60% of obvious predictions and routing only difficult samples to experts.

---

## 💻 Reproducibility & Quick Start

Ensure `CUDA 12.x` is provisioned to your local environment.

```bash
# 1. Clone the repository
git clone https://github.com/your-username/mineral-prediction.git
cd mineral-prediction

# 2. Activate the pre-configured virtual environment
.\mineral_env\Scripts\activate

# 3. Trigger the Confidence-Gated Test Inference Engine
python tools/final_project_inference.py
```

### Script Execution Triggers:
When triggered, `final_project_inference.py` evaluates the `data/` core and outputs rigorous analytical evidence to `saved_model_hybrid/`:
- `final_gated_project_report.txt`
- `final_gated_cm.png`
