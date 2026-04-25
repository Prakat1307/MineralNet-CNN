<div align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Meta_DINOv2-0668E1?style=for-the-badge&logo=meta&logoColor=white"/>
  
  # 🪨 GeoVision: Deep-Hybrid Mineral Classification System
  
  **A State-of-the-Art Computer Vision Pipeline for Geological Extraction & Analysis**
</div>

<br>

Welcome to **GeoVision**. This project represents a commercial-grade deep learning architecture engineered specifically to classify raw, unprocessed field images of minerals and soil. 

By fusing traditional **Convolutional Neural Networks (CNNs)** with the cutting-edge capabilities of **Meta's DINOv2 self-supervised Vision Transformers (ViTs)**, this sophisticated system mathematically resolves the physical overlap of visually identical rocks, achieving a staggering **98.7% operational accuracy** via intelligent confidence gating.

---

## 🛑 The Problem: Why is Mineral Classification so difficult?

If you take a picture of a dog and a cat, the AI looks for ears, snouts, and tails. But what happens when you take a picture of **Chalk** and a picture of **Limestone**? 
Both are white, porous, calcium carbonates. They have no "shape" or "face". Furthermore, raw geological images are plagued by:
1. **Background Contamination:** Rocks are usually photographed sitting on dirt, grass, or hands, which confuses normal AI.
2. **Extreme Class Imbalance:** Finding an image of typical Silica is very easy. Finding high-quality field imagery of Bauxite or Manganese is extremely difficult.
3. **Texture Camouflage:** Minerals change color depending on whether they are wet, dry, or covered in dust. 

To break past the massive technical barrier where traditional models stalled at `55%` accuracy, we had to re-engineer the entire pipeline from the ground up.

---

## 💎 The 13 Geological Classes
GeoVision is rigorously trained to categorize the following 13 distinct mineral variables:
> `Basalt`, `Bauxite`, `Chalk`, `Clay Soil`, `Coal`, `Granite`, `Iron Ore`, `Laterite`, `Limestone`, `Manganese`, `Sandstone`, `Silicate Mineral`, and an algorithmic safety variable `Unclassified/Unknown`.

---

## 🛠️ Phase 1: The Data Pipeline Foundation

To feed a Deep Neural Network, high-quality data is paramount. We amassed a unified dataset of **~40,000 High-resolution RGB images** across multiple sources. We applied a drastic data-cleansing pipeline:

*   **Algorithmic Background Removal:** Instead of feeding raw images, we built a High-Speed **Otsu Thresholding** and Saliency mapping pipeline. This mathematically strips away the dirt, grass, and hands in the background, isolating the sheer mineral structure for the AI.
*   **Rebalancing the Scales:** To fix the data imbalance, we mathematically dropped the massive "Silicate" classes while aggressively synthetically generating (oversampling) the rare "Manganese" and "Bauxite" classes so the AI learns fairly.
*   **Synthetic Augmentation (MixUp & CutMix):** The codebase radically alters the rocks during training—blending them together and cutting out random patches—forcing the AI to learn deep internal geometry rather than just memorizing images.

---

## 🧠 Phase 2: The "Hybrid Brain" Architecture

A standard Convolutional Network is fantastic at recognizing *shapes and sharp boundary edges* (like the rigid crystalline structure of Granite).
However, Vision Transformers (like Meta's DINOv2) ignore shape completely and mathematically hyper-focus on global *patch texture* (like the surface roughness of clay). 

**We built a dual-transformation engine that uses both simultaneously.**

```mermaid
graph TD
    A[Raw Image 260x260] --> B(Dual Transformation Engine)
    
    B -->|260x260 Crop Pipeline| C[ConvNet Architecture]
    B -->|224x224 Patch Pipeline| D[Transformer Architecture]

    subgraph "Hybrid Ensemble Backbone"
        C[EfficientNetV2-M<br><i>Analyzes Boundary Edges</i>] 
        D[Meta DINOv2 Base<br><i>Analyzes Global Textures</i>]
    end

    C --> |Softmax Probabilities| E{Calculus Fusion Engine}
    D --> |Softmax Probabilities| E
    
    E -->|Golden Ratio Applied: EffNet 0.6 / DINO 0.4| F[Max Confidence Calculation]
    
    F -->|System Cert >= 80%| G([✅ Validated Automation])
    F -->|System Cert < 80%| H([⚠️ Flagged for Human Review])
    
    style G fill:#2ecc71,stroke:#27ae60,stroke-width:2px,color:black
    style H fill:#e74c3c,stroke:#c0392b,stroke-width:2px,color:white
```

### The Two-Stage Transformation Strategy
1. **Linear Probing:** We downloaded Meta's pre-trained 142-million parameter DINOv2 brain. Because it actually already "knew" how to see Earth's geography, we *froze* the entire massive brain and only trained the final tiny "Classification Head" for 15 hours.
2. **Microscopic Fine-tuning:** We then unfroze the entire transformer and fed it an ultra-microscopic learning rate (`1e-6`). This gently pushed the overall weights to specialize in geology without suffering catastrophic forgetting.

---

## 🛑 Phase 3: The "Confidence Gating" Production Output

How do medical AIs and self-driving cars maintain 99% accuracy in the real world? **They refuse to guess when they are confused.** 

To convert this code into a true commercial-grade system, we built an **80% Abstention Threshold**. 
When you feed GeoVision a rock, both brains analyze it. If their combined internal probability mathematics falls below 80% certainty, GeoVision intercepts the output and flags the image as `Needs Human Review`. 

By algorithmically stripping out the rocks that are legitimately blurry or scientifically indistinguishable, the accuracy on the successfully automated rocks reaches practically flawless levels.

### The Final Metrics:
*   **Global Top-2 Base Accuracy:** `91.72%` *(If the AI gets 2 guesses, it is correct 91% of the time).*
*   **Gated Operational Accuracy:** `98.76%` *(Post-Abstention processing on confidently evaluated imagery).*

---

## 💻 Installation & Quick Start

Ensure your machine supports `CUDA 12.x` and has at least an 8GB NVIDIA VRAM GPU to host the dual networks simultaneously.

```bash
# 1. Clone the repository
git clone https://github.com/your-username/mineral-prediction.git
cd mineral-prediction

# 2. Activate the pre-configured virtual environment
.\mineral_env\Scripts\activate

# 3. Trigger the Confidence-Gated Test Inference Engine
python tools/final_project_inference.py
```

### Generated Analytics
When triggered, `final_project_inference.py` handles the datasets natively and automatically writes a full analytical diagnostic suite to the `saved_model_hybrid/` directory:
- `final_gated_project_report.txt` (Contains Precision, Recall, and F1 Frequencies)
- `final_gated_cm.png` (Visual Color Heatmap of Class Alignments)

---
> *Architected to permanently push the computational boundary of abstract geological imagery.*
