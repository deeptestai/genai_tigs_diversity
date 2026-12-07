# Diversity Evaluation of Stable Diffusion Models

## Overview

This project investigates the diversity behavior of Stable Diffusion (SD) models under different prompt-construction strategies, focusing on the influence of prompt diversity on generated image outputs.

We conduct experiments on three widely used datasets: **CIFAR-10**, **ImageNet**, and **CelebA-HQ**. For each dataset, we use large language models (LLMs) to generate diverse prompts and examine how Stable Diffusion models respond to variations in textual conditioning.

## Objective

To investigate the effectiveness of  Diverse Prompt Test Input Generation (DP-TIG) in improving the diversity of Stable Diffusion-generated test inputs compared with Fixed Prompt Test Input Generation (FP-TIG), across CIFAR-10, ImageNet, and CelebA-HQ, using automated diversity metrics and human evaluation.

## Comparison with Baseline

To quantify the effect of prompt diversity, we compare the results against a baseline model using fixed prompts. Both approaches use the same Stable Diffusion model and experimental setup, while differing in their prompt-construction strategies.

This comparison helps determine whether introducing diverse prompts leads to greater diversity in generated images and provides insights into the sensitivity of Stable Diffusion models to textual conditioning.

## Methodology

1. **Prompt Generation:** Generate diverse prompts for each dataset using an LLM.
2. **Image Generation:** Feed the generated prompts into the Stable Diffusion model to produce images.
3. **Diversity Measurement:** Compute diversity metrics using pretrained models, including ResNet-50 and CLIP-32, to evaluate diversity at:
   - **Pixel level:** Capture variations in low-level visual details.
   - **Semantic level:** Capture differences in high-level visual and conceptual content.
4. **Baseline Comparison:** Compare the diversity scores obtained using LLM-generated prompts against those obtained using fixed prompts.
5. **Cross-Dataset Analysis:** Examine the results across CIFAR-10, ImageNet, and CelebA-HQ to understand how dataset characteristics affect the observed diversity.

## Datasets

- **CIFAR-10**
- **ImageNet**
- **CelebA-HQ**

## Repository Structure  

```text
genai_tigs_diversity/

├── diversity/                  # Scripts for computing image diversity using CLIP-32 and ResNet-50.
│
├── evaluation_results/         # Human evaluation results and mutation extent ranges for each model.
│
├── experiments/                # Dataset-specific experiments for CelebA-HQ, CIFAR-10, and ImageNet.
│
├── compute-perturbation/       # Scripts and parameter configurations for computing latent-space perturbation ranges.
│
├── CelebA-HQ-attribute-label.txt # CelebA-HQ facial attribute labels.
│
└── README.md                   # Project documentation.
```
## Model and Classifier Links

- **Stable Diffusion (SD) Model:**  
  [Download here](https://drive.google.com/file/d/13Nmgr0GwnbOoD9STRlKsPAEcbURTYaP8/view?usp=sharing)

- **CelebA-HQ Classifier:**  
  [Download here](https://drive.google.com/file/d/1vJryoK4GcStp39O5yK9Z3BmEWnHkKIrL/view?usp=sharing)

- **CIFAR-10 Classifier:**  
  [Download here](https://drive.google.com/file/d/1wiO8UdJgChipVU0QI6f77ycM22twHf0G/view?usp=sharing)

## Reference


