import os
import random
import re
import subprocess
import torch
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import csv
from torchvision import transforms
from DeepCache import DeepCacheSDHelper
from tgate import TgateSDDeepCacheLoader
#from StableDiffusionParallPipeline.libs.StableDiffusionParallelPipeline import StableDiffusionParallelPipeline
from diffusers.schedulers import DPMSolverMultistepScheduler
import torch
#import wandb
from torch import autocast
from PIL import Image
from cifar10_classifier.model import VGGNet
from diffusers import StableDiffusionPipeline

# === Preprocess Image ===
def process_image(image):
    """
    Resize a 3-channel RGB PIL Image to 32x32 pixels and convert it to a PyTorch tensor.

    Parameters:
    - image (PIL.Image): The input RGB image.

    Returns:
    - tensor (torch.Tensor): The processed image as a PyTorch tensor.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("The provided image needs to be a PIL Image.")

    # Convert PIL Image to numpy array (RGB)
    img_np = np.array(image)

    # Resize the image to 32x32 pixels if it's not already that size
    if img_np.shape[0] != 32 or img_np.shape[1] != 32:
        resized_image = cv2.resize(img_np, (32, 32), interpolation=cv2.INTER_NEAREST)
    else:
        resized_image = img_np

    # Convert the numpy array back to PIL Image (to use torchvision transforms)
    img_pil = Image.fromarray(resized_image)

    # Convert PIL Image to PyTorch Tensor
    transform = transforms.ToTensor()
    tensor = transform(img_pil)

    return tensor


# === Load Model and Setup ===
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
torch.use_deterministic_algorithms(True)
generator = torch.Generator(device='cuda')

# Configuration
transform = transforms.Compose(
    [
        transforms.Resize((32, 32)),
        #transforms.Grayscale(num_output_channels=1),  # This converts to grayscale
        transforms.ToTensor(),
    ]
)
proj_path = "./cifar10_sty/"
os.makedirs(proj_path, exist_ok=True)
csv_path = os.path.join(proj_path, "used_prompts.csv")

# Load classifier
img_size = 32 * 32
classifier = VGGNet().to(device)
classifier.load_state_dict(torch.load("./cifar10_classifier/CIFAR10_cifar10_train.pynet.pth",map_location=device))
classifier.eval()


# Load SD
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    variant="fp16", torch_dtype=torch.float16, safety_checker=None
).to(device)
#pipe.load_lora_weights("./lora_weights/cifar10")
pipe.load_lora_weights("./lora_weights/cifar10", adapter_name="concept")

# Load second LoRA (style)
pipe.load_lora_weights("./lora_weights/lorasty-cifar10", adapter_name="style")

# Merge them into an active adapter
pipe.set_adapters(["concept", "style"], adapter_weights=[0.7,0.5])
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe.unet.to(device)
pipe.vae.to(device)
pipe.text_encoder.to(device)
pipe = TgateSDDeepCacheLoader(
       pipe,
       cache_interval=3,
       cache_branch_id=0,
).to(device)
saved_images = 0
seedSelect = 0
random.seed(seedSelect)
np.random.seed(seedSelect)
torch.manual_seed(seedSelect)
generator = generator.manual_seed(seedSelect)
imgs_to_samp = 1000
sample_ranges = []
unique_prompts = set()
height = 512
width = 512
num_inference_steps = 25
from llama_cpp import Llama
for _ in range(imgs_to_samp):
    # Generate a random latent vector for each sample
    original_lv1 = torch.randn((1, pipe.unet.config.in_channels, height // 8, width // 8), device=device)
    
  
    min_val = torch.min(original_lv1).item()
    max_val = torch.max(original_lv1).item()
    
    # Append the range to the list
    sample_ranges.append((min_val, max_val))

# Compute the min of all min values and max of all max values
min_of_mins = min([min_val for min_val, _ in sample_ranges])
max_of_maxs = max([max_val for _, max_val in sample_ranges])

# Compute the difference (max - min)
diff = max_of_maxs - min_of_mins

# Low perturbation calculations (diff / 10000)
low_init_perturbation = diff / 10000
low_perturbation_size = 2 * low_init_perturbation

# High perturbation calculations (diff / 1000)
high_init_perturbation = diff / 1000
high_perturbation_size = 2 * high_init_perturbation

# Save the results to an Excel file using pandas
results = {
    "Sample Index": list(range(len(sample_ranges))),
    "Min Value": [min_val for min_val, _ in sample_ranges],
    "Max Value": [max_val for _, max_val in sample_ranges],
}

# Create a DataFrame and save the ranges
df = pd.DataFrame(results)

# Add computed values for low and high perturbation
df.loc["Summary", "Min Value"] = min_of_mins
df.loc["Summary", "Max Value"] = max_of_maxs
df.loc["Summary", "Difference (Max - Min)"] = diff

# Low perturbation
df.loc["Low Perturbation", "Init Perturbation"] = low_init_perturbation
df.loc["Low Perturbation", "Perturbation Size"] = low_perturbation_size

# High perturbation
df.loc["High Perturbation", "Init Perturbation"] = high_init_perturbation
df.loc["High Perturbation", "Perturbation Size"] = high_perturbation_size

# Save to an Excel file
output_file = "sample_ranges_sdcifar_perturbations.xlsx"
df.to_excel(output_file, index=False)

print(f"Results saved to {output_file}")
