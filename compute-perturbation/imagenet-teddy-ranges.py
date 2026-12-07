import os
from diffusers import StableDiffusionPipeline
from diffusers.schedulers import DPMSolverMultistepScheduler
from tgate import TgateSDDeepCacheLoader
import re
import random
import numpy as np
import torch
import pandas as pd
#import wandb
from torch import autocast
from PIL import Image
from torchvision import transforms
from collections import Counter
#from cifar10_classifier.model import VGGNet
#run =wandb.init(project="sinvadtestfitness2")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
torch.backends.cudnn.benchmark = False
generator = torch.Generator(device = 'cuda')
torch.use_deterministic_algorithms(True)
classifier = torch.hub.load('pytorch/vision:v0.10.0', 'vgg19_bn', pretrained=True).to(device)
classifier.eval()
transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Configuration
#proj_path = "./imgpizz-style/"
#os.makedirs(proj_path, exist_ok=True)
#csv_path = os.path.join(proj_path, "used_prompts.csv")

# Load classifier
classifier = torch.hub.load('pytorch/vision:v0.10.0', 'vgg19_bn', pretrained=True).to(device)
classifier.eval()

# Load SD
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    variant="fp16", torch_dtype=torch.float16, safety_checker=None
).to(device)
#pipe.load_lora_weights("./lora_weights/imgnet")
# Load both LoRAs as named adapters
pipe.load_lora_weights("./lora_weights/teddy-weight", adapter_name="concept")
pipe.load_lora_weights("./lora_weights/teddysty-weight", adapter_name="style")

# Merge them into an active adapter
pipe.set_adapters(["concept", "style"], adapter_weights=[0.01,0.3])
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
df.loc["Low Perturbation", "Init Perturbation"] = low_perturbation_size
df.loc["Low Perturbation", "Perturbation Size"] = low_init_perturbation

# High perturbation
df.loc["High Perturbation", "Init Perturbation"] = high_perturbation_size
df.loc["High Perturbation", "Perturbation Size"] = high_init_perturbation

# Save to an Excel file
output_file = "sample_ranges_sdimgteddy_perturbations.xlsx"
df.to_excel(output_file, index=False)

print(f"Results saved to {output_file}")
