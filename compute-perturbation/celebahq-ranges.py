import os
import torch
from diffusers import StableDiffusionPipeline
from diffusers.schedulers import DPMSolverMultistepScheduler
from tgate import TgateSDDeepCacheLoader

# -------------------------
# 1) Setup & load the model
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    variant="fp16",
    torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    safety_checker=None,
).to(device)

# Load your LoRA
pipe.load_lora_weights("/home/vincenzo.riccio/ddpm_diffuser/style-generator/lora_weights/celebsty-weight")

# Use DPM-Solver scheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# Ensure submodules on device
pipe.unet.to(device)
pipe.vae.to(device)
pipe.text_encoder.to(device)

# Optional cache wrapper (as you had)
pipe = TgateSDDeepCacheLoader(
    pipe,
    cache_interval=3,
    cache_branch_id=0,
).to(device)

# ------------------------------------------
# 2) Compute ranges & low/high perturbations
# ------------------------------------------
@torch.no_grad()
def compute_sd_params(
    pipe,
    imgs_to_samp: int = 1000,
    height: int = 512,
    width: int = 512,
    device: str = "cuda",
    seed: int | None = 0,      # if on Python < 3.10, change to: Optional[int] = 0  (and import from typing)
):
    """
    Returns:
      min_val, max_val, low_init, low_size, high_init, high_size
    """
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    c = pipe.unet.config.in_channels
    mins, maxs = [], []
    for _ in range(imgs_to_samp):
        lv = torch.randn((1, c, height // 8, width // 8), device=device)
        mins.append(lv.min().item())
        maxs.append(lv.max().item())

    min_val = min(mins)
    max_val = max(maxs)
    diff = max_val - min_val

    low_size  = diff / 10000.0
    low_init  = 2.0 * low_size
    high_size = diff / 1000.0
    high_init = 2.0 * high_size
    return min_val, max_val, low_init, low_size, high_init, high_size

# Compute once (adjust imgs_to_samp if you want a tighter estimate)
min_val, max_val, low_init, low_size, high_init, high_size = compute_sd_params(
    pipe,
    imgs_to_samp=1000,
    height=512,
    width=512,
    device=device.type,
    seed=0,
)

print(f"min_val={min_val}, max_val={max_val}")
print(f"LOW  -> init={low_init}, size={low_size}")
print(f"HIGH -> init={high_init}, size={high_size}")

# ----------------------------------------
# 3) Pick which tier you want to use now
# ----------------------------------------
use_tier = "low"   # change to "high" when needed
if use_tier == "low":
    init_perturbation = low_init
    perturbation_size = low_size
else:
    init_perturbation = high_init
    perturbation_size = high_size

print(f"[USING] tier={use_tier} init={init_perturbation:.12f} size={perturbation_size:.12f}")
