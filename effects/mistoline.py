import cv2
from PIL import Image
import torch
import numpy as np
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline, AutoencoderKL
from controlnet_aux import LineartDetector, CannyDetector

if not torch.cuda.is_available():
    print("WARNING: CUDA is not available. This will be incredibly slow.")
    device = "cpu"
else:
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    device = "cuda"


prompt = "high quality charcoal drawing, rough sketch, pencil art, masterpiece, black and white"
negative_prompt = "color, photo, realistic, 3d render, blurry, ugly, messy"
height = 1024  # SDXL prefers 1024x1024 usually, resize inputs accordingly
width = 1024

controlnet = ControlNetModel.from_single_file(
    "https://huggingface.co/TheMistoAI/MistoLine/resolve/main/mistoLine_fp16.safetensors",
    torch_dtype=torch.float16
)

vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)

pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    controlnet=controlnet,
    vae=vae,
    torch_dtype=torch.float16
)

pipe.enable_model_cpu_offload()
pipe.enable_vae_slicing()

preprocessor = LineartDetector.from_pretrained("lllyasviel/Annotators").to(device)

def sketch_effect(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    pil_image = pil_image.resize((width, height))

    control_image = preprocessor(pil_image, detect_resolution=1024, image_resolution=1024)

    result = pipe(
        prompt,
        negative_prompt=negative_prompt,
        image=control_image,
        num_inference_steps=25,
        controlnet_conditioning_scale=0.6, # Lower allows more "sketchy" freedom, Higher (1.0) is strict
    ).images[0]

    # Convert back to BGR for video saving
    result_np = np.array(result)
    result_bgr = cv2.resize(cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR), (frame.shape[1], frame.shape[0]))
    frame[:] = result_bgr