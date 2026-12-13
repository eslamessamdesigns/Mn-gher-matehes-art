import sys, os, torch
from diffusers import StableDiffusionXLPipeline
key = sys.argv[1]
style = open("prompts/style.txt").read().strip()
scenes = dict((a.strip(), b) for a, b in (l.split("|",1) for l in open("prompts/scenes.txt").read().splitlines() if "|" in l))
scene = scenes[key].strip()
prompt = scene + ". " + style
neg = ("photo, realistic, photorealistic, 3d render, gradient, texture, noise, blurry, "
       "text, letters, words, numbers, watermark, logo, white sticker border, thick outer stroke, "
       "deformed hands, extra fingers, multiple subjects, busy background")
torch.set_num_threads(os.cpu_count())
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float32,
    use_safetensors=True, variant="fp16")
pipe.set_progress_bar_config(disable=False)
os.makedirs("out", exist_ok=True)
for seed in [11, 42]:
    g = torch.Generator("cpu").manual_seed(seed)
    img = pipe(prompt=prompt, negative_prompt=neg, num_inference_steps=26,
               guidance_scale=7.0, width=1024, height=1024, generator=g).images[0]
    img.save(f"out/{key}_s{seed}.png")
    print("saved", key, seed, flush=True)
