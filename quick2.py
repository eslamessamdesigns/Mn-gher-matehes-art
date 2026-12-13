import sys, os, torch
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
key = sys.argv[1]
P = {
 "tag": "a cute yellow paper price tag character with a round hole and string on top, big shiny eyes, happy open smile, little white cartoon gloves, pink sneakers, holding a measuring tape",
 "boy": "cartoon young man with curly hot pink hair and sky blue sweater, scratching his head confused, yellow question marks around him",
}
style = "flat 2D vector sticker cartoon, explainer video illustration, clean even black outlines, flat bright colors, simple shading, isolated on solid pure black background"
neg = "photo, realistic, 3d, gradient background, pattern, stripes, frame, text, letters, watermark, blurry, deformed, extra limbs, costume, onesie"
torch.set_num_threads(os.cpu_count())
pipe = StableDiffusionXLPipeline.from_pretrained("Lykon/dreamshaper-xl-v2-turbo", torch_dtype=torch.float32)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="sde-dpmsolver++")
os.makedirs("out", exist_ok=True)
for seed in [3, 21]:
    img = pipe(prompt=P[key]+". "+style, negative_prompt=neg, num_inference_steps=8, guidance_scale=2.0,
               width=1024, height=1024, generator=torch.Generator("cpu").manual_seed(seed)).images[0]
    img.save(f"out/ds_{key}_{seed}.png"); print("saved", key, seed, flush=True)
