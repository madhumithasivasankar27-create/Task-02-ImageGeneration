from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

pipe = pipe.to("cpu")

prompt = input("Enter image description: ")

image = pipe(prompt).images[0]

image.save("generated_image.png")

print("Image saved as generated_image.png")