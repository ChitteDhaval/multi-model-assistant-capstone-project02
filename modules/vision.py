"""
Module 2 - Vision Processing
Handles Image Captioning (Groq Llama Vision) and Image Generation (HuggingFace Stable Diffusion)
"""

import os
import base64
from groq import Groq
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
hf_client = InferenceClient(token=os.getenv("HUGGINGFACE_API_TOKEN"))


def caption_image(image_path):
    """Generate a descriptive caption for an uploaded image using Groq Llama Vision"""
    try:
        with open(image_path, "rb") as img_file:
            base64_image = base64.b64encode(img_file.read()).decode("utf-8")

        # Detect image MIME type
        ext = image_path.lower().split(".")[-1]
        mime_map = {"png": "image/png", "gif": "image/gif", "webp": "image/webp"}
        media_type = mime_map.get(ext, "image/jpeg")

        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Describe this image in detail. Provide a comprehensive and descriptive caption covering the main subjects, setting, colors, and any notable elements.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            model="llama-4-scout-17b-16e-instruct",
            temperature=0.7,
            max_tokens=1024,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error generating caption: {str(e)}"


def generate_image(prompt):
    """Generate an image from a text prompt using HuggingFace Stable Diffusion"""
    try:
        enhanced_prompt = f"High quality, detailed, professional: {prompt}"
        image = hf_client.text_to_image(
            prompt=enhanced_prompt,
            model="stabilityai/stable-diffusion-xl-base-1.0",
        )
        return image
    except Exception as e:
        print(f"Error generating image: {str(e)}")
        return None
