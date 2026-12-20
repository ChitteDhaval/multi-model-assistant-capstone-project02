"""
Module 2 - Vision Processing
Handles Image Captioning (Groq Vision) and Image Generation (Pollinations.ai)
"""

import os
import io
import base64
import random
import urllib.parse
import requests
from PIL import Image
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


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
            model="qwen/qwen3.8-27b",
            temperature=0.7,
            max_tokens=1024,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error generating caption: {str(e)}"


def generate_image(prompt):
    """Generate an image from a text prompt using Pollinations.ai (no API key required)"""
    enhanced_prompt = f"High quality, detailed, professional: {prompt}"
    encoded_prompt = urllib.parse.quote(enhanced_prompt, safe="")
    seed = random.randint(0, 1_000_000)
    url = (
        f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        f"?width=768&height=768&seed={seed}&nologo=true"
    )
    try:
        response = requests.get(url, timeout=60)
        if response.status_code != 200:
            err_msg = f"HTTP {response.status_code}"
            try:
                data = response.json()
                api_msg = data.get("error", {}).get("message")
                if api_msg:
                    err_msg = api_msg
            except ValueError:
                pass
            raise RuntimeError(err_msg)
        content_type = response.headers.get("content-type", "")
        if not content_type.startswith("image/"):
            raise RuntimeError(f"Unexpected response type: {content_type}")
        image = Image.open(io.BytesIO(response.content)).convert("RGB")
        return image
    except Exception as e:
        print(f"Error generating image: {str(e)}")
        raise RuntimeError(f"Image generation failed: {str(e)}") from e
