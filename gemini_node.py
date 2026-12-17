import os
import io
import wave
import torch
import numpy as np
from PIL import Image
from google import genai
from google.genai import types

class GeminiChatNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True}),
                "api_key": ("STRING", {"default": "", "multiline": False, "tooltip": "Directly put Gemini API key or .env variable name (GEMINI_API_KEY)"}),
                "model": ([
                    "gemini-4-neon",
                    "gemini-4-carbon",
                    "gemini-4-hydrogen",
                    "gemini-3.8-flash", 
                    "gemini-3.6-flash", 
                    "gemini-3.5-flash-lite", 
                    "gemini-3.1-pro-preview", 
                    "gemini-flash-latest", 
                    "gemini-flash-lite-latest"
                ], {"default": "gemini-4-hydrogen"}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.1}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01}),
                "google_search": ("BOOLEAN", {"default": False}),
                "url_context": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 69, "min": -1, "max": 2147483646, "step": 1}),
            },
            "optional": {
                "system_instruction": ("STRING", {"multiline": True, "default": ""}),
                "thinking_level": (["minimal", "low", "medium", "high", "xhigh"], {"default": "medium"}),
                "image": ("IMAGE",),
                "audio": ("AUDIO",),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("response",)
    FUNCTION = "generate"
    CATEGORY = "text/generation"

    def generate(self, prompt, model, temperature, top_p, google_search, url_context, seed, api_key,
                 system_instruction=None, thinking_level="medium", image=None, audio=None):

        key = os.environ.get(api_key.strip(), api_key.strip()) or os.environ.get("GEMINI_API_KEY")
        if not key: raise ValueError("Error: No API key provided.")
        
        client = genai.Client(api_key=key, http_options={'api_version': 'v1beta'})
        parts = [types.Part.from_text(text=prompt)]

        if image is not None:
            for i in range(image.shape[0]):
                arr = (image[i].cpu().numpy() * 255).astype(np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="PNG")
                parts.append(types.Part.from_bytes(mime_type="image/png", data=buf.getvalue()))

        if audio is not None:
            wf = audio.get("waveform") if isinstance(audio, dict) else audio[0]
            sr = audio.get("sample_rate", 44100) if isinstance(audio, dict) else audio[1]
            
            wf = wf.cpu().numpy() if isinstance(wf, torch.Tensor) else wf
            if wf.ndim > 1: wf = wf.mean(axis=0) if wf.shape[0] > 1 else wf.squeeze()
            wf_int16 = (np.clip(wf, -1, 1) * 32767).astype(np.int16)
            
            buf = io.BytesIO()
            with wave.open(buf, 'wb') as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes(wf_int16.tobytes())
            parts.append(types.Part.from_bytes(mime_type="audio/wav", data=buf.getvalue()))
        
        level = thinking_level
        model_lower = model.lower()
        if level == "minimal" and model_lower not in ("gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest"):
            print(f"{model} does not support minimal thinking - defaulting to low")
            level = "low"
        elif level == "xhigh" and model_lower not in ("gemini-4-neon", "gemini-4-hydrogen"):
            print(f"{model} does not support xhigh thinking - defaulting to high")
            level = "high"
        t_config = types.ThinkingConfig(thinking_level=level)

        tools = []
        if google_search: tools.append(types.Tool(googleSearch=types.GoogleSearch()))
        if url_context: tools.append(types.Tool(url_context=types.UrlContext()))

        config = types.GenerateContentConfig(
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            system_instruction=system_instruction.strip() if system_instruction else None,
            thinking_config=t_config,
            tools=tools if tools else None
        )
        
        response = client.models.generate_content(
            model=model,
            contents=[types.Content(role="user", parts=parts)],
            config=config
        )
        
        return (response.text,)

NODE_CLASS_MAPPINGS = {"GeminiChatNode": GeminiChatNode}
NODE_DISPLAY_NAME_MAPPINGS = {"GeminiChatNode": "Gemini Chat"}