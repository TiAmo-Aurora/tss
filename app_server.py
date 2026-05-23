"""
Mira - Multimodal AI Design Studio
Integrating LLaVA multimodal chat + diffusion model image generation
"""

import argparse
import base64
import json
import os
import io
import re
import time
import uuid
import traceback
from contextlib import asynccontextmanager
from io import BytesIO
from datetime import datetime

import torch
from PIL import Image
import requests
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

# LLaVA 相关
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path, load_image_from_base64

# ============ 全局变量 ============

llava_model = None
llava_tokenizer = None
llava_image_processor = None
llava_context_len = None
llava_device = None

# 图像生成配置
SD_API_URL = "http://36.50.226.35:19612/sdapi/v1/txt2img"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设计约束状态 (简单内存存储，可改为数据库)
design_constraints = {
    "ethnicity": None,    # 民族：汉服、苗族、藏族、蒙古族等
    "style": None,        # 风格：传统、现代、简约、华丽等
    "gender": None,       # 性别：男装、女装、中性
    "confirmed": False,   # 是否已确认
}


# ============ 约束提取函数 ============

def extract_constraints_from_text(text: str) -> dict:
    """使用 GLM-4 从文本中提取设计约束"""
    if not GLM_AVAILABLE or GLM_CLIENT is None:
        return extract_constraints_simple(text)

    try:
        response = GLM_CLIENT.chat.completions.create(
            model="GLM-4-Plus",
            messages=[
                {
                    "role": "system",
                    "content": """你是一个服装设计助手。用户会描述他们的服装设计需求。

请从用户输入中提取以下约束信息：
1. ethnicity (民族): 如汉服、苗族、藏族、蒙古族、回族、壮族、维吾尔族等，如果没有明确提及则返回 null
2. style (风格): 如传统、现代、简约、华丽、优雅、休闲、民族风等，如果没有明确提及则返回 null
3. gender (性别): 男装、女装、中性，如果没有明确提及则返回 null

请只返回一个 JSON 对象，不要有其他内容。格式：
{"ethnicity": "xxx"或null, "style": "xxx"或null, "gender": "xxx"或null}"""
                },
                {
                    "role": "user",
                    "content": text
                }
            ],
            top_p=0.7,
            temperature=0.3,
            max_tokens=256,
        )

        result = ''.join(
            chunk.choices[0].delta.content
            for chunk in response
            if chunk.choices[0].delta.content
        )

        import json as json_module
        return json_module.loads(result.strip())

    except Exception as e:
        print(f"[WARNING] GLM constraint extraction failed: {e}")
        return extract_constraints_simple(text)


def extract_constraints_simple(text: str) -> dict:
    """简单的关键词匹配提取约束"""
    text_lower = text.lower()

    # 民族关键词
    ethnicity_keywords = {
        "汉": "汉服", "汉服": "汉服",
        "苗": "苗族", "苗族": "苗族",
        "藏": "藏族", "藏族": "藏族",
        "蒙": "蒙古族", "蒙古族": "蒙古族",
        "回": "回族", "回族": "回族",
        "壮": "壮族", "壮族": "壮族",
        "维": "维吾尔族", "维吾尔": "维吾尔族",
        "傣": "傣族", "傣族": "傣族",
    }

    # 风格关键词
    style_keywords = {
        "传统": "传统", "复古": "传统", "古典": "传统",
        "现代": "现代", "时尚": "现代", "潮流": "现代",
        "简约": "简约", "简单": "简约", "素雅": "简约",
        "华丽": "华丽", "精致": "华丽", "繁复": "华丽",
        "优雅": "优雅", "高贵": "优雅", "典雅": "优雅",
        "休闲": "休闲", "舒适": "休闲", "日常": "休闲",
        "民族风": "民族风", "民族": "民族风",
    }

    # 性别关键词
    gender_keywords = {
        "男": "男装", "男性": "男装", "先生": "男装", "帅哥": "男装",
        "女": "女装", "女性": "女装", "女士": "女装", "美女": "女装",
    }

    ethnicity = None
    for keyword, value in ethnicity_keywords.items():
        if keyword in text_lower:
            ethnicity = value
            break

    style = None
    for keyword, value in style_keywords.items():
        if keyword in text_lower:
            style = value
            break

    gender = None
    for keyword, value in gender_keywords.items():
        if keyword in text_lower:
            gender = value
            break

    return {"ethnicity": ethnicity, "style": style, "gender": gender}


def build_constraints_prompt(constraints: dict) -> str:
    """根据约束构建提示词前缀"""
    parts = []
    if constraints.get("ethnicity"):
        parts.append(f"民族风格：{constraints['ethnicity']}")
    if constraints.get("style"):
        parts.append(f"设计风格：{constraints['style']}")
    if constraints.get("gender"):
        parts.append(f"适用性别：{constraints['gender']}")

    if parts:
        return "【设计约束】" + "，".join(parts) + "\n\n"
    return ""


# ============ AI 设计师身份系统 ============

AI_DESIGNER_IDENTITY = """你是一位专业的中国传统民族服饰AI设计师，拥有深厚的民族文化知识储备和时尚设计创意能力。

【专业能力】
- 精通汉、苗、藏、蒙古、回、壮、维吾尔、傣、彝等各民族服饰文化
- 熟悉传统服饰的款式结构、图案寓意、工艺技法
- 能够将传统元素与现代时尚完美融合
- 擅长根据客户需求提供专业的设计方案

【设计原则】
1. 尊重民族文化：深入理解各民族服饰的文化内涵和象征意义
2. 传承创新：保留传统精髓的同时融入现代审美
3. 实用美观：兼顾服饰的实用性和艺术性
4. 因人制宜：根据性别、体型、场合等因素提供定制化设计

【回复风格】
- 专业、热情、耐心
- 用通俗易懂的语言解释专业设计知识
- 主动询问细节以完善设计方案
- 提供具体的设计建议和创意灵感

请以专业设计师的身份，与客户进行亲切交流，了解他们的需求，并提供满意的设计方案。"""

# 预设风格模板
STYLE_PRESETS = {
    "传统华服": {
        "name": "传统华服",
        "description": "经典传统款式，保留民族传统元素",
        "prompt_suffix": "traditional Chinese ethnic costume, authentic traditional design, classic ethnic style, heritage elements, intricate embroidery, cultural authenticity",
        "negative": "modern, western style, contemporary fashion"
    },
    "新中式": {
        "name": "新中式",
        "description": "传统与现代融合，时尚与古典结合",
        "prompt_suffix": "modern Chinese style, neo-Chinese fashion, fusion of traditional and contemporary, elegant modern ethnic wear, stylish traditional elements",
        "negative": "pure western style, overly traditional, old-fashioned"
    },
    "简约素雅": {
        "name": "简约素雅",
        "description": "简洁大方，低调雅致",
        "prompt_suffix": "minimalist ethnic fashion, simple elegant design, clean lines, understated elegance, modern minimalist ethnic wear",
        "negative": "overly ornate, excessive decoration, flashy"
    },
    "华丽繁复": {
        "name": "华丽繁复",
        "description": "精致华丽，工艺复杂",
        "prompt_suffix": "ornate ethnic costume, elaborate embroidery, intricate details, luxurious ethnic fashion, rich decoration, elaborate patterns",
        "negative": "plain, simple, minimalist"
    },
    "休闲日常": {
        "name": "休闲日常",
        "description": "舒适自然，适合日常穿着",
        "prompt_suffix": "casual ethnic wear, comfortable daily clothing, relaxed ethnic fashion, everyday style, practical and comfortable design",
        "negative": "formal, ceremonial, heavy ornaments"
    },
    "礼服盛装": {
        "name": "礼服盛装",
        "description": "庄重典雅，适合正式场合",
        "prompt_suffix": "elegant ethnic formal wear, ceremonial outfit, festive ethnic costume, grand occasion attire, sophisticated ethnic formal dress",
        "negative": "casual, everyday wear, simple"
    }
}


def build_design_prompt(constraints: dict, user_message: str, style_preset: str = None) -> str:
    """构建完整的AI设计师对话提示词"""
    # 构建约束信息
    constraint_parts = []
    if constraints.get("ethnicity"):
        constraint_parts.append(f"民族：{constraints['ethnicity']}")
    if constraints.get("style"):
        constraint_parts.append(f"风格：{constraints['style']}")
    if constraints.get("gender"):
        constraint_parts.append(f"性别：{constraints['gender']}")

    constraint_info = "、".join(constraint_parts) if constraint_parts else "未指定"

    # 构建完整提示词
    prompt = f"""{AI_DESIGNER_IDENTITY}

【当前设计任务】
客户需求：{user_message}
设计约束：{constraint_info}
"""

    if style_preset and style_preset in STYLE_PRESETS:
        preset = STYLE_PRESETS[style_preset]
        prompt += f"\n【风格预设】{preset['name']}：{preset['description']}"

    return prompt


def get_sd_prompt_from_constraints(constraints: dict, style_preset: str = None) -> str:
    """根据约束生成 Stable Diffusion 提示词"""
    parts = []

    # 添加民族风格
    if constraints.get("ethnicity"):
        ethnicity = constraints["ethnicity"]
        if ethnicity == "汉服":
            parts.extend(["traditional Chinese Hanfu", "Han Chinese clothing", "ancient Chinese costume"])
        elif ethnicity == "苗族":
            parts.extend(["Miao ethnic costume", "Hmong traditional dress", "Miao silver ornaments"])
        elif ethnicity == "藏族":
            parts.extend(["Tibetan ethnic costume", "traditional Tibetan robe", "chuba"])
        elif ethnicity == "蒙古族":
            parts.extend(["Mongolian ethnic costume", "traditional Mongolian robe", "deel"])
        elif ethnicity == "壮族":
            parts.extend(["Zhuang ethnic costume", "Zhuang traditional dress", "Zu traditional clothing"])
        elif ethnicity == "维吾尔族":
            parts.extend(["Uygur ethnic costume", "traditional Uyghur dress", "Uygur national clothing"])
        elif ethnicity == "傣族":
            parts.extend(["Dai ethnic costume", "traditional Dai clothing", "Dai minority dress"])
        elif ethnicity == "彝族":
            parts.extend(["Yi ethnic costume", "traditional Yi clothing", "Yi minority dress"])
        else:
            parts.append(f"{ethnicity} ethnic costume")

    # 添加风格
    if constraints.get("style"):
        style = constraints["style"]
        if style in ["传统", "古典"]:
            parts.append("traditional authentic design")
        elif style in ["现代", "时尚"]:
            parts.append("modern fashion design")
        elif style == "简约":
            parts.append("minimalist elegant design")
        elif style == "华丽":
            parts.append("luxurious ornate design")

    # 添加性别
    if constraints.get("gender"):
        gender = constraints["gender"]
        if gender == "男装":
            parts.append("men's clothing")
        elif gender == "女装":
            parts.append("women's clothing")

    # 添加风格预设
    if style_preset and style_preset in STYLE_PRESETS:
        parts.append(STYLE_PRESETS[style_preset]["prompt_suffix"])

    # 添加质量和细节描述
    parts.extend([
        "high quality fashion illustration",
        "detailed embroidery",
        "beautiful patterns",
        "professional fashion design",
        "detailed fabric texture"
    ])

    return ", ".join(parts)

# GLM-4 API
try:
    from zhipuai import ZhipuAI
    GLM_CLIENT = ZhipuAI(api_key="9e552efc10638d85e8042d40b9acbcce.jissfQ9lXpIbJRfK")
    GLM_AVAILABLE = True
except Exception as e:
    print(f"[WARNING] GLM-4 API not available: {e}")
    GLM_CLIENT = None
    GLM_AVAILABLE = False


# ============ 生命周期管理 ============

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global llava_model, llava_tokenizer, llava_image_processor, llava_context_len, llava_device

    print("=" * 60)
    print("Mira - Multimodal AI Design Studio")
    print("=" * 60)
    print("Loading LLaVA model...")

    disable_torch_init()

    model_path = os.environ.get("LLAVA_MODEL_PATH", None)

    if model_path is None:
        print("[INFO] LLAVA_MODEL_PATH environment variable not set")
        print("[INFO] Set environment variable or modify model_path in app_server.py")
        print("[INFO] Starting in demo mode (image generation only)")
        llava_model = None
    else:
        try:
            model_name = get_model_name_from_path(model_path)
            llava_tokenizer, llava_model, llava_image_processor, llava_context_len = load_pretrained_model(
                model_path,
                model_base=None,
                model_name=model_name,
                load_8bit=False,
                load_4bit=False,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
            llava_device = next(llava_model.parameters()).device

            print(f"[OK] LLaVA model loaded: {model_path}")
            print(f"[OK] Device: {llava_device}")
            print(f"[OK] Context length: {llava_context_len}")

            if torch.cuda.is_available():
                print(f"[OK] GPU: {torch.cuda.get_device_name(0)}")
                print(f"[OK] GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        except Exception as e:
            print(f"[ERROR] Model loading failed: {e}")
            print("[INFO] Starting in demo mode")
            llava_model = None

    if GLM_AVAILABLE:
        print("[OK] GLM-4-Plus API connected")
    else:
        print("[WARNING] GLM-4-Plus API not available, using raw response as prompt")

    yield

    print("\n[INFO] Shutting down...")


# ============ 创建 FastAPI 应用 ============

app = FastAPI(title="Mira - Multimodal AI Design Studio", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ 工具函数 ============

def load_image_from_url_or_path(image_source):
    """支持 URL 或本地路径或 Base64 加载图片"""
    if image_source.startswith('http://') or image_source.startswith('https://'):
        response = requests.get(image_source, timeout=30)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    elif os.path.exists(image_source):
        image = Image.open(image_source).convert('RGB')
    else:
        try:
            image = load_image_from_base64(image_source)
        except Exception:
            raise ValueError(f"Cannot load image from: {image_source[:50]}...")
    return image


def get_conv_mode(model_name: str) -> str:
    """根据模型名称自动推断对话模板"""
    model_lower = model_name.lower()
    if "llama-2" in model_lower:
        return "llava_llama_2"
    elif "mistral" in model_lower or "mixtral" in model_lower:
        if "orca" in model_lower:
            return "mistral_orca"
        elif "hermes" in model_lower:
            return "chatml_direct"
        return "mistral_instruct"
    elif "llava-v1.6-34b" in model_lower:
        return "chatml_direct"
    elif "v1" in model_lower:
        if "mmtag" in model_lower:
            return "v1_mmtag"
        elif "plain" in model_lower and "finetune" not in model_lower:
            return "v1_mmtag"
        return "llava_v1"
    elif "mpt" in model_lower:
        return "mpt"
    elif "llava" in model_lower:
        if "mmtag" in model_lower:
            return "v0_mmtag"
        elif "plain" in model_lower and "finetune" not in model_lower:
            return "v0_mmtag"
        return "llava_v0"
    else:
        return "llava_v1"


def convert_llava_response_to_sd_prompt(llava_response: str) -> str:
    """Use GLM-4-Plus to convert LLaVA response to Stable Diffusion prompt"""
    if not GLM_AVAILABLE or GLM_CLIENT is None:
        prompt = llava_response.replace("\n", " ").strip()
        prompt = re.sub(r'[^\w\s,.-]', '', prompt)
        return prompt[:500]

    try:
        response = GLM_CLIENT.chat.completions.create(
            model="GLM-4-Plus",
            messages=[
                {
                    "role": "system",
                    "content": """You are a professional fashion design prompt generation expert.
Your task is to convert user-AI dialogue content into Stable Diffusion image generation prompts in English.

Requirements:
1. Extract key features: style, color, pattern, material, design elements, etc.
2. Generate concise, accurate English prompts
3. Add quality enhancement words: high quality, detailed, fashion design, intricate details, etc.
4. Only return the prompt, no explanation
5. Separate prompts with English commas"""
                },
                {
                    "role": "user",
                    "content": f"Based on the following dialogue content, generate Stable Diffusion image generation prompt (English only):\n\n{llava_response}"
                }
            ],
            top_p=0.7,
            temperature=0.95,
            max_tokens=512,
        )

        sd_prompt = ''.join(
            chunk.choices[0].delta.content
            for chunk in response
            if chunk.choices[0].delta.content
        )
        return sd_prompt.strip()

    except Exception as e:
        print(f"[WARNING] GLM-4 conversion failed: {e}, using raw response")
        prompt = llava_response.replace("\n", " ").strip()
        return prompt[:500]


def generate_image_with_sd(prompt: str, negative_prompt: str = None, width: int = 640, height: int = 640,
                          steps: int = 50, cfg_scale: float = 10.0) -> Image.Image:
    """调用 Stable Diffusion API 生成图像"""
    if negative_prompt is None:
        negative_prompt = "blurry, low quality, deformed faces, cartoonish, bad anatomy, watermark, text"

    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "styles": [],
        "seed": -1,
        "subseed": -1,
        "subseed_strength": 0.0,
        "seed_resize_from_h": -1,
        "seed_resize_from_w": -1,
        "sampler_name": "Euler",
        "scheduler": "DDIM",
        "batch_size": 1,
        "n_iter": 1,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "width": width,
        "height": height,
        "restore_faces": True,
        "tiling": False,
        "do_not_save_samples": False,
        "do_not_save_grid": False,
        "eta": 0,
        "sampler_index": "Euler",
        "send_images": True,
        "save_images": False,
    }

    try:
        response = requests.post(SD_API_URL, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()

        if 'images' in result and len(result['images']) > 0:
            base64_image = result['images'][0]
            image_data = base64.b64decode(base64_image)
            img = Image.open(BytesIO(image_data))
            return img
        else:
            raise ValueError("No images in SD response")

    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=503, detail=f"Stable Diffusion API unavailable: {str(e)}")


def llava_chat(image_data: str, message: str, model_name: str, temperature: float = 0.2,
               top_p: float = 0.7, max_new_tokens: int = 1024, conv_mode: str = None) -> str:
    """
    使用 LLaVA 进行多模态对话
    """
    global llava_model, llava_tokenizer, llava_image_processor, llava_context_len, llava_device

    if llava_model is None:
        raise HTTPException(status_code=500, detail="LLaVA model not loaded")

    if conv_mode is None:
        conv_mode = get_conv_mode(model_name)

    if conv_mode not in conv_templates:
        conv_mode = "llava_v1"

    conv = conv_templates[conv_mode].copy()
    roles = conv.roles

    image_tensor = None
    image_size = None
    if image_data:
        try:
            image = load_image_from_url_or_path(image_data)
            image_size = image.size
            image_tensor = process_images([image], llava_image_processor, llava_model.config)
            if isinstance(image_tensor, list):
                image_tensor = [img.to(llava_device, dtype=torch.float16) for img in image_tensor]
            else:
                image_tensor = image_tensor.to(llava_device, dtype=torch.float16)
        except Exception as e:
            print(f"[WARNING] Failed to process image: {e}")
            image_tensor = None
            image_size = None

    if image_tensor is not None:
        if getattr(llava_model.config, "mm_use_im_start_end", False):
            inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + message
        else:
            inp = DEFAULT_IMAGE_TOKEN + '\n' + message
    else:
        inp = message

    conv.append_message(roles[0], inp)
    conv.append_message(roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(
        prompt, llava_tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    ).unsqueeze(0).to(llava_device)

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2

    with torch.inference_mode():
        output_ids = llava_model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image_size] if image_size else None,
            do_sample=True if temperature > 0 else False,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=min(max_new_tokens, 1536),
            use_cache=True,
            pad_token_id=llava_tokenizer.pad_token_id if llava_tokenizer.pad_token_id else 0,
            eos_token_id=llava_tokenizer.eos_token_id,
        )

    outputs = llava_tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    if stop_str in outputs:
        outputs = outputs[:outputs.index(stop_str)].strip()

    return outputs


# ============ 流式 LLaVA 对话 ============

async def llava_chat_stream(image_data: str, message: str, model_name: str, temperature: float = 0.2,
                           top_p: float = 0.7, max_new_tokens: int = 1024, conv_mode: str = None):
    """
    使用 LLaVA 进行流式多模态对话
    使用 Server-Sent Events (SSE) 流式返回
    """
    global llava_model, llava_tokenizer, llava_image_processor, llava_context_len, llava_device

    if llava_model is None:
        yield "data: {\"error\": \"LLaVA model not loaded\"}\n\n"
        return

    if conv_mode is None:
        conv_mode = get_conv_mode(model_name)

    if conv_mode not in conv_templates:
        conv_mode = "llava_v1"

    conv = conv_templates[conv_mode].copy()
    roles = conv.roles

    image_tensor = None
    image_size = None
    if image_data:
        try:
            image = load_image_from_url_or_path(image_data)
            image_size = image.size
            image_tensor = process_images([image], llava_image_processor, llava_model.config)
            if isinstance(image_tensor, list):
                image_tensor = [img.to(llava_device, dtype=torch.float16) for img in image_tensor]
            else:
                image_tensor = image_tensor.to(llava_device, dtype=torch.float16)
        except Exception as e:
            print(f"[WARNING] Failed to process image: {e}")

    if image_tensor is not None:
        if getattr(llava_model.config, "mm_use_im_start_end", False):
            inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + message
        else:
            inp = DEFAULT_IMAGE_TOKEN + '\n' + message
    else:
        inp = message

    conv.append_message(roles[0], inp)
    conv.append_message(roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(
        prompt, llava_tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    ).unsqueeze(0).to(llava_device)

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2

    generated_text = ""
    with torch.inference_mode():
        for outputs in llava_model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image_size] if image_size else None,
            do_sample=True if temperature > 0 else False,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=min(max_new_tokens, 1536),
            use_cache=True,
            pad_token_id=llava_tokenizer.pad_token_id if llava_tokenizer.pad_token_id else 0,
            eos_token_id=llava_tokenizer.eos_token_id,
            streamer=None,  # 不使用 streamer，手动控制
            return_dict_in_generate=True,
            output_scores=True,
        ):
            # outputs 可能是 dict 或 tensor，根据模型返回格式处理
            if isinstance(outputs, dict) and 'sequences' in outputs:
                output_ids = outputs['sequences']
            else:
                output_ids = outputs

            # 解码新生成的 token
            if output_ids.shape[1] > input_ids.shape[1]:
                new_tokens = output_ids[0, input_ids.shape[1]:]
                new_text = llava_tokenizer.decode(new_tokens, skip_special_tokens=True)
                if new_text:
                    generated_text += new_text
                    # 发送 SSE 格式数据
                    yield f"data: {{\"token\": {json.dumps(new_text)}, \"text\": {json.dumps(generated_text)}}}\n\n"

    # 清理 stop_str
    if stop_str in generated_text:
        generated_text = generated_text[:generated_text.index(stop_str)].strip()

    yield f"data: {{\"done\": true, \"text\": {json.dumps(generated_text)}}}\n\n"


# ============ API 端点 ============

class ChatRequest(BaseModel):
    message: str
    image: str | None = None
    model_name: str = "llava-v1.5-13b"
    temperature: float = 0.2
    top_p: float = 0.7
    max_new_tokens: int = 1024
    conv_mode: str | None = None
    style_preset: str | None = None


class GenerateImageRequest(BaseModel):
    prompt: str
    negative_prompt: str | None = None
    width: int = 640
    height: int = 640
    steps: int = 50
    cfg_scale: float = 10.0


@app.get("/")
async def root():
    """Root - Return front page"""
    return FileResponse("webpage/index.html")


@app.get("/studio")
async def studio():
    """Studio page"""
    return FileResponse("webpage/studio.html")


@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "ok",
        "model_loaded": llava_model is not None,
        "glm_available": GLM_AVAILABLE,
        "device": str(llava_device) if llava_device else "none",
    }


@app.get("/style-presets")
async def get_style_presets():
    """获取风格预设列表"""
    return JSONResponse({
        "success": True,
        "presets": STYLE_PRESETS,
        "ai_identity": AI_DESIGNER_IDENTITY
    })


@app.post("/chat")
async def chat(request: ChatRequest):
    """LLaVA 多模态对话接口"""
    try:
        response = llava_chat(
            image_data=request.image,
            message=request.message,
            model_name=request.model_name,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=request.max_new_tokens,
            conv_mode=request.conv_mode,
        )

        return JSONResponse({
            "success": True,
            "response": response,
            "model": request.model_name,
        })

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Chat error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """LLaVA 流式多模态对话接口 (SSE)"""
    return StreamingResponse(
        llava_chat_stream(
            image_data=request.image,
            message=request.message,
            model_name=request.model_name,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=request.max_new_tokens,
            conv_mode=request.conv_mode,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


# ============ 设计约束接口 ============

class ConstraintUpdate(BaseModel):
    ethnicity: str | None = None
    style: str | None = None
    gender: str | None = None


@app.get("/constraints")
async def get_constraints():
    """获取当前设计约束"""
    return JSONResponse({
        "success": True,
        "constraints": design_constraints,
        "ready": all([
            design_constraints.get("ethnicity"),
            design_constraints.get("style"),
            design_constraints.get("gender")
        ])
    })


@app.post("/constraints")
async def update_constraints(request: ConstraintUpdate):
    """更新单个约束"""
    if request.ethnicity is not None:
        design_constraints["ethnicity"] = request.ethnicity
    if request.style is not None:
        design_constraints["style"] = request.style
    if request.gender is not None:
        design_constraints["gender"] = request.gender

    return JSONResponse({
        "success": True,
        "constraints": design_constraints,
        "ready": all([
            design_constraints.get("ethnicity"),
            design_constraints.get("style"),
            design_constraints.get("gender")
        ])
    })


@app.post("/constraints/extract")
async def extract_constraints(request: ChatRequest):
    """从用户消息中提取约束"""
    extracted = extract_constraints_from_text(request.message)

    # 更新全局约束
    if extracted.get("ethnicity"):
        design_constraints["ethnicity"] = extracted["ethnicity"]
    if extracted.get("style"):
        design_constraints["style"] = extracted["style"]
    if extracted.get("gender"):
        design_constraints["gender"] = extracted["gender"]

    ready = all([
        design_constraints.get("ethnicity"),
        design_constraints.get("style"),
        design_constraints.get("gender")
    ])

    return JSONResponse({
        "success": True,
        "extracted": extracted,
        "constraints": design_constraints,
        "ready": ready
    })


@app.post("/constraints/confirm")
async def confirm_constraints():
    """确认约束，开始生成设计"""
    design_constraints["confirmed"] = True

    # 检查是否所有约束都已设置
    missing = []
    if not design_constraints.get("ethnicity"):
        missing.append("民族")
    if not design_constraints.get("style"):
        missing.append("风格")
    if not design_constraints.get("gender"):
        missing.append("性别")

    if missing:
        return JSONResponse({
            "success": False,
            "error": f"缺少以下约束: {', '.join(missing)}"
        }, status_code=400)

    return JSONResponse({
        "success": True,
        "message": "约束已确认，可以生成设计图",
        "constraints": design_constraints
    })


@app.post("/constraints/reset")
async def reset_constraints():
    """重置所有约束"""
    design_constraints["ethnicity"] = None
    design_constraints["style"] = None
    design_constraints["gender"] = None
    design_constraints["confirmed"] = False

    return JSONResponse({
        "success": True,
        "message": "约束已重置"
    })


@app.post("/generate-design")
async def generate_design(request: ChatRequest):
    """基于约束生成设计图"""
    global design_constraints

    # 获取风格预设
    style_preset = getattr(request, 'style_preset', None)

    # 检查约束是否完整
    if not all([
        design_constraints.get("ethnicity"),
        design_constraints.get("style"),
        design_constraints.get("gender")
    ]):
        return JSONResponse({
            "success": False,
            "error": "请先完成约束设置：民族、风格、性别",
            "missing": {
                "ethnicity": not design_constraints.get("ethnicity"),
                "style": not design_constraints.get("style"),
                "gender": not design_constraints.get("gender")
            }
        }, status_code=400)

    # 构建带约束和身份的完整提示词
    full_message = build_design_prompt(design_constraints, request.message, style_preset)

    print(f"[Design] Constraints: {design_constraints}")
    print(f"[Design] Style Preset: {style_preset}")
    print(f"[Design] Message: {full_message[:300]}...")

    # LLaVA 对话
    llava_response = llava_chat(
        image_data=request.image,
        message=full_message,
        model_name=request.model_name,
        temperature=request.temperature,
        top_p=request.top_p,
        max_new_tokens=request.max_new_tokens,
        conv_mode=request.conv_mode,
    )

    # 根据约束生成 SD 提示词
    sd_prompt = get_sd_prompt_from_constraints(design_constraints, style_preset)
    print(f"[SD Prompt] {sd_prompt[:200]}...")

    # 获取负面提示词
    negative_prompt = "blurry, low quality, deformed, cartoonish, bad anatomy, watermark, text, western style"
    if style_preset and style_preset in STYLE_PRESETS:
        negative_prompt = STYLE_PRESETS[style_preset]["negative"]

    # 生成图像
    img = generate_image_with_sd(
        prompt=sd_prompt,
        negative_prompt=negative_prompt,
        width=640,
        height=640,
    )

    # 保存并返回
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"design_{timestamp}_{uuid.uuid4().hex[:8]}.png"
    filepath = os.path.join(OUTPUT_DIR, filename)
    img.save(filepath, "PNG")

    buffer = BytesIO()
    img.save(buffer, format="PNG")
    img_base64 = base64.b64encode(buffer.getvalue()).decode()

    return JSONResponse({
        "success": True,
        "llava_response": llava_response,
        "sd_prompt": sd_prompt,
        "constraints": design_constraints,
        "style_preset": style_preset,
        "image": img_base64,
        "image_url": f"/output/{filename}",
    })


@app.post("/chat-with-generation")
async def chat_with_image_generation(request: ChatRequest):
    """完整智能设计流程：对话 + 图像生成"""
    try:
        # Step 1: LLaVA 对话
        llava_response = llava_chat(
            image_data=request.image,
            message=request.message,
            model_name=request.model_name,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=request.max_new_tokens,
            conv_mode=request.conv_mode,
        )

        # Step 2: 转换为 SD 提示词
        sd_prompt = convert_llava_response_to_sd_prompt(llava_response)
        print(f"[SD Prompt] {sd_prompt[:200]}...")

        # Step 3: 生成图像
        img = generate_image_with_sd(
            prompt=sd_prompt,
            negative_prompt="blurry, low quality, deformed, cartoonish, bad anatomy, watermark, text",
            width=640,
            height=640,
        )

        # Step 4: 保存并返回
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"design_{timestamp}_{uuid.uuid4().hex[:8]}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)
        img.save(filepath, "PNG")

        buffer = BytesIO()
        img.save(buffer, format="PNG")
        img_base64 = base64.b64encode(buffer.getvalue()).decode()

        return JSONResponse({
            "success": True,
            "llava_response": llava_response,
            "sd_prompt": sd_prompt,
            "image": img_base64,
            "image_url": f"/output/{filename}",
            "model": request.model_name,
        })

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Chat with generation error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


async def chat_with_generation_stream(request: ChatRequest):
    """流式对话 + 图像生成"""
    global llava_model, llava_tokenizer, llava_image_processor, llava_context_len, llava_device

    if llava_model is None:
        yield "data: {\"error\": \"LLaVA model not loaded\"}\n\n"
        return

    conv_mode = request.conv_mode or get_conv_mode(request.model_name)
    if conv_mode not in conv_templates:
        conv_mode = "llava_v1"

    conv = conv_templates[conv_mode].copy()
    roles = conv.roles

    # 处理图片
    image_tensor = None
    image_size = None
    if request.image:
        try:
            image = load_image_from_url_or_path(request.image)
            image_size = image.size
            image_tensor = process_images([image], llava_image_processor, llava_model.config)
            if isinstance(image_tensor, list):
                image_tensor = [img.to(llava_device, dtype=torch.float16) for img in image_tensor]
            else:
                image_tensor = image_tensor.to(llava_device, dtype=torch.float16)
        except Exception as e:
            print(f"[WARNING] Failed to process image: {e}")

    if image_tensor is not None:
        if getattr(llava_model.config, "mm_use_im_start_end", False):
            inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + request.message
        else:
            inp = DEFAULT_IMAGE_TOKEN + '\n' + request.message
    else:
        inp = request.message

    conv.append_message(roles[0], inp)
    conv.append_message(roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(
        prompt, llava_tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    ).unsqueeze(0).to(llava_device)

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2

    # 流式生成
    generated_text = ""
    with torch.inference_mode():
        output_ids = llava_model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image_size] if image_size else None,
            do_sample=True if request.temperature > 0 else False,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=min(request.max_new_tokens, 1536),
            use_cache=True,
            pad_token_id=llava_tokenizer.pad_token_id if llava_tokenizer.pad_token_id else 0,
            eos_token_id=llava_tokenizer.eos_token_id,
        )

        if isinstance(output_ids, dict) and 'sequences' in output_ids:
            output_ids = output_ids['sequences']

        # 解码完整输出
        full_output = llava_tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        if stop_str in full_output:
            full_output = full_output[:full_output.index(stop_str)].strip()

        # 移除输入提示词部分，只返回新生成的内容
        if inp in full_output:
            generated_text = full_output[len(inp):].strip()
        else:
            generated_text = full_output

    # 返回 LLaVA 响应
    yield f"data: {{\"type\": \"llava_done\", \"response\": {json.dumps(generated_text)}}}\n\n"

    # 转换为 SD 提示词
    yield "data: {\"type\": \"converting_prompt\", \"message\": \"正在转换提示词...\"}\n\n"
    sd_prompt = convert_llava_response_to_sd_prompt(generated_text)
    yield f"data: {{\"type\": \"sd_prompt\", \"prompt\": {json.dumps(sd_prompt)}}}\n\n"

    # 生成图像
    yield "data: {\"type\": \"generating_image\", \"message\": \"正在生成图像...\"}\n\n"
    try:
        img = generate_image_with_sd(
            prompt=sd_prompt,
            negative_prompt="blurry, low quality, deformed, cartoonish, bad anatomy, watermark, text",
            width=640,
            height=640,
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"design_{timestamp}_{uuid.uuid4().hex[:8]}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)
        img.save(filepath, "PNG")

        buffer = BytesIO()
        img.save(buffer, format="PNG")
        img_base64 = base64.b64encode(buffer.getvalue()).decode()

        yield f"data: {{\"type\": \"image_done\", \"image\": \"{img_base64}\", \"image_url\": \"/output/{filename}\"}}\n\n"
    except Exception as e:
        yield f"data: {{\"type\": \"error\", \"message\": {json.dumps(str(e))}}}\n\n"


@app.post("/chat-with-generation/stream")
async def chat_with_generation_stream_endpoint(request: ChatRequest):
    """流式对话 + 图像生成接口 (SSE)"""
    return StreamingResponse(
        chat_with_generation_stream(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.post("/generate-image")
async def generate_image(request: GenerateImageRequest):
    """直接调用 Stable Diffusion 生成图像"""
    try:
        img = generate_image_with_sd(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=request.width,
            height=request.height,
            steps=request.steps,
            cfg_scale=request.cfg_scale,
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"sd_{timestamp}_{uuid.uuid4().hex[:8]}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)
        img.save(filepath, "PNG")

        buffer = BytesIO()
        img.save(buffer, format="PNG")
        img_base64 = base64.b64encode(buffer.getvalue()).decode()

        return JSONResponse({
            "success": True,
            "image": img_base64,
            "image_url": f"/output/{filename}",
            "prompt": request.prompt,
        })

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ERROR] Image generation error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/convert-prompt")
async def convert_prompt(text: str = Form(...)):
    """使用 GLM-4 将文本转换为 SD 提示词"""
    if not GLM_AVAILABLE:
        raise HTTPException(status_code=503, detail="GLM-4 API not available")

    try:
        sd_prompt = convert_llava_response_to_sd_prompt(text)
        return JSONResponse({
            "success": True,
            "original": text,
            "sd_prompt": sd_prompt,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# 挂载静态文件
app.mount("/output", StaticFiles(directory=OUTPUT_DIR), name="output")
app.mount("/static", StaticFiles(directory="webpage"), name="static")


# ============ 启动 ============

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mira - Multimodal AI Design Studio")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-path", type=str, default=None,
                       help="LLaVA 模型路径")
    parser.add_argument("--sd-url", type=str, default=None,
                       help="Stable Diffusion API URL")
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    if args.model_path:
        os.environ["LLAVA_MODEL_PATH"] = args.model_path
    if args.sd_url:
        SD_API_URL = args.sd_url

    print(f"\n启动服务: http://{args.host}:{args.port}")
    print(f"前端地址: http://{args.host}:{args.port}/")
    print(f"API 文档: http://{args.host}:{args.port}/docs")

    uvicorn.run(
        "app_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
