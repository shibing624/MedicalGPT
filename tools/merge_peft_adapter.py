# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description:

Usage:
python merge_peft_adapter.py \
    --base_model path/to/llama/model \
    --tokenizer_path path/to/llama/tokenizer \
    --lora_model path/to/lora/model \
    --output_dir path/to/output/dir
"""

import argparse
import glob
import os
import shutil
import sys
import tempfile

import torch
from peft import PeftModel, PeftConfig, load_peft_weights
from safetensors.torch import save_file
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSequenceClassification,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.tool_utils import resolve_model_device_map, to_peft_device_map

os.environ.setdefault("USE_HUB_KERNELS", "0")


def _overwrite_tokenizer_files_from_base(base_dir: str, output_dir: str):
    """从 base model 目录复制 tokenizer 相关文件到 output_dir，覆盖 save_pretrained 的输出。

    transformers 的 save_pretrained 可能丢失关键字段（如 chat_template、
    added_tokens_decoder、preprocessor_config 等），直接从原始目录覆盖更可靠。
    """
    # 需要从 base model 复制的文件（如果存在的话）
    files_to_copy = [
        'tokenizer_config.json',
        'tokenizer.json',
        'chat_template.jinja',
        'preprocessor_config.json',
        'video_preprocessor_config.json',
        'special_tokens_map.json',
        'vocab.json',
        'merges.txt',
        'configuration.json',
        'generation_config.json',
        'processor_config.json',
    ]
    # 也复制 tokenizer.model 等二进制文件和自定义 tokenizer/processor Python 文件
    for pattern in ['tokenizer.model', 'tokenizer.model.*', 'tiktoken.model', '*.tiktoken', '*.py']:
        for f in glob.glob(os.path.join(base_dir, pattern)):
            files_to_copy.append(os.path.basename(f))

    copied = []
    for fname in files_to_copy:
        src = os.path.join(base_dir, fname)
        dst = os.path.join(output_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, dst)
            copied.append(fname)
    compat_src = os.path.join(base_dir, 'tokenizer-compat')
    compat_dst = os.path.join(output_dir, 'tokenizer-compat')
    if os.path.isdir(compat_src):
        shutil.copytree(compat_src, compat_dst, dirs_exist_ok=True)
        copied.append('tokenizer-compat/')
    if copied:
        print(f"Copied tokenizer/config files from {base_dir}: {copied}")


def _maybe_remap_causal_lora_for_vlm(lora_model_path: str, tmp_dir: str) -> str:
    """如果 LoRA 是在 AutoModelForCausalLM 下训练的（key 为 base_model.model.model.layers...），
    而合并底模加载的是 AutoModelForImageTextToText（key 为 base_model.model.model.language_model.layers...），
    则将 adapter 权重 key 重映射后写入 tmp_dir，避免静默漏合并。
    """
    weights = load_peft_weights(lora_model_path)
    needs_remap = any(
        k.startswith("base_model.model.model.")
        and not k.startswith("base_model.model.model.language_model.")
        and not k.startswith("base_model.model.model.visual.")
        for k in weights
    )
    if not needs_remap:
        return lora_model_path

    remapped = {}
    for k, v in weights.items():
        if (
            k.startswith("base_model.model.model.")
            and not k.startswith("base_model.model.model.language_model.")
            and not k.startswith("base_model.model.model.visual.")
        ):
            new_k = "base_model.model.model.language_model." + k[len("base_model.model.model."):]
            remapped[new_k] = v
        else:
            remapped[k] = v

    os.makedirs(tmp_dir, exist_ok=True)
    cfg_src = os.path.join(lora_model_path, "adapter_config.json")
    if os.path.isfile(cfg_src):
        shutil.copy2(cfg_src, os.path.join(tmp_dir, "adapter_config.json"))
    save_file(remapped, os.path.join(tmp_dir, "adapter_model.safetensors"))
    print("Remapped CausalLM LoRA keys to ImageTextToText language_model hierarchy.")
    return tmp_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_model', default=None, required=True, type=str,
                        help="Base model name or path")
    parser.add_argument('--tokenizer_path', default=None, type=str,
                        help="Please specify tokenization path.")
    parser.add_argument('--lora_model', default=None, required=True, type=str,
                        help="Please specify LoRA model to be merged.")
    parser.add_argument('--resize_emb', action='store_true', help='Whether to resize model token embeddings')
    parser.add_argument('--output_dir', default='./merged', type=str)
    parser.add_argument('--hf_hub_model_id', default='', type=str)
    parser.add_argument('--hf_hub_token', default=None, type=str)
    args = parser.parse_args()
    print(args)

    base_model_path = args.base_model
    lora_model_path = args.lora_model
    output_dir = args.output_dir
    print(f"Base model: {base_model_path}")
    print(f"LoRA model: {lora_model_path}")
    peft_config = PeftConfig.from_pretrained(lora_model_path)
    is_conditional = False
    resolved_device_map = "auto"

    if peft_config.task_type == "SEQ_CLS":
        print("Loading LoRA for sequence classification model")
        base_model = AutoModelForSequenceClassification.from_pretrained(
            base_model_path,
            num_labels=1,
            load_in_8bit=False,
            torch_dtype=torch.float32,
            trust_remote_code=True,
            device_map="auto",
        )
    else:
        # 自动判断模型架构：如果是多模态模型（如 Qwen2_5_VLForConditionalGeneration），
        # 用 AutoModelForImageTextToText 加载以保留原始 config 结构；
        # 否则用 AutoModelForCausalLM
        base_cfg = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
        archs = getattr(base_cfg, 'architectures', []) or []
        is_conditional = any('ConditionalGeneration' in a for a in archs)
        if is_conditional:
            print(f"Loading LoRA for conditional generation model (archs={archs})")
            resolved_device_map = resolve_model_device_map(
                base_cfg, "auto", AutoModelForImageTextToText, trust_remote_code=True
            )
            base_model = AutoModelForImageTextToText.from_pretrained(
                base_model_path,
                torch_dtype='auto',
                trust_remote_code=True,
                device_map=resolved_device_map,
            )
        else:
            print(f"Loading LoRA for causal language model (archs={archs})")
            resolved_device_map = resolve_model_device_map(
                base_cfg, "auto", AutoModelForCausalLM, trust_remote_code=True
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_path,
                torch_dtype='auto',
                trust_remote_code=True,
                device_map=resolved_device_map,
            )
    if args.tokenizer_path:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if args.resize_emb:
        base_model_token_size = base_model.get_input_embeddings().weight.size(0)
        if base_model_token_size != len(tokenizer):
            base_model.resize_token_embeddings(len(tokenizer))
            print(f"Resize vocabulary size {base_model_token_size} to {len(tokenizer)}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        effective_lora_path = (
            _maybe_remap_causal_lora_for_vlm(lora_model_path, tmp_dir)
            if is_conditional
            else lora_model_path
        )
        new_model = PeftModel.from_pretrained(
            base_model,
            effective_lora_path,
            device_map=to_peft_device_map(resolved_device_map),
            torch_dtype='auto',
        )
        new_model.eval()
        print(f"Merging with merge_and_unload...")
        base_model = new_model.merge_and_unload()

    print("Saving to Hugging Face format...")
    tokenizer.save_pretrained(output_dir)
    base_model.save_pretrained(output_dir, max_shard_size='10GB')

    # 从 base model 目录补全 tokenizer 相关文件，避免 save_pretrained 丢失关键字段
    # （如 chat_template、added_tokens_decoder、preprocessor_config.json 等）
    tokenizer_src = args.tokenizer_path or base_model_path
    _overwrite_tokenizer_files_from_base(tokenizer_src, output_dir)

    print(f"Done! model saved to {output_dir}")
    if args.hf_hub_model_id:
        print(f"Pushing to Hugging Face Hub...")
        base_model.push_to_hub(
            args.hf_hub_model_id,
            token=args.hf_hub_token,
            max_shard_size="10GB",
        )
        tokenizer.push_to_hub(
            args.hf_hub_model_id,
            token=args.hf_hub_token,
        )
        print(f"Done! model pushed to Hugging Face Hub: {args.hf_hub_model_id}")


if __name__ == '__main__':
    main()
