import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.merge_peft_adapter import _maybe_remap_causal_lora_for_vlm, _overwrite_tokenizer_files_from_base
from training.template import get_conv_template
from training.tool_utils import (
    FunctionCall,
    freeze_cpu_ngram_embeddings,
    get_qwen4_bnb_skip_modules,
    get_tool_utils,
    resolve_model_device_map,
    to_peft_device_map,
)


def test_qwen4_templates_registered():
    q4 = get_conv_template("qwen4")
    q4_nt = get_conv_template("qwen4_nothink")

    assert q4.stop_str == "<|im_end|>"
    assert q4.get_prompt([["你好", ""]]) == (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\n"
        "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>"
    )
    assert q4_nt.get_prompt([["你好", ""]]) == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\n"
        "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def test_qwen4_tool_utils_roundtrip():
    tu = get_tool_utils("qwen4")
    tools = [
        {
            "name": "get_weather",
            "description": "Query weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        }
    ]
    tool_sys = tu.tool_formatter(tools)
    assert "<tools>" in tool_sys
    assert "<function=function_name>" in tool_sys

    formatted = tu.function_formatter(
        [FunctionCall("get_weather", json.dumps({"city": "Beijing", "days": 3}, ensure_ascii=False))]
    )
    assert "<tool_call>\n<function=get_weather>" in formatted
    assert "<parameter=city>\nBeijing\n</parameter>" in formatted
    assert "<parameter=days>\n3\n</parameter>" in formatted

    extracted = tu.tool_extractor(formatted)
    assert isinstance(extracted, list)
    assert len(extracted) == 1
    assert extracted[0].name == "get_weather"
    assert json.loads(extracted[0].arguments) == {"city": "Beijing", "days": 3}


def test_merge_peft_adapter_copies_qwen4_files_and_remaps_causal_lora(tmp_path):
    base_dir = tmp_path / "base"
    out_dir = tmp_path / "merged"
    lora_dir = tmp_path / "lora"
    compat_dir = base_dir / "tokenizer-compat"
    compat_dir.mkdir(parents=True)
    out_dir.mkdir()
    lora_dir.mkdir()

    (base_dir / "tokenization_qwen4.py").write_text("# qwen4 tok", encoding="utf-8")
    (base_dir / "encoding_qwen4.py").write_text("# qwen4 enc", encoding="utf-8")
    (base_dir / "processor_config.json").write_text("{}", encoding="utf-8")
    (base_dir / "tiktoken.model").write_bytes(b"tiktoken")
    (compat_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    _overwrite_tokenizer_files_from_base(str(base_dir), str(out_dir))
    assert (out_dir / "tokenization_qwen4.py").is_file()
    assert (out_dir / "encoding_qwen4.py").is_file()
    assert (out_dir / "processor_config.json").is_file()
    assert (out_dir / "tiktoken.model").is_file()
    assert (out_dir / "tokenizer-compat" / "tokenizer.json").is_file()

    (lora_dir / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(2, 4),
            "base_model.model.lm_head.weight": torch.zeros(4, 4),
        },
        str(lora_dir / "adapter_model.safetensors"),
    )
    remapped_dir = tmp_path / "remapped"
    result_dir = _maybe_remap_causal_lora_for_vlm(str(lora_dir), str(remapped_dir))
    assert result_dir == str(remapped_dir)
    remapped = load_file(str(remapped_dir / "adapter_model.safetensors"))
    assert "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight" in remapped
    assert "base_model.model.lm_head.weight" in remapped


def test_resolve_model_device_map_and_peft_prefix():
    non_qwen4_cfg = SimpleNamespace(model_type="qwen3_5")
    assert resolve_model_device_map(non_qwen4_cfg, "auto") == "auto"
    assert get_qwen4_bnb_skip_modules(non_qwen4_cfg) is None
    assert get_qwen4_bnb_skip_modules(SimpleNamespace(model_type="qwen4_moe")) == [
        "index_qk_proj",
        "in_proj_a",
        "in_proj_b",
        "shared_expert_gate",
        "lm_head",
    ]
    assert to_peft_device_map("auto") == "auto"
    assert to_peft_device_map({"model.embed_tokens": 0, "lm_head": 0}) == {
        "base_model.model.model.embed_tokens": 0,
        "base_model.model.lm_head": 0,
    }


def test_freeze_cpu_ngram_embeddings(monkeypatch):
    dummy = torch.nn.Module()
    ple = torch.nn.Module()
    ple_emb = torch.nn.Module()
    ple_emb.ngram_embedding = torch.nn.Embedding(4, 4)
    ple.ple_embedding = ple_emb
    dummy.ple = ple
    assert dummy.ple.ple_embedding.ngram_embedding.weight.requires_grad is True
    freeze_cpu_ngram_embeddings(dummy)
    assert dummy.ple.ple_embedding.ngram_embedding.weight.requires_grad is False

    monkeypatch.setenv("NGRAM_EMBEDDING_CPU_OFFLOAD", "0")
    assert resolve_model_device_map(SimpleNamespace(model_type="qwen4_moe"), "auto") == "auto"
