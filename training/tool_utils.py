# -*- coding: utf-8 -*-
"""
@author:XuMing(xuming624@qq.com)
@description: 
"""

import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, NamedTuple, Tuple, Union

from datasets import DatasetDict, concatenate_datasets, load_dataset


class FunctionCall(NamedTuple):
    name: str
    arguments: str


DEFAULT_TOOL_PROMPT = (
    "You have access to the following tools:\n{tool_text}"
    "Use the following format if using a tool:\n"
    "```\n"
    "Action: tool name (one of [{tool_names}])\n"
    "Action Input: the input to the tool, in a JSON format representing the kwargs "
    """(e.g. ```{{"input": "hello world", "num_beams": 5}}```)\n"""
    "```\n"
)

GLM4_TOOL_PROMPT = (
    "你是一个名为 ChatGLM 的人工智能助手。你是基于智谱AI训练的语言模型 GLM-4 模型开发的，"
    "你的任务是针对用户的问题和要求提供适当的答复和支持。# 可用工具{tool_text}"
)

LLAMA3_TOOL_PROMPT = (
    "Cutting Knowledge Date: December 2023\nToday Date: {date}\n\n"
    "You have access to the following functions. To call a function, please respond with JSON for a function call. "
    """Respond in the format {{"name": function name, "parameters": dictionary of argument name and its value}}. """
    "Do not use variables.\n\n{tool_text}"
)

QWEN_TOOL_PROMPT = (
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>{tool_text}"
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
    """<tool_call></tool_call> XML tags:\n<tool_call>\n{{"name": <function-name>, """
    """"arguments": <args-json-object>}}\n</tool_call>"""
)


@dataclass
class ToolUtils(ABC):
    """
    Base class for tool utilities.
    """

    @staticmethod
    @abstractmethod
    def tool_formatter(tools: List[Dict[str, Any]]) -> str:
        r"""
        Generates the system message describing all the available tools.
        """
        ...

    @staticmethod
    @abstractmethod
    def function_formatter(functions: List["FunctionCall"]) -> str:
        r"""
        Generates the assistant message including all the tool calls.
        """
        ...

    @staticmethod
    @abstractmethod
    def tool_extractor(content: str) -> Union[str, List["FunctionCall"]]:
        r"""
        Extracts all the function calls from the assistant message.

        It should be an inverse function of `function_formatter`.
        """
        ...


class DefaultToolUtils(ToolUtils):
    r"""
    Default tool using template.
    """

    @staticmethod
    def tool_formatter(tools: List[Dict[str, Any]]) -> str:
        tool_text = ""
        tool_names = []
        for tool in tools:
            param_text = ""
            for name, param in tool["parameters"]["properties"].items():
                required, enum, items = "", "", ""
                if name in tool["parameters"].get("required", []):
                    required = ", required"

                if param.get("enum", None):
                    enum = ", should be one of [{}]".format(", ".join(param["enum"]))

                if param.get("items", None):
                    items = ", where each item should be {}".format(param["items"].get("type", ""))

                param_text += "  - {name} ({type}{required}): {desc}{enum}{items}\n".format(
                    name=name,
                    type=param.get("type", ""),
                    required=required,
                    desc=param.get("description", ""),
                    enum=enum,
                    items=items,
                )

            tool_text += "> Tool Name: {name}\nTool Description: {desc}\nTool Args:\n{args}\n".format(
                name=tool["name"], desc=tool.get("description", ""), args=param_text
            )
            tool_names.append(tool["name"])

        return DEFAULT_TOOL_PROMPT.format(tool_text=tool_text, tool_names=", ".join(tool_names))

    @staticmethod
    def function_formatter(functions: List["FunctionCall"]) -> str:
        function_text = ""
        for name, arguments in functions:
            function_text += f"Action: {name}\nAction Input: {arguments}\n"

        return function_text

    @staticmethod
    def tool_extractor(content: str) -> Union[str, List["FunctionCall"]]:
        regex = re.compile(r"Action:\s*([a-zA-Z0-9_]+)\s*Action Input:\s*(.+?)(?=\s*Action:|\s*$)", re.DOTALL)
        action_match: List[Tuple[str, str]] = re.findall(regex, content)
        if not action_match:
            return content

        results = []
        for match in action_match:
            tool_name = match[0].strip()
            tool_input = match[1].strip().strip('"').strip("```")
            try:
                arguments = json.loads(tool_input)
                results.append(FunctionCall(tool_name, json.dumps(arguments, ensure_ascii=False)))
            except json.JSONDecodeError:
                return content

        return results


class GLM4ToolUtils(ToolUtils):
    r"""
    GLM-4 tool using template.
    """

    @staticmethod
    def tool_formatter(tools: List[Dict[str, Any]]) -> str:
        tool_text = ""
        for tool in tools:
            tool_text += "\n\n## {name}\n\n{body}\n在调用上述函数时，请使用 Json 格式表示调用的参数。".format(
                name=tool["name"], body=json.dumps(tool, indent=4, ensure_ascii=False)
            )

        return GLM4_TOOL_PROMPT.format(tool_text=tool_text)

    @staticmethod
    def function_formatter(functions: List["FunctionCall"]) -> str:
        if len(functions) > 1:
            raise ValueError("GLM-4 does not support parallel functions.")

        return f"{functions[0].name}\n{functions[0].arguments}"

    @staticmethod
    def tool_extractor(content: str) -> Union[str, List["FunctionCall"]]:
        if "\n" not in content:
            return content

        tool_name, tool_input = content.split("\n", maxsplit=1)
        try:
            arguments = json.loads(tool_input.strip())
        except json.JSONDecodeError:
            return content

        return [FunctionCall(tool_name, json.dumps(arguments, ensure_ascii=False))]


class Llama3ToolUtils(ToolUtils):
    r"""
    Llama 3.x tool using template with `tools_in_user_message=False`.

    Reference: https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/#json-based-tool-calling
    """

    @staticmethod
    def tool_formatter(tools: List[Dict[str, Any]]) -> str:
        date = datetime.now().strftime("%d %b %Y")
        tool_text = ""
        for tool in tools:
            wrapped_tool = {"type": "function", "function": tool}
            tool_text += json.dumps(wrapped_tool, indent=4, ensure_ascii=False) + "\n\n"

        return LLAMA3_TOOL_PROMPT.format(date=date, tool_text=tool_text)

    @staticmethod
    def function_formatter(functions: List["FunctionCall"]) -> str:
        if len(functions) > 1:
            raise ValueError("Llama-3 does not support parallel functions.")

        return f'{{"name": "{functions[0].name}", "parameters": {functions[0].arguments}}}'

    @staticmethod
    def tool_extractor(content: str) -> Union[str, List["FunctionCall"]]:
        try:
            tool = json.loads(content.strip())
        except json.JSONDecodeError:
            return content

        if "name" not in tool or "parameters" not in tool:
            return content

        return [FunctionCall(tool["name"], json.dumps(tool["parameters"], ensure_ascii=False))]


class MistralToolUtils(ToolUtils):
    r"""
    Mistral v0.3 tool using template.
    """

    @staticmethod
    def tool_formatter(tools: List[Dict[str, Any]]) -> str:
        wrapped_tools = []
        for tool in tools:
            wrapped_tools.append({"type": "function", "function": tool})

        return "[AVAILABLE_TOOLS] " + json.dumps(wrapped_tools, ensure_ascii=False) + "[/AVAILABLE_TOOLS]"

    @staticmethod
    def function_formatter(functions: List["FunctionCall"]) -> str:
        function_texts = []
        for name, arguments in functions:
            function_texts.append(f'{{"name": "{name}", "arguments": {arguments}}}')

        return "[" + ", ".join(function_texts) + "]"

    @staticmethod
    def tool_extractor(content: str) -> Union[str, List["FunctionCall"]]:
        try:
            tools = json.loads(content.strip())
        except json.JSONDecodeError:
            return content

        if not isinstance(tools, list):
            tools = [tools]

        results = []
        for tool in tools:
            if "name" not in tool or "arguments" not in tool:
                return content

            results.append(FunctionCall(tool["name"], json.dumps(tool["arguments"], ensure_ascii=False)))

        return results


class QwenToolUtils(ToolUtils):
    r"""
    Qwen tool using template. Compatible with Qwen2.5, Qwen3 and Qwen3.5.
    """

    @staticmethod
    def tool_formatter(tools: List[Dict[str, Any]]) -> str:
        tool_text = ""
        for tool in tools:
            wrapped_tool = {"type": "function", "function": tool}
            tool_text += "\n" + json.dumps(wrapped_tool, ensure_ascii=False)

        return QWEN_TOOL_PROMPT.format(tool_text=tool_text)

    @staticmethod
    def function_formatter(functions: List["FunctionCall"]) -> str:
        function_texts = []
        for name, arguments in functions:
            function_texts.append(
                "<tool_call>\n" + f'{{"name": "{name}", "arguments": {arguments}}}' + "\n</tool_call>"
            )

        return "\n".join(function_texts)

    @staticmethod
    def tool_extractor(content: str) -> Union[str, List["FunctionCall"]]:
        regex = re.compile(r"<tool_call>(.+?)</tool_call>(?=\s*<tool_call>|\s*$)", re.DOTALL)
        tool_match: List[str] = re.findall(regex, content)
        if not tool_match:
            return content

        results = []
        for tool in tool_match:
            try:
                tool = json.loads(tool.strip())
            except json.JSONDecodeError:
                return content

            if "name" not in tool or "arguments" not in tool:
                return content

            results.append(FunctionCall(tool["name"], json.dumps(tool["arguments"], ensure_ascii=False)))

        return results


TOOLS = {
    "default": DefaultToolUtils(),
    "glm4": GLM4ToolUtils(),
    "llama3": Llama3ToolUtils(),
    "mistral": MistralToolUtils(),
    "qwen": QwenToolUtils(),
    "qwen3": QwenToolUtils(),
    "qwen3.5": QwenToolUtils(),
}


class Qwen4ToolUtils(ToolUtils):
    r"""
    Qwen4 XML tool using template.
    """

    @staticmethod
    def tool_formatter(tools: List[Dict[str, Any]]) -> str:
        tool_text = ""
        for tool in tools:
            wrapped_tool = {"type": "function", "function": tool}
            tool_text += "\n" + json.dumps(wrapped_tool, ensure_ascii=False)
        return (
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>{tool_text}\n</tools>\n\n"
            "If you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function=function_name>\n<parameter=arg_name>\narg_value\n"
            "</parameter>\n</function>\n</tool_call>"
        )

    @staticmethod
    def function_formatter(functions: List["FunctionCall"]) -> str:
        function_texts = []
        for name, arguments in functions:
            args_obj = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
            lines = [f"<tool_call>\n<function={name}>"]
            if isinstance(args_obj, dict):
                for k, v in args_obj.items():
                    val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                    lines.append(f"<parameter={k}>\n{val_str}\n</parameter>")
            lines.append("</function>\n</tool_call>")
            function_texts.append("\n".join(lines))
        return "\n".join(function_texts)

    @staticmethod
    def tool_extractor(content: str) -> Union[str, List["FunctionCall"]]:
        call_re = re.compile(
            r"<tool_call>\s*<function=([^>\r\n]+)>\s*(.*?)</function>\s*</tool_call>",
            re.DOTALL,
        )
        param_re = re.compile(
            r"<parameter=([^>\r\n]+)>\r?\n(.*?)\r?\n</parameter>",
            re.DOTALL,
        )
        matches = call_re.findall(content)
        if not matches:
            return content
        results = []
        for name, body in matches:
            args = {}
            for k, v in param_re.findall(body):
                try:
                    args[k.strip()] = json.loads(v)
                except (json.JSONDecodeError, TypeError, ValueError):
                    args[k.strip()] = v
            results.append(FunctionCall(name.strip(), json.dumps(args, ensure_ascii=False)))
        return results


TOOLS["qwen4"] = Qwen4ToolUtils()


def _parse_ngram_cpu_offload() -> bool:
    val = os.environ.get("NGRAM_EMBEDDING_CPU_OFFLOAD", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def prepare_qwen4_training(config) -> None:
    """Apply Qwen4/Qwen3.5 training workarounds from ms-swift best practices:
    1. Disable cuDNN SDPA when head_dim == 256 (cuDNN backward produces NaN query grads on short seqs).
    2. Run Qwen4MoeTextQSAIndexer.forward under torch.no_grad() (returns discrete top-k indices only).
    """
    import torch

    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    if getattr(text_config, "head_dim", None) == 256:
        if torch.cuda.is_available() and hasattr(torch.backends.cuda, "cudnn_sdp_enabled") and torch.backends.cuda.cudnn_sdp_enabled():
            torch.backends.cuda.enable_cudnn_sdp(False)

    if getattr(config, "model_type", None) == "qwen4_moe":
        try:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextQSAIndexer
            if not getattr(Qwen4MoeTextQSAIndexer.forward, "_medicalgpt_no_grad_patched", False):
                patched = torch.no_grad()(Qwen4MoeTextQSAIndexer.forward)
                patched._medicalgpt_no_grad_patched = True
                Qwen4MoeTextQSAIndexer.forward = patched
        except (ImportError, AttributeError):
            pass


def freeze_cpu_ngram_embeddings(model) -> None:
    """Freeze CPU-resident PLE n-gram embedding tables so optimizers/FSDP do not attempt to update them."""
    for name, module in model.named_modules():
        if name.endswith("ple.ple_embedding.ngram_embedding") and hasattr(module, "weight"):
            if module.weight.device.type == "cpu" and module.weight.requires_grad:
                module.weight.requires_grad_(False)


def get_qwen4_bnb_skip_modules(config):
    """Modules to keep out of 4-bit/8-bit quantization for Qwen4-MoE (QSA indexer, router gates, GatedDeltaNet scalars)."""
    if getattr(config, "model_type", None) == "qwen4_moe":
        return ["index_qk_proj", "in_proj_a", "in_proj_b", "shared_expert_gate", "lm_head"]
    return None


def should_use_grouped_mm_experts(config) -> bool:
    """Use grouped_mm MoE kernel when running Qwen4-MoE on PyTorch builds providing torch._grouped_mm."""
    import torch
    return (
        getattr(config, "model_type", None) == "qwen4_moe"
        and torch.cuda.is_available()
        and hasattr(torch, "_grouped_mm")
    )


def resolve_model_device_map(config, device_map, model_cls=None, trust_remote_code=True):
    """Build a single-GPU-safe device_map for Qwen4-MoE models with large PLE n-gram tables.

    Qwen4-35B-A3B stores a ~38 GiB PLE n-gram embedding table (`ple.ple_embedding.ngram_embedding`)
    inside layer 1. On a single GPU with <115 GiB VRAM (e.g. 96 GiB H20), `device_map="auto"`
    places layer 1 on GPU 0 and offloads upper layers + lm_head to CPU. Pinning only
    `ngram_embedding` to CPU keeps all decoder layers and `lm_head` on GPU 0.
    """
    if device_map != "auto" or getattr(config, "model_type", None) != "qwen4_moe" or not _parse_ngram_cpu_offload():
        return device_map
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        return device_map
    if torch.cuda.get_device_properties(0).total_memory >= 115 * 1024 ** 3:
        return device_map

    from accelerate import init_empty_weights
    from transformers import AutoModelForCausalLM

    cls = model_cls or AutoModelForCausalLM
    with init_empty_weights():
        empty_model = cls.from_config(config, trust_remote_code=trust_remote_code)

    cpu_paths = {
        name
        for name, mod in empty_model.named_modules()
        if name.endswith("ple.ple_embedding.ngram_embedding") and isinstance(mod, torch.nn.Embedding)
    }
    if not cpu_paths:
        return device_map

    custom_map = {}

    def _walk(module, prefix=""):
        if prefix in cpu_paths:
            for param_name, _ in module.named_parameters(recurse=False):
                custom_map[f"{prefix}.{param_name}"] = "cpu"
            for buffer_name, _ in module.named_buffers(recurse=False):
                custom_map[f"{prefix}.{buffer_name}"] = "cpu"
            return
        if prefix and not any(path.startswith(f"{prefix}.") for path in cpu_paths):
            custom_map[prefix] = 0
            return
        for child_name, child in module.named_children():
            _walk(child, f"{prefix}.{child_name}" if prefix else child_name)
        for param_name, _ in module.named_parameters(recurse=False):
            custom_map[f"{prefix}.{param_name}" if prefix else param_name] = 0
        for buffer_name, _ in module.named_buffers(recurse=False):
            custom_map[f"{prefix}.{buffer_name}" if prefix else buffer_name] = 0

    _walk(empty_model)
    return custom_map


def to_peft_device_map(device_map):
    """Prefix a base-model device_map with `base_model.model.` for PeftModel.from_pretrained."""
    if isinstance(device_map, dict):
        return {f"base_model.model.{k}": v for k, v in device_map.items()}
    return device_map


def get_tool_utils(name: str) -> "ToolUtils":
    tool_utils = TOOLS.get(name, None)
    if tool_utils is None:
        raise ValueError(f"Tool utils `{name}` not found.")

    return tool_utils


def load_local_json_datasets(data_files, cache_dir=None):
    raw_datasets = DatasetDict()
    for split_name, split_files in data_files.items():
        if not split_files:
            continue
        split_datasets = []
        feature_by_column = {}
        column_order = []
        for file_path in split_files:
            split_dataset = load_dataset(
                "json",
                data_files=file_path,
                split="train",
                cache_dir=cache_dir,
            )
            split_datasets.append(split_dataset)
            for column_name in split_dataset.column_names:
                if column_name not in feature_by_column:
                    feature_by_column[column_name] = split_dataset.features[column_name]
                    column_order.append(column_name)
        aligned_datasets = []
        for split_dataset in split_datasets:
            for column_name in column_order:
                if column_name not in split_dataset.column_names:
                    split_dataset = split_dataset.add_column(
                        column_name,
                        [None] * len(split_dataset),
                        feature=feature_by_column[column_name],
                    )
            aligned_datasets.append(split_dataset.select_columns(column_order))
        raw_datasets[split_name] = concatenate_datasets(aligned_datasets)
    return raw_datasets
