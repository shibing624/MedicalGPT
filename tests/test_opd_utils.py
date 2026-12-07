import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from transformers import HfArgumentParser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.dpo_training import ScriptArguments as DPOScriptArguments
from training.opd_training import (
    DataArguments,
    ModelArguments,
    OPDScriptArguments,
    assert_student_trainable,
    assert_teacher_frozen,
    convert_sharegpt_batch_to_messages,
    load_raw_datasets,
    load_teacher_model,
    prepare_dataset_split,
)
from trl.experimental.gkd import GKDConfig


def test_opd_helpers_are_inlined_into_opd_training_module():
    assert not Path(__file__).resolve().parents[1].joinpath("training", "opd_utils.py").exists()


def test_convert_sharegpt_batch_to_messages_builds_multi_turn_samples():
    examples = {
        "conversations": [[
            {"from": "system", "value": "You are a helpful doctor."},
            {"from": "human", "value": "What is a fever?"},
            {"from": "gpt", "value": "A fever is an elevated body temperature."},
            {"from": "human", "value": "When should I see a doctor?"},
            {"from": "gpt", "value": "Seek care if the fever is persistent or severe."},
        ]]
    }

    result = convert_sharegpt_batch_to_messages(examples)

    assert len(result["messages"]) == 2
    assert result["messages"][0] == [
        {"role": "system", "content": "You are a helpful doctor."},
        {"role": "user", "content": "What is a fever?"},
        {"role": "assistant", "content": "A fever is an elevated body temperature."},
    ]
    assert result["messages"][1] == [
        {"role": "system", "content": "You are a helpful doctor."},
        {"role": "user", "content": "What is a fever?"},
        {"role": "assistant", "content": "A fever is an elevated body temperature."},
        {"role": "user", "content": "When should I see a doctor?"},
        {"role": "assistant", "content": "Seek care if the fever is persistent or severe."},
    ]


def test_convert_sharegpt_batch_to_messages_formats_tool_calls_and_observations():
    examples = {
        "conversations": [[
            {"from": "human", "value": "Check Beijing weather"},
            {"from": "function_call", "value": '{"name": "get_weather", "arguments": {"city": "Beijing"}}'},
            {"from": "observation", "value": '{"temperature": "25C"}'},
            {"from": "gpt", "value": "It is 25C in Beijing."},
        ]],
        "tools": ['[{"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]'],
    }

    result = convert_sharegpt_batch_to_messages(examples, tool_format="default")

    assert len(result["messages"]) == 2
    assert result["messages"][0][0]["role"] == "system"
    assert "You have access to the following tools" in result["messages"][0][0]["content"]
    assert result["messages"][0][1]["role"] == "user"
    assert result["messages"][0][2]["role"] == "assistant"
    assert "Action: get_weather" in result["messages"][0][2]["content"]
    assert result["messages"][1][3] == {
        "role": "user",
        "content": 'Observation: {"temperature": "25C"}',
    }
    assert result["messages"][1][4] == {
        "role": "assistant",
        "content": "It is 25C in Beijing.",
    }


def test_opd_script_arguments_validate_ranges():
    with pytest.raises(ValueError, match="opd_lambda"):
        OPDScriptArguments(opd_lambda=1.5)

    with pytest.raises(ValueError, match="opd_beta"):
        OPDScriptArguments(opd_beta=-0.1)

    with pytest.raises(ValueError, match="max_prompt_length"):
        OPDScriptArguments(max_prompt_length=0)


def test_dpo_script_arguments_expose_reproducibility_fields():
    args = DPOScriptArguments(model_name_or_path="dummy/model")

    assert args.model_revision == "main"
    assert args.seed == 42


def test_opd_does_not_duplicate_the_gkd_trust_remote_code_option():
    assert "trust_remote_code" not in {f.name for f in dataclasses.fields(ModelArguments)}
    assert "trust_remote_code" in {f.name for f in dataclasses.fields(GKDConfig)}

    parser = HfArgumentParser((ModelArguments, DataArguments, GKDConfig, OPDScriptArguments))
    model_args, _, training_args, _ = parser.parse_args_into_dataclasses(
        ["--model_name_or_path", "dummy/model", "--trust_remote_code", "True"]
    )

    assert model_args.model_name_or_path == "dummy/model"
    assert training_args.trust_remote_code is True


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _train_order(raw_datasets):
    return [row["messages"][0]["content"] for row in raw_datasets["train"]]


def test_load_raw_datasets_uses_the_given_seed(tmp_path):
    _write_jsonl(
        tmp_path / "train.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": f"question {index}"},
                    {"role": "assistant", "content": f"answer {index}"},
                ]
            }
            for index in range(20)
        ],
    )
    data_args = DataArguments(train_file_dir=str(tmp_path), validation_split_percentage=20)

    seed_7_first = load_raw_datasets(data_args, None, seed=7)
    seed_7_second = load_raw_datasets(data_args, None, seed=7)
    seed_42 = load_raw_datasets(data_args, None, seed=42)

    assert _train_order(seed_7_first) == _train_order(seed_7_second)
    assert _train_order(seed_7_first) != _train_order(seed_42)
    train_questions = set(_train_order(seed_7_first))
    validation_questions = {row["messages"][0]["content"] for row in seed_7_first["validation"]}
    assert train_questions.isdisjoint(validation_questions)
    assert train_questions | validation_questions == {f"question {index}" for index in range(20)}


class _StubTokenizer:
    chat_template = "stub"
    bos_token = None
    eos_token = None

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "\n".join(message["content"] for message in messages) + "\nassistant:"

    def __call__(self, text, **kwargs):
        input_ids = list(range(len(text.split())))
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}


def test_prepare_dataset_split_reports_counts_and_rejects_empty_result():
    dataset = Dataset.from_list(
        [
            {
                "messages": [
                    {"role": "user", "content": "what is a fever"},
                    {"role": "assistant", "content": "an elevated body temperature"},
                ]
            }
        ]
    )

    kept = prepare_dataset_split(
        dataset=dataset,
        tokenizer=_StubTokenizer(),
        script_args=OPDScriptArguments(max_prompt_length=64),
        prompt_template=None,
        do_truncate=True,
        num_proc=None,
        overwrite_cache=False,
    )
    assert len(kept) == 1
    assert kept[0]["prompt"] == "what is a fever\nassistant:"

    with pytest.raises(ValueError, match="No examples left"):
        prepare_dataset_split(
            dataset=dataset,
            tokenizer=_StubTokenizer(),
            script_args=OPDScriptArguments(max_prompt_length=1),
            prompt_template=None,
            do_truncate=True,
            num_proc=None,
            overwrite_cache=False,
        )


def test_assert_teacher_frozen_and_student_trainable_checks():
    model = torch.nn.Linear(2, 2)
    assert_student_trainable(model)
    with pytest.raises(RuntimeError, match="frozen"):
        assert_teacher_frozen(model)

    for parameter in model.parameters():
        parameter.requires_grad = False
    assert_teacher_frozen(model)
    with pytest.raises(ValueError, match="trainable"):
        assert_student_trainable(model)


class _UnfreezableParameter:
    requires_grad = True

    def __setattr__(self, name, value):
        pass


class _StubModel:
    def eval(self):
        return self

    def parameters(self):
        return [_UnfreezableParameter()]

    def named_parameters(self):
        return [("weight", _UnfreezableParameter())]


def test_load_teacher_model_uses_its_own_revision_and_validates_freezing(monkeypatch, tmp_path):
    import training.opd_training as opd

    captured = {}

    def fake_config_from_pretrained(name_or_path, **kwargs):
        captured["config"] = {"name_or_path": name_or_path, **kwargs}
        return SimpleNamespace(model_type="llama")

    def fake_model_from_pretrained(name_or_path, **kwargs):
        captured["model"] = {"name_or_path": name_or_path, **kwargs}
        return _StubModel()

    monkeypatch.setattr(opd.AutoConfig, "from_pretrained", fake_config_from_pretrained)
    monkeypatch.setattr(opd.AutoModelForCausalLM, "from_pretrained", fake_model_from_pretrained)
    monkeypatch.setattr(opd, "prepare_qwen4_training", lambda config: None)
    monkeypatch.setattr(opd, "resolve_model_device_map", lambda *args, **kwargs: None)

    training_args = GKDConfig(
        output_dir=str(tmp_path),
        trust_remote_code=True,
        teacher_model_name_or_path="teacher/model",
    )
    script_args = OPDScriptArguments()

    with pytest.raises(RuntimeError, match="frozen"):
        load_teacher_model(
            ModelArguments(model_name_or_path="student/model", model_revision="student-sha"),
            training_args,
            script_args,
            torch.float32,
        )

    assert captured["config"]["name_or_path"] == "teacher/model"
    assert captured["config"]["revision"] == "student-sha"
    assert captured["config"]["trust_remote_code"] is True
    assert captured["model"]["revision"] == "student-sha"

    captured.clear()
    with pytest.raises(RuntimeError, match="frozen"):
        load_teacher_model(
            ModelArguments(
                model_name_or_path="student/model",
                model_revision="student-sha",
                teacher_model_revision="teacher-sha",
            ),
            training_args,
            script_args,
            torch.float32,
        )

    assert captured["config"]["revision"] == "teacher-sha"
    assert captured["model"]["revision"] == "teacher-sha"
