[**🇨🇳中文**](https://github.com/shibing624/MedicalGPT/blob/main/README.md) | [**🌐English**](https://github.com/shibing624/MedicalGPT/blob/main/README_EN.md) | [**📖文档/Docs**](https://github.com/shibing624/MedicalGPT/wiki) | [**🤖模型/Models**](https://huggingface.co/shibing624)

<div align="center">
  <a href="https://github.com/shibing624/MedicalGPT">
    <img src="https://github.com/shibing624/MedicalGPT/blob/main/docs/logo.png" width="120" alt="Logo">
  </a>
</div>

-----------------

# MedicalGPT: Training Medical GPT Model
[![HF Models](https://img.shields.io/badge/Hugging%20Face-shibing624-green)](https://huggingface.co/shibing624)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![License Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![python_version](https://img.shields.io/badge/Python-3.8%2B-green.svg)](requirements.txt)
[![GitHub issues](https://img.shields.io/github/issues/shibing624/MedicalGPT.svg)](https://github.com/shibing624/MedicalGPT/issues)
[![Wechat Group](https://img.shields.io/badge/wechat-group-green.svg?logo=wechat)](#Contact)

## 📖 Introduction

**MedicalGPT** trains a medical large language model using the ChatGPT training pipeline, implementing pretraining, supervised finetuning, RLHF (Reward Modeling and Reinforcement Learning), and DPO (Direct Preference Optimization).

**MedicalGPT** trains medical large models, implementing incremental pretraining, supervised fine-tuning, RLHF (reward modeling, reinforcement learning training), and DPO (direct preference optimization).

![DPO](https://github.com/shibing624/MedicalGPT/blob/main/docs/dpo.jpg)

- The RLHF training pipeline is from Andrej Karpathy's presentation PDF [State of GPT](https://karpathy.ai/stateofgpt.pdf), video [Video](https://build.microsoft.com/en-US/sessions/db3f4859-cd30-4445-a0cd-553c3304f8e2)
- The DPO method is from the paper [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/pdf/2305.18290.pdf)
- The ORPO method is from the paper [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691)

<img src="https://github.com/shibing624/MedicalGPT/blob/main/docs/GPT_Training.jpg" width="860" />

Training MedicalGPT model：

- Stage 1：PT(Continue PreTraining), Pre-training the LLaMA model on massive domain document data to inject domain knowledge
- Stage 2: SFT (Supervised Fine-tuning) has supervised fine-tuning, constructs instruction fine-tuning data sets, and performs instruction fine-tuning on the basis of pre-trained models to align instruction intentions
- Stage 3: RM (Reward Model) reward model modeling, constructing a human preference ranking data set, training the reward model to align human preferences, mainly the "HHH" principle, specifically "helpful, honest, harmless"
- Stage 4: RL (Reinforcement Learning) is based on human feedback reinforcement learning (RLHF), using the reward model to train the SFT model, and the generation model uses rewards or penalties to update its strategy in order to generate higher quality, more in line with human preferences text
- Stage 5: Agent Finetuning, support Agent function call formatting with `--tool_format` argument during SFT stage. We support various models like Qwen, Mistral, LLaMA3, GLM4 and more.

## 🔥 News
[2026/12/07] v2.8: Added **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** support across PT/SFT/DPO/ORPO/GRPO/OPD training, LoRA merging and inference; added `qwen4` / `qwen4_nothink` templates and `qwen4` XML tool format; added automatic CPU offload for the ~38GB PLE `ngram_embedding` on single 96GB GPUs and aligned QSA Indexer, cuDNN SDPA, grouped_mm MoE and quantization skip rules with `ms-swift`/`trl`. See [Release-v2.8](https://github.com/shibing624/MedicalGPT/releases/tag/2.8.0).

[2026/04/20] v2.7: Added standalone **OPD (On-Policy Distillation)** via `training/opd_training.py` and `scripts/run_opd.sh`.

[2026/04/09] v2.6: Added **Agent / Function Call** finetuning support across SFT and DPO.

[2026/04/07] v2.5: Added **[Qwen3.5](https://huggingface.co/collections/Qwen/qwen35)** series support (PT/SFT/DPO/ORPO/GRPO) and DeepSpeed ZeRO-3 MoE training.

## ▶️ Demo

- Hugging Face Demo: doing

We provide a simple Gradio-based interactive web interface. After the service is started, it can be accessed through a browser, enter a question, and the model will return an answer. The command is as follows:
```shell
python demo/gradio_demo.py --base_model path_to_llama_hf_dir --lora_model path_to_lora_dir
```

Parameter Description:

- `--base_model {base_model}`: directory to store LLaMA model weights and configuration files in HF format, or use the HF Model Hub model call name
- `--lora_model {lora_model}`: The directory where the LoRA file is located, and the name of the HF Model Hub model can also be used. If the lora weights have been merged into the pre-trained model, delete the --lora_model parameter
- `--tokenizer_path {tokenizer_path}`: Store the directory corresponding to the tokenizer. If this parameter is not provided, its default value is the same as --lora_model; if the --lora_model parameter is not provided, its default value is the same as --base_model
- `--use_cpu`: use only CPU for inference
- `--gpus {gpu_ids}`: Specifies the number of GPU devices used, the default is 0. If using multiple GPUs, separate them with commas, such as 0,1,2




## 📁 Project Structure

```
MedicalGPT/
├── training/                # Core training scripts (main training path)
│   ├── template.py                         # Conversation template definitions
│   ├── pretraining.py                      # Stage 1: Continue Pretraining (PT)
│   ├── supervised_finetuning.py            # Stage 2: Supervised Fine-tuning (SFT)
│   ├── reward_modeling.py                  # Stage 3: Reward Modeling (RM)
│   ├── ppo_training.py                     # Stage 3: Reinforcement Learning (PPO/RLOO)
│   ├── dpo_training.py                     # Stage 3: Direct Preference Optimization (DPO)
│   ├── orpo_training.py                    # Stage 3: ORPO
│   └── grpo_training.py                    # Stage 3: GRPO
│
├── scripts/                 # One-click run scripts + DeepSpeed configs
│   ├── run_pt.sh / run_sft.sh / run_dpo.sh / ...
│   └── zero1.json / zero2.json / zero3.json
│
├── demo/                    # Inference, deployment & application examples
│   ├── inference.py / gradio_demo.py / fastapi_server_demo.py
│   ├── openai_api.py / chatpdf.py
│   └── inference_multigpu_demo.py
│
├── tools/                   # Model merging, quantization & data processing
│   ├── merge_peft_adapter.py / merge_tokenizers.py
│   ├── model_quant.py / eval_quantize.py
│   └── convert_dataset.py / validate_jsonl.py
│
├── notebooks/               # Colab tutorial notebooks
│   ├── run_training_dpo_pipeline.ipynb
│   └── run_training_ppo_pipeline.ipynb
│
├── data/                    # Training data
├── docs/                    # Documentation
└── tests/                   # Tests
```

| Directory | Description | Target Audience |
|-----------|-------------|-----------------|
| `training/` | Core training code covering PT→SFT→RM→PPO/DPO/ORPO/GRPO pipeline | Developers learning training principles |
| `scripts/` | One-click run scripts and DeepSpeed configs, copy and use | Users who want to start training quickly |
| `demo/` | Inference, Gradio UI, FastAPI server, RAG QA examples | Users who want to deploy and try models |
| `tools/` | LoRA merging, quantization, vocab extension, data conversion | Users needing model post-processing |
| `notebooks/` | End-to-end Colab tutorials, one-click run | Beginners for quick hands-on experience |

> All scripts are run from the **project root**, e.g.: `bash scripts/run_sft.sh`

## 🚀 Training Pipeline

### Pipeline Overview

```mermaid
flowchart TD
    subgraph PRE["Pre-train: learn knowledge"]
        PT["Continue Pretraining PT (optional)<br/>Inject domain knowledge / Causal-LM loss on all tokens"]
    end
    subgraph POST["Post-train: learn to follow instructions + align with human preference"]
        SFT["Supervised Fine-tuning SFT (required)<br/>Instruction alignment / loss only on responses"]
        RM["Reward Model RM<br/>Learn preference ranking, chosen over rejected"]
        PPO["Reinforcement Learning PPO/RLOO<br/>Generate, score, optimize policy"]
        DPO["Direct Preference Optimization DPO<br/>Align directly without a reward model"]
        ORPO["ORPO single-stage alignment<br/>SFT + alignment in one step, no ref model"]
        GRPO["GRPO reasoning reinforcement<br/>Rule-based rewards train reasoning chains"]
        OPD["Standalone Distillation OPD<br/>Stronger teacher distills student"]
    end
    subgraph SERVE["Deployment"]
        MERGE["Merge LoRA<br/>Merge after each stage before the next one"]
        DEPLOY["Inference / Quantization / Deployment"]
    end
    PT --> SFT
    SFT --> RM --> PPO --> MERGE
    SFT --> DPO --> MERGE
    SFT --> ORPO --> MERGE
    SFT --> GRPO --> MERGE
    SFT --> OPD --> MERGE
    MERGE --> DEPLOY
```

> Recommended for beginners: `SFT → DPO`. Classic RLHF path: `SFT → RM → PPO`. For reasoning ability: `GRPO`. With a stronger teacher from the same model family: `OPD`. Merge each stage's LoRA with `tools/merge_peft_adapter.py` before moving to the next stage.

### Stage 1: Continue Pretraining

Based on the llama-7b model, use medical encyclopedia data to continue pre-training, and expect to inject medical knowledge into the pre-training model to obtain the llama-7b-pt model. This step is optional


```shell
bash scripts/run_pt.sh
```

[Training Detail wiki](https://github.com/shibing624/MedicalGPT/wiki/Training-Details)

### Stage 2: Supervised FineTuning
Based on the llama-7b-pt model, the llama-7b-sft model is obtained by using medical question-and-answer data for supervised fine-tuning. This step is required

Supervised fine-tuning of the base llama-7b-pt model to create llama-7b-sft

```shell
bash scripts/run_sft.sh
```

[Training Detail wiki](https://github.com/shibing624/MedicalGPT/wiki/Training-Details)

### Stage 3: Reward Modeling
RM(Reward Model): reward model modeling

In principle, we can directly use human annotations to fine-tune the model with RLHF.

However, this will require us to send some samples to humans to be scored after each round of optimization. This is expensive and slow due to the large number of training samples required for convergence and the limited speed at which humans can read and annotate them.
A better strategy than direct feedback is to train a reward model RM on the human annotated set before entering the RL loop. The purpose of the reward model is to simulate human scoring of text.

The best practice for building a reward model is to rank the prediction results, that is, for each prompt (input text) corresponding to two results (yk, yj), the model predicts which score the human annotation is higher.
The RM model is trained by manually marking the scoring results of the SFT model. The purpose is to replace manual scoring. It is essentially a regression model used to align human preferences, mainly based on the "HHH" principle, specifically "helpful, honest, harmless".


Based on the llama-7b-sft model, the reward preference model is trained using medical question and answer preference data, and the llama-7b-reward model is obtained after training. This step is required

Reward modeling using dialog pairs from the reward dataset using the llama-7b-sft to create llama-7b-reward:

```shell
bash scripts/run_rm.sh
```
[Training Detail wiki](https://github.com/shibing624/MedicalGPT/wiki/Training-Details)

### Stage 4: Reinforcement Learning
The purpose of the RL (Reinforcement Learning) model is to maximize the output of the reward model. Based on the above steps, we have a fine-tuned language model (llama-7b-sft) and reward model (llama-7b-reward).
The RL loop is ready to execute.

This process is roughly divided into three steps:

1. Enter prompt, the model generates a reply
2. Use a reward model to score responses
3. Based on the score, a round of reinforcement learning for policy optimization (PPO)

<img src=https://huggingface.co/datasets/trl-internal-testing/example-images/resolve/main/blog/stackllama/trl_loop.png height=400 />

Reinforcement Learning fine-tuning of llama-7b-sft with the llama-7b-reward reward model to create llama-7b-rl

```shell
bash scripts/run_ppo.sh
```
[Training Detail wiki](https://github.com/shibing624/MedicalGPT/wiki/Training-Details)


#### Supported Models


| Model Name                                                           | Model Size                  | Target Modules  | Template  |
|----------------------------------------------------------------------|-----------------------------|-----------------|-----------|
| [Baichuan](https://github.com/baichuan-inc/baichuan-13B)             | 7B/13B                      | W_pack          | baichuan  |
| [Baichuan2](https://github.com/baichuan-inc/Baichuan2)               | 7B/13B                      | W_pack          | baichuan2 |
| [BLOOMZ](https://huggingface.co/bigscience/bloomz)                   | 560M/1.1B/1.7B/3B/7.1B/176B | query_key_value | vicuna    |
| [ChatGLM](https://github.com/THUDM/ChatGLM-6B)                       | 6B                          | query_key_value | chatglm   |
| [ChatGLM2](https://github.com/THUDM/ChatGLM2-6B)                     | 6B                          | query_key_value | chatglm2  |
| [ChatGLM3](https://github.com/THUDM/ChatGLM3)                        | 6B                          | query_key_value | chatglm3  |
| [Cohere](https://huggingface.co/CohereForAI/c4ai-command-r-plus)     | 104B                        | q_proj,v_proj   | cohere    |
| [DeepSeek](https://github.com/deepseek-ai/DeepSeek-LLM)              | 7B/16B/67B                  | q_proj,v_proj   | deepseek  |
| [DeepSeek3](https://github.com/deepseek-ai/DeepSeek-V3)              | 671B                         | q_proj,v_proj   | deepseek3 |
| [InternLM2](https://github.com/InternLM/InternLM)                    | 7B/20B                      | wqkv            | intern2   |
| [LLaMA](https://github.com/facebookresearch/llama)                   | 7B/13B/33B/65B              | q_proj,v_proj   | alpaca    |
| [LLaMA2](https://huggingface.co/meta-llama)                          | 7B/13B/70B                  | q_proj,v_proj   | llama2    |
| [LLaMA3](https://huggingface.co/meta-llama)                          | 8B/70B                      | q_proj,v_proj   | llama3    |
| [Mistral](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.1) | 7B/8x7B                     | q_proj,v_proj   | mistral   |
| [Orion](https://github.com/OrionStarAI/Orion)                        | 14B                         | q_proj,v_proj   | orion     |
| [Qwen](https://github.com/QwenLM/Qwen)                               | 1.8B/7B/14B/72B             | c_attn          | chatml    |
| [Qwen1.5](https://github.com/QwenLM/Qwen1.5)                         | 0.5B/1.8B/4B/14B/72B        | q_proj,v_proj   | qwen      |
| [Qwen2.5](https://github.com/QwenLM/Qwen2.5)                         | 0.5B/1.8B/4B/14B/72B        | q_proj,v_proj   | qwen      |
| [Qwen3](https://huggingface.co/Qwen)                                  | 0.6B/1.7B/4B/8B/14B/32B/235B | q_proj,v_proj   | qwen3     |
| [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35) | 0.8B/2B/4B/9B/27B/35B/122B | q_proj,v_proj   | qwen3_5   |
| [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B)                    | 35B-A3B                     | all / q_proj,v_proj | qwen4 |
| [XVERSE](https://github.com/xverse-ai/XVERSE-13B)                    | 13B                         | query_key_value | xverse    |
| [Yi](https://github.com/01-ai/Yi)                                    | 6B/34B                      | q_proj,v_proj   | yi        |


## 💾 Install
#### Updating the requirements
From time to time, the `requirements.txt` changes. To update, use this command:

```markdown
git clone https://github.com/shibing624/MedicalGPT
cd MedicalGPT
pip install -r requirements.txt --upgrade
```

#### Qwen4-35B-A3B Dependencies & Notes
- **Dependencies**: Requires `transformers>=5.26.0` and `tiktoken` (already in `requirements.txt`; optionally install `xgrammar` for structured decoding).
- **Single-GPU (96GB) PLE Offload**: With `device_map="auto"` on a single GPU `< 115 GiB` (e.g. 96GB H20), the ~38GB PLE `ngram_embedding` table in layer 1 is automatically pinned to CPU and frozen while keeping all decoder layers and `lm_head` on GPU. Set `NGRAM_EMBEDDING_CPU_OFFLOAD=0` to disable on multi-GPU or `>=115 GiB` GPUs.
- **Compatibility & Speedups**: Defaults `USE_HUB_KERNELS=0`; disables `cudnn_sdp` for `head_dim=256`; wraps `Qwen4MoeTextQSAIndexer` in `torch.no_grad()` and excludes it from LoRA target modules; skips router/gate and `index_qk_proj` modules in 4-bit/8-bit quantization; automatically enables `grouped_mm` MoE experts when `torch._grouped_mm` is available.
- **Templates & Tool Format**: Use `--template_name qwen4` (thinking enabled) or `--template_name qwen4_nothink` (thinking disabled), and `--tool_format qwen4` for `<tool_call><function=...>` XML tool calling.
- **LoRA Merging & Limitations**: `tools/merge_peft_adapter.py` automatically loads via `AutoModelForImageTextToText` when needed, remaps LoRA keys, and preserves `tiktoken.model` and `tokenizer-compat/`. `Qwen4MoeForSequenceClassification` is not yet available in `transformers 5.26.0`, so `reward_modeling.py` does not support Qwen4 as a sequence-classification backbone.

```shell
# Qwen4-35B-A3B LoRA SFT example
CUDA_VISIBLE_DEVICES=0 python training/supervised_finetuning.py \
    --model_name_or_path Qwen/Qwen4-35B-A3B \
    --train_file_dir ./data/sft \
    --template_name qwen4_nothink \
    --do_train --bf16 --use_peft True \
    --target_modules all --gradient_checkpointing True \
    --output_dir outputs-qwen4-sft

# Merge LoRA and run inference
python tools/merge_peft_adapter.py \
    --base_model Qwen/Qwen4-35B-A3B \
    --lora_model outputs-qwen4-sft \
    --output_dir outputs-qwen4-merged
python demo/inference.py --base_model outputs-qwen4-merged --interactive
```

### Hardware Requirement (VRAM)


| Train Method  | Bits |   7B  |  13B  |  30B  |   70B  |  110B  |  8x7B |  8x22B |
|-------|------| ----- | ----- | ----- | ------ | ------ | ----- | ------ |
| Full   | AMP  | 120GB | 240GB | 600GB | 1200GB | 2000GB | 900GB | 2400GB |
| Full   | 16   |  60GB | 120GB | 300GB |  600GB |  900GB | 400GB | 1200GB |
| LoRA  | 16   |  16GB |  32GB |  64GB |  160GB |  240GB | 120GB |  320GB |
| QLoRA | 8    |  10GB |  20GB |  40GB |   80GB |  140GB |  60GB |  160GB |
| QLoRA | 4    |   6GB |  12GB |  24GB |   48GB |   72GB |  30GB |   96GB |
| QLoRA | 2    |   4GB |   8GB |  16GB |   24GB |   48GB |  18GB |   48GB |


## 🔥 Inference
After the training is complete, now we load the trained model to verify the effect of the model generating text.

```shell
python demo/inference.py \
    --base_model path_to_llama_hf_dir \
    --lora_model path_to_lora \
    --with_prompt \
    --interactive
```

Parameter Description:

- `--base_model {base_model}`: Directory to store LLaMA model weights and configuration files in HF format
- `--lora_model {lora_model}`: The directory where the LoRA file is decompressed, and the name of the HF Model Hub model can also be used. If you have incorporated LoRA weights into the pre-trained model, you can not provide this parameter
- `--tokenizer_path {tokenizer_path}`: Store the directory corresponding to the tokenizer. If this parameter is not provided, its default value is the same as --lora_model; if the --lora_model parameter is not provided, its default value is the same as --base_model
- `--with_prompt`: Whether to merge the input with the prompt template. Be sure to enable this option if loading an Alpaca model!
- `--interactive`: start interactively for multiple single rounds of question and answer
- `--data_file {file_name}`: Start in non-interactive mode, read the contents of file_name line by line for prediction
- `--predictions_file {file_name}`: In non-interactive mode, write the predicted results to file_name in json format
- `--use_cpu`: use only CPU for inference
- `--gpus {gpu_ids}`: Specifies the number of GPU devices used, the default is 0. If using multiple GPUs, separate them with commas, such as 0,1,2


#### Inference Examples

<details>
| Human | Assistant |
|-----|------|
| How to make yourself energetic, list 5 suggestions | Here are some suggestions to keep you energetic: <br/>1. Get enough sleep. Make sure to get enough sleep every night. <br/>2. Exercise more. Doing moderate aerobic exercise, such as jogging and swimming, can help improve your energy and stamina. 3. Eat healthy food. Choose protein-rich foods such as chicken, fish, and eggs, as well as fresh fruits and vegetables. 4. Reduce caffeine intake. Try to avoid drinking caffeinated beverages or eating caffeinated foods during the day. <br/>5. Relax. Try meditation, yoga, or other forms of relaxation to reduce stress and anxiety. |
</details>
<br/>


## 📚 Dataset

- 2.4 million Chinese medical datasets (including pre-training, instruction fine-tuning and reward datasets): [shibing624/medical](https://huggingface.co/datasets/shibing624/medical)

**Attach links to some general datasets and medical datasets**

- Belle dataset of 500,000 Chinese ChatGPT commands: [BelleGroup/train_0.5M_CN](https://huggingface.co/datasets/BelleGroup/train_0.5M_CN)
- Belle dataset of 1 million Chinese ChatGPT commands: [BelleGroup/train_1M_CN](https://huggingface.co/datasets/BelleGroup/train_1M_CN)
- Alpaca dataset of 50,000 English ChatGPT commands: [50k English Stanford Alpaca dataset](https://github.com/tatsu-lab/stanford_alpaca#data-release)
- Alpaca dataset of 20,000 Chinese GPT-4 instructions: [shibing624/alpaca-zh](https://huggingface.co/datasets/shibing624/alpaca-zh)
- Guanaco dataset with 690,000 Chinese instructions (500,000 Belle + 190,000 Guanaco): [Chinese-Vicuna/guanaco_belle_merge_v1.0](https://huggingface.co/datasets/Chinese-Vicuna/guanaco_belle_merge_v1.0)
- 220,000 Chinese medical dialogue datasets (HuatuoGPT project): [FreedomIntelligence/HuatuoGPT-sft-data-v1](https://huggingface.co/datasets/FreedomIntelligence/HuatuoGPT-sft-data-v1)

## ☎️ Contact

- Issue (suggestion)
   : [![GitHub issues](https://img.shields.io/github/issues/shibing624/MedicalGPT.svg)](https://github.com/shibing624/MedicalGPT/issues)
- Email me: xuming: xuming624@qq.com
- WeChat Me: Add me* WeChat ID: xuming624, Remarks: Name-Company Name-NLP* Enter the NLP exchange group.

<img src="https://github.com/shibing624/MedicalGPT/blob/main/docs/wechat.jpeg" width="200" />

## ⚠️ LICENSE

The license agreement for the project code is [The Apache License 2.0](/LICENSE), the code is free for commercial use, and the model weights and data can only be used for research purposes. Please attach MedicalGPT's link and license agreement in the product description.

## 😇 Citation

If you used MedicalGPT in your research, please cite as follows:

```latex
@misc{MedicalGPT,
   title={MedicalGPT: Training Medical GPT Model},
   author={Ming Xu},
   year={2023},
   howpublished={\url{https://github.com/shibing624/MedicalGPT}},
}
```

## 😍 Contribute

The project code is still very rough. If you have improved the code, you are welcome to submit it back to this project. Before submitting, please pay attention to the following two points:

- Add corresponding unit tests in `tests`
- Use `python -m pytest` to run all unit tests to ensure that all unit tests are passed

Then you can submit a PR.

## 💕 Acknowledgements

- [Direct Preference Optimization:Your Language Model is Secretly a Reward Model](https://arxiv.org/pdf/2305.18290.pdf)
- [tloen/alpaca-lora](https://github.com/tloen/alpaca-lora/blob/main/finetune.py)
- [ymcui/Chinese-LLaMA-Alpaca](https://github.com/ymcui/Chinese-LLaMA-Alpaca)

Thanks for their great work!

#### Related Projects
- [shibing624/agentica](https://github.com/shibing624/agentica)：Framework for building LLM Agents, supporting various Agent types, including RAG, online search, Code interpreter, Vibe Coding, Claude Code, Copilot Agent, etc.
