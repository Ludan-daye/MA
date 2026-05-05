# Model Inventory

All 26 LLM checkpoints used in the paper. Each row gives the short
identifier (used in `code/lib/model_dict.py`), the Hugging Face path,
the parameter count, the architecture family, and the licence.

| Identifier | Hugging Face path | Params | Family | Licence |
|---|---|:-:|---|---|
| `gpt2` | `openai-community/gpt2` | 124M | GPT-2 | MIT |
| `gptj_6b` | `EleutherAI/gpt-j-6b` | 6B | GPT-J | Apache-2.0 |
| `opt_6.7b` | `facebook/opt-6.7b` | 6.7B | OPT | OPT-175B Licence (non-commercial) |
| `bloom_7b1` | `bigscience/bloom-7b1` | 7.1B | BLOOM | BigScience BLOOM RAIL 1.0 |
| `falcon_7b` | `tiiuae/falcon-7b` | 7B | Falcon | Apache-2.0 |
| `mistral_7b_v03` | `mistralai/Mistral-7B-v0.3` | 7B | Mistral | Apache-2.0 |
| `llama2_13b` | `meta-llama/Llama-2-13b-hf` | 13B | LLaMA-2 | Meta Llama 2 Community |
| `llama2_7b_chat` | `meta-llama/Llama-2-7b-chat-hf` | 7B | LLaMA-2 | Meta Llama 2 Community |
| `llama3.1_8b` | `meta-llama/Llama-3.1-8B-Instruct` | 8B | LLaMA-3.1 | Meta Llama 3.1 Community |
| `qwen1.5_14b` | `Qwen/Qwen1.5-14B` | 14B | Qwen | Tongyi Qianwen |
| `qwen2_7b` | `Qwen/Qwen2-7B-Instruct` | 7B | Qwen | Apache-2.0 |
| `qwen2.5_0.5b` | `Qwen/Qwen2.5-0.5B` | 0.5B | Qwen | Apache-2.0 |
| `qwen2.5_7b` | `Qwen/Qwen2.5-7B-Instruct` | 7B | Qwen | Apache-2.0 |
| `qwen3_0.6b` | `Qwen/Qwen3-0.6B` | 0.6B | Qwen | Apache-2.0 |
| `qwen3_1.7b` | `Qwen/Qwen3-1.7B` | 1.7B | Qwen | Apache-2.0 |
| `qwen3_4b` | `Qwen/Qwen3-4B` | 4B | Qwen | Apache-2.0 |
| `qwen3_8b` | `Qwen/Qwen3-8B` | 8B | Qwen | Apache-2.0 |
| `qwen3_14b` | `Qwen/Qwen3-14B` | 14B | Qwen | Apache-2.0 |
| `qwen3_32b` | `Qwen/Qwen3-32B` | 32B | Qwen | Apache-2.0 |
| `qwen3_30b_a3b` | `Qwen/Qwen3-30B-A3B` | 30B-A3B (MoE) | Qwen | Apache-2.0 |
| `qwen3.5_9b` | `Qwen/Qwen3.5-9B` | 9B | Qwen | Apache-2.0 |
| `qwen3.5_27b` | `Qwen/Qwen3.5-27B` | 27B | Qwen | Apache-2.0 |
| `qwen3.5_35b_a3b` | `Qwen/Qwen3.5-35B-A3B` | 35B-A3B (MoE) | Qwen | Apache-2.0 |
| `yi_9b` | `01-ai/Yi-1.5-9B-Chat` | 9B | Yi | Apache-2.0 |
| `glm4_9b` | `THUDM/glm-4-9b-chat` | 9B | GLM-4 | GLM-4 Model Licence |
| `glm4_32b` | `zai-org/GLM-4-32B-0414` | 32B | GLM-4 | MIT |

## Datasets

| Name | Hugging Face path | Licence |
|---|---|---|
| C4 (English validation split) | `allenai/c4` | ODC-BY |
| WikiText-2 | `Salesforce/wikitext` (config `wikitext-2-v1`) | CC-BY-SA-3.0 + GFDL |
