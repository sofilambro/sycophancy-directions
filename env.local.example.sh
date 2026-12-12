# Copy to env.local.sh and adapt. env.local.sh is ignored by git; never put secrets in versioned files.
# Optional: where Hugging Face stores model weights (~6.5 GB for Llama-3.2-3B-Instruct) and datasets.
# export HF_HUB_CACHE=/path/to/large/disk/hf/hub
# export HF_DATASETS_CACHE=/path/to/large/disk/hf/datasets
# Optional: activation caches written by steps 3 and 7 (re-creatable; default: <repo>/cache/acts).
# export MS_ACT_DIR=/path/to/large/disk/acts
# Gated model access: run `huggingface-cli login` (token stored outside the repo), or point to a token file:
# export HF_TOKEN_PATH=$HOME/.cache/huggingface/token
