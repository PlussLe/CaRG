#!/bin/bash

# Prompt 版本，可选: v1, v2, ...
PROMPT_VERSION="v2"

python build_data.py \
    --input   \
    --output  \
    --base_url  \
    --model gemini-3.1-pro-preview \
    --temperature 0.6 \
    --max_tokens 4096 \
    --workers 3 \
    --retries 20 \
    --prompt_version "${PROMPT_VERSION}"
