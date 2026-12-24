
import os
import re
import json
import shutil
import tempfile

import numpy as np
import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSeq2SeqLM
)
from underthesea import sent_tokenize
from sklearn.metrics.pairwise import cosine_similarity
from peft import PeftModel


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

app = FastAPI(title="Text Summarization Demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")


# ============================================================
# 2. EXTRACTIVE MODEL: PHOBERT
# ============================================================

EXTRACTIVE_MODEL_NAME = "vinai/phobert-base"

extractive_tokenizer = AutoTokenizer.from_pretrained(
    EXTRACTIVE_MODEL_NAME
)

extractive_model = AutoModel.from_pretrained(
    EXTRACTIVE_MODEL_NAME
).to(device)

extractive_model.eval()


# Experiment 3 configuration
BATCH_SIZE = 16
MAX_INPUT_LENGTH = 256

MMR_LAMBDA = 0.7

COMPRESSION_RATIO = 0.15
MIN_K = 1
MAX_K = 10


# ============================================================
# 3. ABSTRACTIVE MODEL: VIT5 + LORA
# ============================================================

base_model_name = "VietAI/vit5-base"

# Resolve the project root from:
# summarization-demo/backend/app.py
PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)

# Path to the trained ViT5 LoRA adapter
lora_adapter_path = os.path.join(
    PROJECT_ROOT,
    "results",
    "vit5_lora",
    "final_model"
)

print(f"LoRA adapter path: {lora_adapter_path}")

if not os.path.isdir(lora_adapter_path):
    raise FileNotFoundError(
        f"LoRA model directory not found: {lora_adapter_path}"
    )

# Load the original ViT5 tokenizer.
# use_fast=False avoids compatibility issues with tokenizer.json.
abstractive_tokenizer = AutoTokenizer.from_pretrained(
    base_model_name,
    use_fast=False
)

# Load the original ViT5 base model
base_model = AutoModelForSeq2SeqLM.from_pretrained(
    base_model_name
).to(device)


def load_abstractive_model():
    """
    Load the trained ViT5 LoRA adapter.
    Clean incompatible adapter configuration parameters
    before loading the adapter.
    """

    config_file = os.path.join(
        lora_adapter_path,
        "adapter_config.json"
    )

    weights_file = os.path.join(
        lora_adapter_path,
        "adapter_model.safetensors"
    )

    if not os.path.isfile(config_file):
        raise FileNotFoundError(
            f"LoRA configuration not found: {config_file}"
        )

    if not os.path.isfile(weights_file):
        raise FileNotFoundError(
            f"LoRA weights not found: {weights_file}"
        )

    with open(config_file, "r", encoding="utf-8") as f:
        config_data = json.load(f)

    compatible_params = {
        "r": config_data.get("r"),
        "lora_alpha": config_data.get("lora_alpha"),
        "lora_dropout": config_data.get("lora_dropout"),
        "target_modules": config_data.get("target_modules"),
        "bias": config_data.get("bias"),
        "task_type": config_data.get("task_type"),
        "inference_mode": config_data.get("inference_mode", True),
        "base_model_name_or_path": config_data.get(
            "base_model_name_or_path"
        ),
        "peft_type": config_data.get("peft_type"),
        "fan_in_fan_out": config_data.get("fan_in_fan_out", False),
        "init_lora_weights": config_data.get(
            "init_lora_weights", True
        )
    }

    temp_dir = tempfile.mkdtemp(prefix="vit5_lora_")

    try:
        temp_config = os.path.join(
            temp_dir,
            "adapter_config.json"
        )

        with open(temp_config, "w", encoding="utf-8") as f:
            json.dump(compatible_params, f, indent=2)

        shutil.copy2(
            weights_file,
            os.path.join(temp_dir, "adapter_model.safetensors")
        )

        model = PeftModel.from_pretrained(
            base_model,
            temp_dir
        ).to(device)

        model.eval()

        return model

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


abstractive_model = load_abstractive_model()

print("ViT5 + LoRA model loaded successfully.")


# ============================================================
# 4. REQUEST SCHEMA
# ============================================================

class SummarizeRequest(BaseModel):
    text: str
    mode: str
    top_k: Optional[int] = None


# ============================================================
# 5. EXTRACTIVE TEXT PREPROCESSING
# ============================================================

def normalize_text(text):
    """
    Normalize repeated whitespace while preserving
    Vietnamese words and punctuation.
    """

    return re.sub(r"\s+", " ", str(text)).strip()


def document_sentence_vectors(text):
    """
    Normalize the document, split it into sentences,
    and generate PhoBERT sentence embeddings in batches.
    """

    normalized_text = normalize_text(text)

    sentences = [
        sentence.strip()
        for sentence in sent_tokenize(normalized_text)
        if sentence.strip()
    ]

    if not sentences:
        return [], np.empty(
            (0, extractive_model.config.hidden_size),
            dtype=np.float32
        )

    vectors = []

    for start in range(0, len(sentences), BATCH_SIZE):

        batch_sentences = sentences[
            start:start + BATCH_SIZE
        ]

        encoded = extractive_tokenizer(
            batch_sentences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_LENGTH
        ).to(device)

        with torch.inference_mode():
            outputs = extractive_model(**encoded)

            cls_vectors = outputs.last_hidden_state[:, 0, :]

        vectors.append(
            cls_vectors.cpu().numpy()
        )

    sentence_vectors = np.vstack(vectors)

    return sentences, sentence_vectors


# ============================================================
# 6. ADAPTIVE TOP-K SELECTION
# ============================================================

def ratio_top_k(
    sentences,
    compression_ratio=COMPRESSION_RATIO,
    min_k=MIN_K,
    max_k=MAX_K
):
    """
    Calculate the number of selected sentences
    using the adaptive compression-ratio strategy.

    K = ceil(N * compression_ratio)

    K is constrained by min_k, max_k, and sentence count.
    """

    n = len(sentences)

    if n == 0:
        return 0

    k = int(
        np.ceil(n * compression_ratio - 1e-9)
    )

    return min(
        n,
        max(min_k, min(k, max_k))
    )


# ============================================================
# 7. MAXIMUM MARGINAL RELEVANCE (MMR)
# ============================================================

def mmr_summarize(
    sentences,
    sentence_vectors,
    top_k=3,
    lambda_mmr=MMR_LAMBDA
):
    """
    Select representative sentences using MMR.

    Relevance:
        Similarity between each sentence and document vector.

    Redundancy:
        Maximum similarity between a candidate sentence
        and already selected sentences.

    Selected sentences are restored to document order.
    """

    if not sentences:
        return ""

    top_k = max(
        1,
        min(int(top_k), len(sentences))
    )

    document_vector = sentence_vectors.mean(
        axis=0,
        keepdims=True
    )

    relevance = cosine_similarity(
        sentence_vectors,
        document_vector
    ).ravel()

    selected_indices = []

    for _ in range(top_k):

        if not selected_indices:

            next_index = int(
                np.argmax(relevance)
            )

        else:

            remaining = [
                i
                for i in range(len(sentences))
                if i not in selected_indices
            ]

            redundancy = cosine_similarity(
                sentence_vectors[remaining],
                sentence_vectors[selected_indices]
            ).max(axis=1)

            scores = (
                lambda_mmr * relevance[remaining]
                - (1 - lambda_mmr) * redundancy
            )

            next_index = remaining[
                int(np.argmax(scores))
            ]

        selected_indices.append(next_index)

    # Restore original document order
    selected_indices.sort()

    return " ".join(
        sentences[i]
        for i in selected_indices
    )


# ============================================================
# 8. EXTRACTIVE SUMMARIZATION PIPELINE
# ============================================================

def extractive_summarize(text, requested_top_k=None):
    """
    Complete Experiment 3 pipeline:

    1. Whitespace normalization
    2. Underthesea sentence segmentation
    3. Batched PhoBERT sentence embeddings
    4. Adaptive ratio-based Top-K selection
    5. MMR sentence selection
    6. Restore original sentence order

    An explicitly supplied top_k overrides automatic selection.
    """

    sentences, sentence_vectors = document_sentence_vectors(text)

    if not sentences:
        return ""

    if requested_top_k is not None:

        top_k = max(
            1,
            min(int(requested_top_k), len(sentences))
        )

    else:

        top_k = ratio_top_k(sentences)

    return mmr_summarize(
        sentences,
        sentence_vectors,
        top_k=top_k,
        lambda_mmr=MMR_LAMBDA
    )


# ============================================================
# 9. ABSTRACTIVE SUMMARIZATION PIPELINE
# ============================================================

def abstractive_summarize(text):
    """
    Generate a summary using the trained ViT5 + LoRA model.
    Uses the selected G4 decoding configuration.
    """

    inputs = abstractive_tokenizer(
        "summarize: " + text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(device)

    with torch.inference_mode():

        summary_ids = abstractive_model.generate(
            **inputs,
            max_new_tokens=128,
            num_beams=4,
            length_penalty=1.0,
            no_repeat_ngram_size=3,
            early_stopping=True,
            use_cache=True
        )

    return abstractive_tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )


# ============================================================
# 10. SUMMARIZATION API
# ============================================================

@app.post("/summarize")
async def summarize(request: SummarizeRequest):

    if request.mode not in [
        "extractive",
        "abstractive",
        "both"
    ]:
        raise HTTPException(
            status_code=400,
            detail=(
                "Mode must be 'extractive', "
                "'abstractive', or 'both'"
            )
        )

    if not request.text or not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Input text cannot be empty."
        )

    if request.top_k is not None and request.top_k < 1:
        raise HTTPException(
            status_code=400,
            detail="top_k must be greater than or equal to 1."
        )

    result = {}

    try:

        if request.mode in ["extractive", "both"]:

            result["extractive"] = extractive_summarize(
                request.text,
                requested_top_k=request.top_k
            )

        if request.mode in ["abstractive", "both"]:

            result["abstractive"] = abstractive_summarize(
                request.text
            )

        return result

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Summarization failed: {str(e)}"
        )


# ============================================================
# 11. ROOT ENDPOINT
# ============================================================

@app.get("/")
async def root():

    return {
        "message": "Text Summarization Demo API"
    }


# ============================================================
# 12. RUN SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
