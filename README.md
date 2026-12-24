# Vietnamese Text Summarization

A web-based application for Vietnamese text summarization using extractive and abstractive approaches. The project combines PhoBERT-based sentence selection with a fine-tuned ViT5 model to generate summaries through a simple web interface.

**Repository:** [TrinhDuongGiang/Vietnamese-Text-Summarization](https://github.com/TrinhDuongGiang/Vietnamese-Text-Summarization)

## Overview

The project explores two approaches to automatic Vietnamese text summarization:

- **Extractive Summarization:** Identifies and selects important sentences from the original document.
- **Abstractive Summarization:** Generates a shorter version of the input text using a fine-tuned sequence-to-sequence language model.

The application allows users to run either method independently or compare both outputs using the same input document.

## Features

- Vietnamese text summarization using extractive and abstractive approaches.
- Extractive summarization with PhoBERT sentence embeddings and MMR.
- Automatic Adaptive Top-K sentence selection based on document length.
- Abstractive summarization using ViT5-base fine-tuned with LoRA.
- Combined mode for comparing extractive and abstractive results.
- Web interface for entering text, viewing summaries, and copying results.

## Summarization Methods

### 1. Extractive Summarization

The extractive approach uses `vinai/phobert-base` to generate sentence representations and Maximum Marginal Relevance (MMR) to select informative and less redundant sentences.

The processing pipeline consists of:

1. Normalize the input text.
2. Split the document into sentences using Underthesea.
3. Generate sentence embeddings using PhoBERT.
4. Calculate sentence relevance using cosine similarity.
5. Apply MMR to balance relevance and redundancy.
6. Restore the original sentence order and combine the selected sentences.

The number of selected sentences is determined automatically using Adaptive Top-K:

\[
K = \lceil N \times 0.15 \rceil
\]

Where \(N\) represents the total number of input sentences. The selected number is constrained to a minimum of 1 and a maximum of 10 sentences, without exceeding the document's sentence count.

### 2. Abstractive Summarization

The abstractive approach uses `VietAI/vit5-base`, fine-tuned with Low-Rank Adaptation (LoRA).

The trained LoRA adapter is loaded onto the original ViT5 model during backend initialization. The model then generates a new summary based on the input document rather than selecting sentences directly from the source.

The final generation configuration uses beam search with the selected decoding parameters from the generation optimization experiment.

### 3. Combined Comparison

The combined mode runs both summarization methods independently on the same input text and returns both outputs.

This allows users to compare sentence-based extraction with neural text generation.

## System Architecture

The application follows a client-server architecture with two main components.

**Backend**
- Python and FastAPI.
- PhoBERT for extractive sentence representations.
- ViT5-base with the trained LoRA adapter for abstractive generation.
- Underthesea for sentence segmentation.
- REST API for processing summarization requests.

**Frontend**
- React and Vite.
- Provides the text input and summarization mode selection.
- Sends requests to the backend using Axios.
- Displays and supports copying generated summaries.

## Technologies Used

| Component | Technologies |
|---|---|
| Programming Languages | Python, JavaScript |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Pretrained Models | PhoBERT, ViT5-base |
| Fine-tuning | LoRA |
| Extractive Algorithm | Maximum Marginal Relevance (MMR) |
| NLP Processing | Transformers, Underthesea |
| Machine Learning | PyTorch, PEFT, Scikit-learn |
| Data Processing | NumPy |
| API Communication | Axios |

## Dataset

The project uses the Vietnamese summarization dataset available on Hugging Face:

[OpenHust/vietnamese-summarization](https://huggingface.co/datasets/OpenHust/vietnamese-summarization)

The dataset is used for abstractive model fine-tuning, validation, and evaluation. Extractive summarization experiments also use the dataset to investigate sentence selection and summarization performance.

## Project Structure

```text
Vietnamese-Text-Summarization/
│
├── results/
│   └── vit5_lora/
│       └── final_model/
│           ├── adapter_config.json
│           └── adapter_model.safetensors
│
├── summarization-demo/
│   ├── backend/
│   │   ├── app.py
│   │   └── requirements.txt
│   │
│   └── frontend/
│       ├── public/
│       ├── src/
│       ├── package.json
│       └── vite.config.js
│
├── 01_extractive_summarization_final.ipynb
├── 02_abstractive_summarization_final.ipynb
├── documents.txt
├── INSTALLATION_GUIDE.md
└── README.md
```

The `results/vit5_lora/final_model` directory contains the trained LoRA adapter required for abstractive inference. The original ViT5-base model is downloaded from Hugging Face when needed.

## API

The backend exposes a REST API endpoint for summarization:

**Endpoint:** `POST /summarize`

Example request:

```json
{
  "text": "Your Vietnamese input text goes here.",
  "mode": "both"
}
```

### Request Parameters

| Parameter | Type | Description |
|---|---|---|
| `text` | String | Vietnamese input document. |
| `mode` | String | Summarization mode: `extractive`, `abstractive`, or `both`. |
| `top_k` | Integer (optional) | Overrides automatic sentence selection for extractive summarization when explicitly provided. |

When `top_k` is omitted, the backend automatically determines the number of selected sentences using Adaptive Top-K.

The API also provides interactive documentation at `/docs` when the backend is running.

## Experiments and Evaluation

The project includes two Jupyter notebooks:

- **`01_extractive_summarization_final.ipynb`:** Implements and evaluates extractive summarization using PhoBERT, cosine similarity, and MMR.
- **`02_abstractive_summarization_final.ipynb`:** Covers ViT5 fine-tuning with LoRA, generation optimization, input length analysis, and final evaluation.

The experiments investigate sentence selection, model fine-tuning, decoding configurations, and summarization performance.

The evaluation uses the following metrics:

| Metric | Description |
|---|---|
| ROUGE-1 | Measures unigram overlap between generated and reference summaries. |
| ROUGE-2 | Measures bigram overlap. |
| ROUGE-L | Measures the longest common subsequence overlap. |
| SacreBLEU | Measures n-gram translation-style similarity. |
| BERTScore | Measures semantic similarity using contextual embeddings. |

These metrics provide complementary views of summary quality. They do not independently guarantee factual correctness or complete information coverage.

## Limitations

- Model inference can be time-consuming in CPU-only environments.
- Long input documents may be truncated according to the model's maximum input length.
- Abstractive generation may produce repetitive, incomplete, or factually inconsistent information.
- Evaluation metrics measure textual or semantic similarity rather than factual accuracy.
- Experimental results may vary depending on hardware and runtime conditions.

## Future Improvements

- Explore additional Vietnamese pretrained language models.
- Improve factual consistency and information coverage.
- Investigate hybrid extractive-abstractive summarization.
- Evaluate performance across multiple random seeds.
- Incorporate human evaluation to complement automatic metrics.

## Installation and Usage

For prerequisites, environment setup, dependency installation, model configuration, and instructions for running the backend and frontend, see:

[**INSTALLATION_GUIDE.md**](INSTALLATION_GUIDE.md)

## License

This project is developed for academic and educational purposes.
