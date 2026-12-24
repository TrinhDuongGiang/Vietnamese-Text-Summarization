# Installation Guide

This guide explains how to install, configure, and run the Vietnamese Text Summarization application locally.

The project consists of two main components:

- **Backend:** Python, FastAPI, and pretrained NLP models.
- **Frontend:** React and Vite.

Both components must be running simultaneously to use the application.

## 1. Prerequisites

Install the following software before setting up the project:

| Software | Recommended Version | Purpose |
|---|---|---|
| Python | 3.10 or later | Backend environment |
| Node.js | 20 LTS or later | Frontend runtime |
| npm | Included with Node.js | Frontend dependencies |
| Git | Latest stable version | Repository management |

A Hugging Face account may be required if authentication is requested when downloading models.

## 2. Clone the Repository

Open a terminal and clone the repository:

```bash
git clone https://github.com/TrinhDuongGiang/Vietnamese-Text-Summarization.git
cd Vietnamese-Text-Summarization
```

## 3. Backend Setup

### 3.1. Create a Virtual Environment

Navigate to the backend directory:

```bash
cd summarization-demo/backend
```

Create a Python virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

On macOS or Linux:

```bash
source venv/bin/activate
```

### 3.2. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

The backend uses FastAPI, Uvicorn, PyTorch, Transformers, PEFT, Underthesea, NumPy, and Scikit-learn.

If SentencePiece is missing, install it using:

```bash
python -m pip install sentencepiece
```

### 3.3. Configure Hugging Face Access

The backend downloads the following pretrained models from Hugging Face:

- `vinai/phobert-base`
- `VietAI/vit5-base`

These models are loaded automatically when the backend starts.

If Hugging Face authentication is required, log in using:

```bash
huggingface-cli login
```

Follow the terminal instructions to authenticate with your access token.

Do not upload access tokens or other credentials to the repository.

### 3.4. Configure the Trained LoRA Adapter

The abstractive summarization model uses a trained LoRA adapter stored locally in the project.

The expected directory structure is:

```text
Vietnamese-Text-Summarization/
│
├── results/
│   └── vit5_lora/
│       └── final_model/
│           ├── adapter_config.json
│           └── adapter_model.safetensors
│
└── summarization-demo/
    └── backend/
        └── app.py
```

Make sure the `final_model` directory and both required files are available before starting the backend.

The backend automatically determines the project root and constructs the adapter path:

```python
lora_adapter_path = os.path.join(
    PROJECT_ROOT,
    "results",
    "vit5_lora",
    "final_model"
)
```

Therefore, no manual path modification is required when the project follows the expected directory structure.

The original `VietAI/vit5-base` model is loaded separately, and the trained LoRA adapter is applied to it.

**Important:** The final LoRA adapter must be available locally. If it is not included in the GitHub repository, download it separately and place it in `results/vit5_lora/final_model/` before running the backend.

Older training checkpoints are not required for normal inference when the final adapter is available. They only need to be retained if further training or checkpoint recovery is necessary.

## 4. Run the Backend

Make sure the virtual environment is activated and the terminal is in:

```text
summarization-demo/backend
```

Start the FastAPI server:

```bash
python -m uvicorn app:app --reload
```

When the server starts successfully, the API is available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

The first startup may take longer because the pretrained models need to be downloaded and loaded into memory.

Wait until the terminal displays:

```text
ViT5 + LoRA model loaded successfully.
```

Keep this terminal running while using the application.

## 5. Frontend Setup

Open a second terminal.

Navigate to the frontend directory from the project root:

```bash
cd summarization-demo/frontend
```

Install the frontend dependencies:

```bash
npm install
```

Start the Vite development server:

```bash
npm run dev
```

Vite will display a local development URL, usually:

```text
http://localhost:5173
```

Open this address in a web browser to access the application.

Keep the frontend terminal running as well.

## 6. Using the Application

Once both backend and frontend servers are running:

1. Open the frontend URL in your browser.
2. Enter the Vietnamese text to be summarized.
3. Select a summarization method.
4. Click the summarize button.
5. View and copy the generated summaries.

The application supports three summarization modes:

| Mode | Description |
|---|---|
| Extractive | Selects important sentences from the original document using PhoBERT, cosine similarity, and Maximum Marginal Relevance (MMR). |
| Abstractive | Generates a new summary using the fine-tuned ViT5 model with the trained LoRA adapter. |
| Both | Runs both summarization methods independently and displays their results for comparison. |

### 6.1. Adaptive Top-K Selection

The extractive method automatically determines the number of sentences to select based on the input document length.

The calculation is:

\[
K = \lceil N \times 0.15 \rceil
\]

Where:

- \(N\) is the total number of sentences in the input document.
- \(K\) is the number of selected sentences.

The result is constrained by the following settings:

- Minimum number of selected sentences: 1.
- Maximum number of selected sentences: 10.
- The selected number cannot exceed the total number of input sentences.

Users do not need to configure Top-K manually through the application interface.

## 7. Troubleshooting

### 7.1. Backend Cannot Load the LoRA Adapter

Check the following:

- The `results/vit5_lora/final_model` directory exists.
- The directory contains `adapter_config.json` and `adapter_model.safetensors`.
- The project follows the expected directory structure.
- The required Python dependencies are installed.

### 7.2. Hugging Face Authentication Error

Make sure you have authenticated using your own Hugging Face account if authentication is required.

Also check that the required model repositories are accessible.

### 7.3. SentencePiece Import Error

If the tokenizer reports that SentencePiece is missing, run:

```bash
python -m pip install sentencepiece
```

Restart the backend after installation.

### 7.4. Frontend Cannot Connect to the Backend

Verify that:

- The FastAPI server is running.
- The backend is accessible at `http://127.0.0.1:8000`.
- The API request URL configured in the frontend matches the backend address.

### 7.5. Model Loading or Inference Is Slow

Model loading and summarization may take considerable time on CPU-only systems.

The backend automatically uses CUDA when PyTorch detects an available CUDA device. Otherwise, it uses the CPU.

Ensure that sufficient RAM is available and allow the models to finish loading before sending requests.

### 7.6. Dependency Installation Errors

Check the installed Python and Node.js versions, activate the correct virtual environment, and reinstall the dependencies if necessary.

## 8. Notes

- The backend and frontend must run in separate terminal sessions.
- Pretrained model files are downloaded from Hugging Face when required.
- The trained LoRA adapter must be available locally at `results/vit5_lora/final_model`.
- Older training checkpoints are not required for normal application inference.
- Extractive summarization uses automatic Adaptive Top-K selection by default.
- The application is an academic experimental prototype and is not intended for production deployment.
