# Installation Guide

This guide explains how to set up and run the Vietnamese Text Summarization application locally.

The project consists of two components:

- **Backend:** Python, FastAPI, and pretrained NLP models.
- **Frontend:** React and Vite.

Both components must be running simultaneously to use the application.

## 1. Prerequisites

Install the following software before setting up the project:

| Software | Recommended Version | Purpose |
|---|---|---|
| Python | 3.10.x | Backend environment |
| Node.js | 20 LTS or later | Frontend runtime |
| npm | Included with Node.js | Frontend dependencies |
| Git | Latest stable version | Repository management |

A Hugging Face account is also required to access restricted models, if applicable.

## 2. Clone the Repository

Open a terminal and clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd Vietnamese-Text-Summarization
```

Replace `<YOUR_REPOSITORY_URL>` with the URL of your GitHub repository.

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

### 3.3. Configure Hugging Face Access

The application loads pretrained models from Hugging Face:

- `vinai/phobert-base`
- `VietAI/vit5-base`

Some models may require authentication or access approval.

Log in to Hugging Face:

```bash
huggingface-cli login
```

Follow the terminal instructions to authenticate with your own Hugging Face access token.

Do not upload access tokens or other credentials to the repository.

### 3.4. Configure the LoRA Checkpoint Path

The abstractive summarization model uses a locally stored LoRA adapter.

The checkpoint is included in the project at:

```text
results/
└── t5_new_lora/
    └── checkpoint-1865/
        ├── adapter_config.json
        ├── adapter_model.safetensors
        └── tokenizer files
```

Open:

```text
summarization-demo/backend/app.py
```

Find the `lora_adapter_path` variable and update its value to the absolute path of the `checkpoint-1865` directory on your computer.

For example:

```python
lora_adapter_path = r"C:\path\to\Vietnamese-Text-Summarization\results\t5_new_lora\checkpoint-1865"
```

Make sure the directory contains `adapter_config.json` and `adapter_model.safetensors`.

## 4. Run the Backend

Make sure the virtual environment is activated and the terminal is still in:

```text
summarization-demo/backend
```

Start the FastAPI server:

```bash
uvicorn app:app --reload
```

When the server starts successfully, the API is available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

The first startup may take longer because pretrained models need to be downloaded and loaded into memory.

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
4. For extractive summarization, optionally configure the number of selected sentences.
5. Click the summarize button.
6. View and copy the generated summaries.

The application supports three modes:

| Mode | Description |
|---|---|
| Extractive | Selects important sentences from the original document using PhoBERT and MMR. |
| Abstractive | Generates a new summary using ViT5 with the LoRA adapter. |
| Both | Runs both methods independently and returns their results for comparison. |

## 7. Troubleshooting

### Backend Cannot Load the LoRA Adapter

Check the following:

- The `lora_adapter_path` in `app.py` points to the correct directory.
- The checkpoint contains `adapter_config.json` and `adapter_model.safetensors`.
- The required Python dependencies are installed.

### Hugging Face Authentication Error

Make sure you have logged in using your own Hugging Face account and have access to the required model repositories.

### Frontend Cannot Connect to the Backend

Verify that:

- The FastAPI server is running.
- The backend is accessible at `http://localhost:8000`.
- The frontend API request URL matches the backend address.

### Model Loading or Inference Is Slow

Model loading and summarization may take considerable time on CPU-only systems. Ensure that sufficient RAM is available and allow the models to finish loading before sending requests.

### Dependency Installation Errors

Check the Python and Node.js versions, activate the correct Python virtual environment, and reinstall the dependencies if necessary.

## 8. Notes

- The backend and frontend must run in separate terminal sessions.
- Pretrained model files are downloaded from Hugging Face when required.
- The LoRA adapter checkpoint is stored locally in the repository.
- The application is an academic experimental prototype and is not intended for production deployment.