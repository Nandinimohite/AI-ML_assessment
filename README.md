# Intelligent OCR System Using Open-Source LLM

An AI-powered document processing pipeline that extracts text from document images, corrects OCR errors, classifies the document type, extracts structured fields into JSON, and validates the extracted data — built entirely with open-source OCR and LLM tools (no proprietary APIs).

## Features

- **Image Preprocessing**: Grayscale conversion, CLAHE contrast enhancement, denoising, adaptive thresholding, and automatic deskewing (OpenCV)
- **OCR Extraction**: Text extraction with per-line confidence scores and bounding boxes (EasyOCR)
- **LLM-Powered Understanding**: OCR error correction, document classification, and structured field extraction in a single call (Qwen2.5-7B-Instruct via Hugging Face)
- **Validation**: Rule-based regex validation for email, phone, PAN, Aadhaar (format-only), GST, and date fields
- **Interactive UI**: Streamlit app with image comparison, text extraction view, classification results, validation summary, JSON/CSV export, and a document Q&A tab

## Tech Stack

| Component | Technology |
|---|---|
| Preprocessing | OpenCV |
| OCR | EasyOCR |
| LLM | Qwen2.5-7B-Instruct (open-weight, via Hugging Face Inference Providers) |
| Validation | Python `re` (regex) |
| Frontend | Streamlit |

## Project Structure

```
AI_Assesment/
├── src/
│   ├── preprocessing.py      # Image preprocessing pipeline
│   ├── ocr_engine.py         # EasyOCR text extraction
│   ├── llm_extractor.py      # LLM correction + classification + extraction
│   ├── validator.py          # Regex-based field validation
│   └── app.py                # Streamlit application
├── sample_inputs/             # Sample test documents
├── outputs/                   # Generated JSON/CSV exports
├── docs/
│   └── Technical_Report.docx  # Detailed technical report
├── requirements.txt
├── .env.example                # Template for required environment variable
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd AI_Assesment
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Activate it:
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your Hugging Face token

This project uses Hugging Face's free Inference Providers to call an open-source LLM (Qwen2.5-7B-Instruct). You need a free token:

1. Create a free account at [huggingface.co/join](https://huggingface.co/join)
2. Generate a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (Read access is sufficient)
3. Create a `.env` file in the project root (copy `.env.example` and rename it):

```
HF_TOKEN=hf_your_actual_token_here
```

## Running the Application

```bash
streamlit run src/app.py
```

This opens the app in your browser at `http://localhost:8501`.

**First run note**: EasyOCR downloads its model weights (~100MB) on first use, which takes 1–2 minutes. Subsequent runs are fast since the model is cached locally.

### Usage

1. Upload a document image (JPG, PNG, or BMP) from the sidebar
2. Click **Run Pipeline**
3. View results across five tabs:
   - **Images**: original vs. preprocessed image
   - **Text Extraction**: raw OCR text vs. LLM-corrected text, with confidence scores
   - **Classification & JSON**: detected document type and extracted structured fields
   - **Validation**: per-field validation status with JSON/CSV export
   - **Ask a Question**: free-text Q&A about the document content

## Running Individual Modules (for testing)

Each module can be tested independently from the command line:

```bash
# Test preprocessing only
python src/preprocessing.py sample_inputs/your_image.jpg

# Test OCR only (includes preprocessing)
python src/ocr_engine.py sample_inputs/your_image.jpg

# Test LLM extraction only (uses a built-in sample if no argument given)
python src/llm_extractor.py

# Test validation only (uses built-in sample data)
python src/validator.py
```

## Important Notes & Limitations

- **Open-source compliance**: No proprietary APIs (OpenAI, Gemini, Claude) or paid OCR services are used anywhere in this project, per task requirements.
- **LLM hosting**: Qwen2.5-7B-Instruct is an open-weight model accessed via Hugging Face's hosted inference endpoint rather than run locally, since local inference would require a GPU with significant VRAM. The model itself is open-source regardless of hosting.
- **Aadhaar validation**: Format-only (12-digit structure check). This does not verify against the actual UIDAI database, which would require official government API access not available for this project.
- **Internet required**: Both EasyOCR (first run, for model download) and the LLM extraction step require an active internet connection.
- **LLM output reliability**: A parsing fallback handles cases where the LLM doesn't return perfectly formatted JSON, so the app degrades gracefully rather than crashing.

## Author

Nandini Mohite
GitHub: [github.com/Nandinimohite](https://github.com/Nandinimohite)
