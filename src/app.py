import os
import sys
import json
import io

import streamlit as st
import numpy as np
import cv2
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import preprocess_pipeline_from_array
from src.ocr_engine import OCREngine
from src.llm_extractor import LLMExtractor
from src.validator import validate_extracted_fields


st.set_page_config(
    page_title="OCR System(Assesment)",
    page_icon="📄",
    layout="wide",
)



@st.cache_resource
def load_ocr_engine():
    return OCREngine()


@st.cache_resource
def load_llm_extractor():
    token = os.environ.get("HF_TOKEN")
    if not token:
        return None
    return LLMExtractor(hf_token=token)


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    rgb_array = np.array(pil_image.convert("RGB"))
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    return bgr_array


def run_pipeline(image_bytes: bytes):
    pil_image = Image.open(io.BytesIO(image_bytes))             #python image library
    cv2_image = pil_to_cv2(pil_image)


    with st.spinner("Step 1/4: Preprocessing Image"):
        preprocessed = preprocess_pipeline_from_array(cv2_image)


    with st.spinner("Step 2/4: Running OCR (EasyOCR)"):
        ocr_engine = load_ocr_engine()
        ocr_result = ocr_engine.extract_text(preprocessed)


    llm_extractor = load_llm_extractor()
    if llm_extractor is None:
        st.error(
            "HF_TOKEN not found. Set it as an environment variable before "
            "launching Streamlit, e.g.:\n"
            "export HF_TOKEN=hf_your_token_here\n"
        )
        st.stop()

    with st.spinner("Step 3/4: Sending text to LLM Extractor for correction & extraction"):
        llm_result = llm_extractor.process(ocr_result["full_text"])


    with st.spinner("Step 4/4: Validating extracted fields"):
        extracted_fields = llm_result.get("extracted_fields", {})
        validation_result = validate_extracted_fields(extracted_fields)

    st.session_state["pil_image"] = pil_image
    st.session_state["preprocessed"] = preprocessed
    st.session_state["ocr_result"] = ocr_result
    st.session_state["llm_result"] = llm_result
    st.session_state["validation_result"] = validation_result
    st.session_state["pipeline_complete"] = True




st.title("OCR System(Assessment)")
st.caption("Open-source OCR and LLM document understanding pipeline")


with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader(
        "Choose an image", type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_file is not None:
        if st.button("Run Pipeline", type="primary", use_container_width=True):
            run_pipeline(uploaded_file.getvalue())

    st.divider()
    st.caption(
        "Pipeline: Preprocessing → EasyOCR → Open-source LLM "
        "(Qwen2.5-7B via Hugging Face) → Validation"
    )

if not st.session_state.get("pipeline_complete"):
    st.info("Upload a document image and click Run Pipeline in the sidebar to begin.")
    st.stop()


pil_image = st.session_state["pil_image"]
preprocessed = st.session_state["preprocessed"]
ocr_result = st.session_state["ocr_result"]
llm_result = st.session_state["llm_result"]
validation_result = st.session_state["validation_result"]

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Images", "Text Extraction", "Classification & JSON", "Validation", "Ask a Question"]
)


with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(pil_image, use_container_width=True)
    with col2:
        st.subheader("Preprocessed Image (sent to OCR)")
        st.image(preprocessed, use_container_width=True, clamp=True)


with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Extracted OCR Text (raw)")
        st.text_area("Raw OCR output", ocr_result["full_text"], height=300, label_visibility="collapsed")
        st.metric("Average OCR Confidence", f"{ocr_result['average_confidence']*100:.1f}%")
        st.metric("Lines Detected", ocr_result["num_lines_detected"])

    with col2:
        st.subheader("Corrected Text (LLM-cleaned)")
        st.text_area(
            "Corrected Text",
            llm_result.get("corrected_text", ""),
            height=300,
            label_visibility="collapsed",
        )

    with st.expander("Per-line confidence scores"):
        for line in ocr_result["lines"]:
            conf = line["confidence"]
            color = "High" if conf > 0.8 else ("Medium" if conf > 0.5 else "Low")
            st.write(f"{color} `{conf*100:.1f}%` — {line['text']}")


with tab3:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Document Classification")
        doc_type = llm_result.get("document_type", "Unknown")
        st.success(f"{doc_type}")
        conf = llm_result.get("classification_confidence", None)
        if conf is not None:
            st.metric("Classification Confidence", f"{conf*100:.1f}%")

    with col2:
        st.subheader("Extracted Structured JSON")
        st.json(llm_result.get("extracted_fields", {}))

    if "_warning" in llm_result:
        st.warning(llm_result["_warning"])

    st.divider()
    st.subheader("Full LLM Response")
    st.json(llm_result)


with tab4:
    summary = validation_result["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Fields", summary["total_fields"])
    c2.metric("Valid", summary["valid"])
    c3.metric("Invalid", summary["invalid"])
    c4.metric("No Rule", summary["no_rule"])

    st.divider()
    for field_name, result in validation_result["field_results"].items():
        status = result["status"]
        icon = {"valid": "Pass", "invalid": "Fail", "no_rule": "No Validation", "empty": "Missing"}.get(status, "Unexpected Status")
        st.write(f"{icon} {field_name}: `{result['value']}` — {result['message']}")

    st.divider()
    export_col1, export_col2 = st.columns(2)
    with export_col1:
        full_export = {
            "document_type": llm_result.get("document_type"),
            "extracted_fields": llm_result.get("extracted_fields", {}),
            "validation": validation_result,
        }
        st.download_button(
            "Download as JSON",
            data=json.dumps(full_export, indent=2),
            file_name="extracted_data.json",
            mime="application/json",
        )
    with export_col2:
        import csv
        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["Field", "Value", "Validation Status"])
        for field_name, result in validation_result["field_results"].items():
            writer.writerow([field_name, result["value"], result["status"]])
        st.download_button(
            "Download as CSV",
            data=csv_buffer.getvalue(),
            file_name="extracted_data.csv",
            mime="text/csv",
        )


with tab5:
    st.subheader("Ask a question about this document")
    user_question = st.text_input("e.g. What is the total amount? Who is the sender?")

    if st.button("Ask") and user_question.strip():
        llm_extractor = load_llm_extractor()
        with st.spinner("Thinking"):
            qa_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant answering questions about a document. "
                        "Use ONLY the document text below to answer. If the answer is not "
                        "present in the text, say so clearly instead of guessing."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Document text:\n{llm_result.get('corrected_text', '')}\n\n"
                        f"Question: {user_question}"
                    ),
                },
            ]
            response = llm_extractor.client.chat.completions.create(
                model=llm_extractor.model,
                messages=qa_messages,
                temperature=0.2,
                max_tokens=300,
            )
            answer = response.choices[0].message.content
            st.session_state["last_qa"] = (user_question, answer)

    if "last_qa" in st.session_state:
        q, a = st.session_state["last_qa"]
        st.markdown(f"Q: {q}")
        st.markdown(f"A: {a}")
