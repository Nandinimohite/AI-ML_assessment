import os
import json
import re
from huggingface_hub import InferenceClient
from dotenv import load_dotenv


load_dotenv()


MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM_PROMPT = """You are an expert document analysis assistant. You will be given
raw OCR text extracted from a document image. The text may contain OCR errors
(misread characters, broken words, missing spaces).

Your job:
1. Correct obvious OCR errors using context (e.g. "lnvoice" -> "Invoice", "O" vs "0" confusion).
2. Classify the document into exactly ONE of these categories:
   Invoice, Receipt, Resume, Aadhaar Card, PAN Card, Driving License, Passport, Bank Statement, Other
3. Extract relevant fields based on the document type into a JSON object.
   Common fields to look for if present: document_title, name, date, invoice_number,
   total_amount, address, phone_number, email, pan_number, aadhaar_number, gst_number.
   Only include fields that are actually present in the text - do not invent data.

Respond with ONLY a valid JSON object in this exact structure, and nothing else
(no markdown fences, no explanation):

{
  "corrected_text": "...",
  "document_type": "...",
  "classification_confidence": 0.0,
  "extracted_fields": {
    "field_name": "value"
  }
}
"""


class LLMExtractor:
    def __init__(self, hf_token: str = None, model: str = MODEL_NAME):
        token = hf_token or os.environ.get("HF_TOKEN")
        if not token:
            raise ValueError(
                "No Hugging Face token found. Set the HF_TOKEN environment "
                "variable or pass hf_token explicitly. Get a free token at "
                "https://huggingface.co/settings/tokens"
            )
        self.client = InferenceClient(token=token)
        self.model = model

    def process(self, raw_ocr_text: str) -> dict:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Raw OCR text:\n\n{raw_ocr_text}"},
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.1,
            max_tokens=1000,
        )

        raw_output = response.choices[0].message.content
        return self._parse_json_response(raw_output, raw_ocr_text)

    def _parse_json_response(self, raw_output: str, fallback_text: str) -> dict:
        cleaned = raw_output.strip()
        cleaned = re.sub(r"^```json\s*", "", cleaned)
        cleaned = re.sub(r"^```\s*", "", cleaned)
        cleaned = re.sub(r"```\s*$", "", cleaned)

        try:
            parsed = json.loads(cleaned)
            return parsed
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass


            return {
                "corrected_text": fallback_text,
                "document_type": "Other",
                "classification_confidence": 0.0,
                "extracted_fields": {},
                "_warning": "LLM response could not be parsed as JSON. Showing raw OCR text instead.",
            }


if __name__ == "__main__":
    import sys

    sample_text = sys.argv[1] if len(sys.argv) > 1 else """
    lNVOICE N0: INV-2026-00451
    Date: 15/06/2026
    Bill To: Rohan Sharma
    Email: rohan.sharrna@gmail.com
    Phone: 9876543210
    Total Amount: Rs 12,500.00
    """

    print("Sending OCR text to LLM for correction with extraction...")
    extractor = LLMExtractor()
    result = extractor.process(sample_text)
    print("\n LLM RESULT ")
    print(json.dumps(result, indent=2))
