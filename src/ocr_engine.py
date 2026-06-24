import easyocr
import numpy as np


class OCREngine:
    def __init__(self, languages=None, use_gpu=False):
        if languages is None:
            languages = ["en"]
        self.reader = easyocr.Reader(languages, gpu=use_gpu)

    def extract_text(self, image: np.ndarray) -> dict:
        results = self.reader.readtext(image)

        lines = []
        confidences = []

        for bbox, text, confidence in results:
            lines.append({
                "text": text,
                "confidence": round(float(confidence), 4),
                "bbox": [[int(p[0]), int(p[1])] for p in bbox],
            })
            confidences.append(confidence)

        full_text = "\n".join([line["text"] for line in lines])
        avg_confidence = round(float(np.mean(confidences)), 4) if confidences else 0.0

        return {
            "full_text": full_text,
            "lines": lines,
            "average_confidence": avg_confidence,
            "num_lines_detected": len(lines),
        }


if __name__ == "__main__":
    import sys
    import json
    sys.path.append(".")
    from src.preprocessing import preprocess_pipeline

    if len(sys.argv) < 2:
        print("Usage: python ocr_engine.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    print("Step 1: Preprocessing image")
    preprocessed = preprocess_pipeline(image_path)

    print("Step 2: Loading EasyOCR model (first run downloads weights, ~1-2 min)")
    engine = OCREngine()

    print("Step 3: Running OCR")
    result = engine.extract_text(preprocessed)

    print("\n OCR RESULT ")
    print(json.dumps(result, indent=2))
