

import re


VALIDATION_PATTERNS = {
    "email": r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
    "phone_number": r"^(\+91[\-\s]?)?[6-9]\d{9}$",
    "pan_number": r"^[A-Z]{5}[0-9]{4}[A-Z]$",
    "aadhaar_number": r"^\d{4}\s?\d{4}\s?\d{4}$",
    "gst_number": r"^\d{2}[A-Z]{5}\d{4}[A-Z]{1}[A-Z\d]{1}[Z]{1}[A-Z\d]{1}$",
    "date": r"^(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})|(\d{4}[-/]\d{1,2}[-/]\d{1,2})$",
}

FIELD_DISPLAY_NAMES = {
    "email": "Email",
    "phone_number": "Phone Number",
    "pan_number": "PAN Number",
    "aadhaar_number": "Aadhaar Number",
    "gst_number": "GST Number",
    "date": "Date",
}


def validate_field(field_name: str, value: str) -> dict:

    if value is None or str(value).strip() == "":
        return {
            "field": field_name,
            "value": value,
            "status": "empty",
            "message": "No value provided",
        }

    pattern = VALIDATION_PATTERNS.get(field_name)
    if pattern is None:
        return {
            "field": field_name,
            "value": value,
            "status": "no_rule",
            "message": "No validation rule defined for this field type",
        }

    is_valid = bool(re.match(pattern, str(value).strip()))
    return {
        "field": field_name,
        "value": value,
        "status": "valid" if is_valid else "invalid",
        "message": "Format is valid" if is_valid else f"Does not match expected {FIELD_DISPLAY_NAMES.get(field_name, field_name)} format",
    }


def validate_numeric(field_name: str, value) -> dict:

    try:
        cleaned = re.sub(r"[^\d.]", "", str(value))
        float_val = float(cleaned)
        return {
            "field": field_name,
            "value": value,
            "status": "valid",
            "message": f"Valid numeric value: {float_val}",
        }
    except (ValueError, TypeError):
        return {
            "field": field_name,
            "value": value,
            "status": "invalid",
            "message": "Not a valid numeric value",
        }


def validate_extracted_fields(extracted_fields: dict) -> dict:

    results = {}
    numeric_fields = {"total_amount", "amount"}

    for field_name, value in extracted_fields.items():
        if field_name in numeric_fields:
            results[field_name] = validate_numeric(field_name, value)
        else:
            results[field_name] = validate_field(field_name, value)

    summary = {
        "total_fields": len(results),
        "valid": sum(1 for r in results.values() if r["status"] == "valid"),
        "invalid": sum(1 for r in results.values() if r["status"] == "invalid"),
        "no_rule": sum(1 for r in results.values() if r["status"] == "no_rule"),
        "empty": sum(1 for r in results.values() if r["status"] == "empty"),
    }

    return {"field_results": results, "summary": summary}


if __name__ == "__main__":
    import json

    test_fields = {
        "name": "Rohan Sharma",
        "email": "rohan.sharrna@gmail.com",
        "phone_number": "9876543210",
        "pan_number": "ABCDE1234F",
        "aadhaar_number": "1234 5678 9012",
        "total_amount": "Rs 12,500.00",
        "date": "15/06/2026",
        "invoice_number": "INV-2026-00451",
    }

    result = validate_extracted_fields(test_fields)
    print(json.dumps(result, indent=2))
