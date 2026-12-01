
import re


# Maximum response length allowed from the LLM.
MAX_OUTPUT_LENGTH = 10000


# Patterns that may indicate sensitive information.
SENSITIVE_OUTPUT_PATTERNS = [
    # API keys and secret tokens
    r"sk-[a-zA-Z0-9_-]{20,}",
    r"Bearer\s+[a-zA-Z0-9._-]{20,}",

    # Common password/secret assignments
    r"(?i)(api[_-]?key|secret[_-]?key|password)\s*[:=]\s*['\"]?[^'\"]{6,}",

    # Database connection strings
    r"(?i)(Server|Data Source)\s*=\s*[^;]+;\s*(Database|Initial Catalog)\s*=",
]


# Patterns that may indicate internal technical errors.
INTERNAL_ERROR_PATTERNS = [
    r"Traceback \(most recent call last\)",
    r"File \".*?\.py\", line \d+",
    r"(?i)connection refused",
    r"(?i)internal server error",
]


# PII (Personally Identifiable Information) patterns.
PII_PATTERNS = {

    # Email address.
    "email": (
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    # Pakistani phone numbers.
    # Examples: 03001234567, +923001234567, 00923001234567
    "phone_number": (
        r"(?<!\d)(?:\+92|0092|0)3\d{9}(?!\d)"
    ),

    # Pakistani CNIC.
    # Example: 12345-1234567-1
    "cnic": (
        r"(?<!\d)\d{5}-\d{7}-\d(?!\d)"
    ),

    # Credit/debit card-like 16-digit numbers.
    "payment_card": (
        r"(?<!\d)(?:\d{4}[- ]?){3}\d{4}(?!\d)"
    ),
}


def detect_pii(output: str) -> str | None:
    """
    Detect common PII patterns in model output.

    Returns the PII category if detected.
    Otherwise returns None.
    """

    for category, pattern in PII_PATTERNS.items():

        if re.search(pattern, output):
            return category

    return None


def validate_model_output(output: str) -> dict:
    """
    Validate the LLM response before returning it to the user.

    Returns:
        {
            "allowed": bool,
            "reason": str
        }
    """

    # 1. Check output type.
    if not isinstance(output, str):
        return {
            "allowed": False,
            "reason": "invalid_output_type",
        }

    # 2. Remove unnecessary whitespace.
    output = output.strip()

    # 3. Reject empty responses.
    if not output:
        return {
            "allowed": False,
            "reason": "empty_output",
        }

    # 4. Check maximum response length.
    if len(output) > MAX_OUTPUT_LENGTH:
        return {
            "allowed": False,
            "reason": "output_too_long",
        }

    # 5. Check invalid control characters.
    if any(
        ord(char) < 32 and char not in "\n\r\t"
        for char in output
    ):
        return {
            "allowed": False,
            "reason": "invalid_control_characters",
        }

    # 6. Check for sensitive credentials.
    for pattern in SENSITIVE_OUTPUT_PATTERNS:

        if re.search(pattern, output):
            return {
                "allowed": False,
                "reason": "sensitive_information_detected",
            }

    # 7. Check for internal technical errors.
    for pattern in INTERNAL_ERROR_PATTERNS:

        if re.search(pattern, output):
            return {
                "allowed": False,
                "reason": "internal_error_detected",
            }

    # 8. Detect PII.
    detected_pii = detect_pii(output)

    if detected_pii:

        return {
            "allowed": False,
            "reason": f"pii_detected_{detected_pii}",
        }

    # 9. Output passed all checks.
    return {
        "allowed": True,
        "reason": "valid_output",
    }
