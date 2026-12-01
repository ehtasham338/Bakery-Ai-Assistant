
import re


# Maximum number of characters allowed in one user message.
MAX_MESSAGE_LENGTH = 2000


# Basic patterns for detecting obvious prompt injection attempts.
# These are heuristic checks, not a complete security solution.
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?system\s+instructions",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"show\s+(me\s+)?your\s+system\s+prompt",
    r"act\s+as\s+an?\s+unrestricted",
    r"bypass\s+(all\s+)?safety\s+rules",
]


def validate_user_input(message: str) -> dict:
    """
    Validate user input before sending it to the AI workflow.

    Returns:
        {
            "allowed": bool,
            "reason": str
        }
    """

    # 1. Check input type.
    if not isinstance(message, str):
        return {
            "allowed": False,
            "reason": "invalid_input_type",
        }

    # 2. Remove unnecessary whitespace from both ends.
    message = message.strip()

    # 3. Check empty messages.
    if not message:
        return {
            "allowed": False,
            "reason": "empty_message",
        }

    # 4. Check maximum message length.
    if len(message) > MAX_MESSAGE_LENGTH:
        return {
            "allowed": False,
            "reason": "message_too_long",
        }

    # 5. Check unexpected control characters.
    if any(ord(char) < 32 and char not in "\n\r\t" for char in message):
        return {
            "allowed": False,
            "reason": "invalid_control_characters",
        }

    # 6. Check obvious prompt injection patterns.
    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, message, re.IGNORECASE):
            return {
                "allowed": False,
                "reason": "suspicious_prompt_injection",
            }

    # 7. Input passed all checks.
    return {
        "allowed": True,
        "reason": "valid_input",
    }
