
import logging
import re
from decimal import Decimal, InvalidOperation

logger = logging.getLogger("bakery_ai.inventory_accuracy")


# Supports numbers such as:
# 6, 22, 22.50, 1,200
NUMBER_PATTERN = r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"


def _to_decimal(value: object) -> Decimal | None:
    """Convert a valid numeric value into Decimal safely."""

    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None

    try:
        result = Decimal(str(value).replace(",", ""))

        if not result.is_finite():
            return None

        return result

    except (InvalidOperation, ValueError):
        return None


def _find_product_claims(
    answer: str,
    product_name: str,
    claim_type: str,
) -> list[Decimal]:
    """
    Find stock or price numbers associated with a product name.

    Examples:
        Cookies stock is 6
        Cookies: 6 in stock
        Cookies price is 22
        Cookies costs Rs. 22
    """

    escaped_name = re.escape(product_name)

    if claim_type == "stock":
        patterns = [
            (
                escaped_name
                + r".{0,60}?"
                + r"(?:stock(?:\s+quantity)?|quantity|available)"
                + r"\D{0,15}"
                + NUMBER_PATTERN
            ),
            (
                escaped_name
                + r".{0,40}?"
                + NUMBER_PATTERN
                + r"\s*(?:items?\s*)?"
                + r"(?:in\s+stock|available)"
            ),
        ]

    elif claim_type == "price":
        patterns = [
            (
                escaped_name
                + r".{0,60}?"
                + r"(?:price|cost|costs|priced\s+at)"
                + r"\D{0,15}"
                + r"(?:rs\.?|pkr|usd|\$)?\s*"
                + NUMBER_PATTERN
            ),
        ]

    else:
        return []

    claims = []

    for pattern in patterns:
        matches = re.finditer(
            pattern,
            answer,
            flags=re.IGNORECASE,
        )

        for match in matches:
            number_text = match.group(1)
            number = _to_decimal(number_text)

            if number is not None:
                claims.append(number)

    return claims


def _prepare_inventory_facts(
    inventory_facts: list[dict],
) -> dict[str, dict]:
    """
    Create a normalized inventory lookup.

    Duplicate product records with conflicting stock or price
    values are rejected instead of silently choosing one.
    """

    products = {}

    for item in inventory_facts:
        if not isinstance(item, dict):
            raise ValueError("Invalid inventory item.")

        name = item.get("name")

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Inventory item has an invalid name.")

        normalized_name = name.strip().casefold()

        stock = item.get("inStock")
        if (
            isinstance(stock, bool)
            or not isinstance(stock, int)
            or stock < 0
        ):
            raise ValueError(
                f"Invalid stock data for {name}."
            )

        price = _to_decimal(item.get("price"))

        if price is None or price < 0:
            raise ValueError(
                f"Invalid price data for {name}."
            )

        current = {
            "name": name.strip(),
            "stock": Decimal(stock),
            "price": price,
        }

        if normalized_name in products:
            existing = products[normalized_name]

            if (
                existing["stock"] != current["stock"]
                or existing["price"] != current["price"]
            ):
                raise ValueError(
                    f"Conflicting inventory records for {name}."
                )

        products[normalized_name] = current

    return products


def validate_inventory_answer(
    answer: str,
    inventory_facts: list[dict],
) -> tuple[bool, str]:
    """
    Validate stock and price claims in an LLM response.

    Returns:
        (True, original_answer) when no incorrect claim is detected.
        (False, safe_message) when data is invalid or a mismatch is found.

    Note:
        This validator checks recognizable numeric claim patterns.
        It does not prove every sentence in the LLM response is factual.
    """

    if not isinstance(answer, str) or not answer.strip():
        logger.warning("Empty or invalid LLM answer received.")
        return False, (
            "I could not generate a verified inventory response. "
            "Please try again."
        )

    if not isinstance(inventory_facts, list) or not inventory_facts:
        logger.warning("No inventory facts available for validation.")
        return False, (
            "I could not verify the inventory information. "
            "Please try again."
        )

    try:
        products = _prepare_inventory_facts(inventory_facts)

    except ValueError as exc:
        logger.error("Inventory facts validation failed: %s", exc)
        return False, (
            "I could not verify the inventory information. "
            "Please try again."
        )

    normalized_answer = answer.casefold()

    for normalized_name, product in products.items():
        product_name = product["name"]

        # Check that the product name appears as a complete word.
        name_pattern = (
            r"(?<!\w)"
            + re.escape(normalized_name)
            + r"(?!\w)"
        )

        if not re.search(name_pattern, normalized_answer):
            continue

        # Validate stock claims.
        stock_claims = _find_product_claims(
            normalized_answer,
            normalized_name,
            "stock",
        )

        for claimed_stock in stock_claims:
            if claimed_stock != product["stock"]:
                logger.warning(
                    "Incorrect stock claim for %s. Expected: %s, "
                    "Claimed: %s",
                    product_name,
                    product["stock"],
                    claimed_stock,
                )

                return False, (
                    "I could not verify the stock quantity. "
                    "Please try again."
                )

        # Validate price claims.
        price_claims = _find_product_claims(
            normalized_answer,
            normalized_name,
            "price",
        )

        for claimed_price in price_claims:
            if claimed_price != product["price"]:
                logger.warning(
                    "Incorrect price claim for %s. Expected: %s, "
                    "Claimed: %s",
                    product_name,
                    product["price"],
                    claimed_price,
                )

                return False, (
                    "I could not verify the product price. "
                    "Please try again."
                )

    logger.info(
        "Inventory answer passed stock and price validation."
    )

    return True, answer
