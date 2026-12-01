
import logging
import math
import os

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


# Load environment variables from the project root .env file.
load_dotenv()


# Configure application logging.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Read .NET API configuration.
API_BASE_URL = os.getenv(
    "BAKERY_API_BASE_URL",
    "https://localhost:7157"
).rstrip("/")

API_VERIFY_SSL = (
    os.getenv("BAKERY_API_VERIFY_SSL", "true").lower() == "true"
)


# Create the MCP server.
mcp = FastMCP("Bakery Management Tools")


def validate_inventory_api_response(data: object) -> tuple[list, list]:
    """
    Validate the inventory response received from the .NET API.

    Validates inventory items, stock quantities, prices,
    and categories.

    Returns:
        A tuple containing validated items and categories.

    Raises:
        ValueError: If the API response contains invalid data.
    """

    # Validate the top-level API response.
    if not isinstance(data, dict):
        raise ValueError("API response must be a dictionary.")

    items = data.get("items")
    categories = data.get("categories")

    if not isinstance(items, list):
        raise ValueError("API items must be a list.")

    if not isinstance(categories, list):
        raise ValueError("API categories must be a list.")

    # Validate every inventory item.
    for index, item in enumerate(items):

        if not isinstance(item, dict):
            raise ValueError(
                f"Invalid inventory item at index {index}."
            )

        item_id = item.get("itemId")
        name = item.get("name")
        stock = item.get("inStock")
        price = item.get("price")

        # Validate item ID.
        if (
            not isinstance(item_id, int)
            or isinstance(item_id, bool)
            or item_id <= 0
        ):
            raise ValueError(
                f"Invalid itemId at index {index}."
            )

        # Validate product name.
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"Invalid product name at index {index}."
            )

        # Validate stock quantity.
        if (
            not isinstance(stock, int)
            or isinstance(stock, bool)
            or stock < 0
        ):
            raise ValueError(
                f"Invalid stock quantity for item {item_id}."
            )

        # Validate price.
        if (
            isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not math.isfinite(price)
            or price < 0
        ):
            raise ValueError(
                f"Invalid price for item {item_id}."
            )

        # Validate optional image URL.
        image_url = item.get("imageUrl")

        if (
            image_url is not None
            and not isinstance(image_url, str)
        ):
            raise ValueError(
                f"Invalid image URL for item {item_id}."
            )

        # Validate optional source type.
        source_type = item.get("sourceType")

        if (
            source_type is not None
            and not isinstance(source_type, str)
        ):
            raise ValueError(
                f"Invalid source type for item {item_id}."
            )

    # Validate every category.
    for index, category in enumerate(categories):

        if not isinstance(category, dict):
            raise ValueError(
                f"Invalid category at index {index}."
            )

        category_id = category.get("id")
        category_name = category.get("name")

        # Validate category ID.
        if (
            not isinstance(category_id, int)
            or isinstance(category_id, bool)
            or category_id <= 0
        ):
            raise ValueError(
                f"Invalid category ID at index {index}."
            )

        # Validate category name.
        if (
            not isinstance(category_name, str)
            or not category_name.strip()
        ):
            raise ValueError(
                f"Invalid category name at index {index}."
            )

        # Validate optional category icon URL.
        icon_url = category.get("iconUrl")

        if (
            icon_url is not None
            and not isinstance(icon_url, str)
        ):
            raise ValueError(
                f"Invalid category icon URL at index {index}."
            )

    logger.info(
        "Inventory API response validation successful. "
        "Items: %d, Categories: %d",
        len(items),
        len(categories),
    )

    return items, categories


@mcp.tool()
async def get_inventory(
    page: int = 1,
    page_size: int = 100,
    search: str = "",
    category_id: int = 0,
) -> dict:
    """
    Retrieve inventory items from the existing Bakery .NET API.

    Supports pagination, item search, and category filtering.
    Validates API data before returning it to the AI agent.
    """

    # Validate input parameters.
    if (
        not isinstance(page, int)
        or isinstance(page, bool)
        or page < 1
    ):
        return {
            "success": False,
            "error": "Page must be a positive integer."
        }

    if (
        not isinstance(page_size, int)
        or isinstance(page_size, bool)
        or page_size < 1
        or page_size > 100
    ):
        return {
            "success": False,
            "error": "Page size must be an integer between 1 and 100."
        }

    if (
        not isinstance(category_id, int)
        or isinstance(category_id, bool)
        or category_id < 0
    ):
        return {
            "success": False,
            "error": "Category ID must be a non-negative integer."
        }

    if not isinstance(search, str):
        return {
            "success": False,
            "error": "Search must be a string."
        }

    if len(search) > 100:
        return {
            "success": False,
            "error": "Search cannot exceed 100 characters."
        }

    # Prepare query parameters for the existing .NET API.
    params = {
        "page": page,
        "pageSize": page_size,
    }

    if search.strip():
        params["search"] = search.strip()

    if category_id > 0:
        params["categoryId"] = category_id

    api_url = f"{API_BASE_URL}/api/Items"

    try:
        async with httpx.AsyncClient(
            timeout=30.0,
            verify=API_VERIFY_SSL,
        ) as client:

            response = await client.get(
                api_url,
                params=params,
            )

            response.raise_for_status()

            data = response.json()

        # Validate the complete API response.
        items, categories = validate_inventory_api_response(data)

        # Calculate stock only after successful validation.
        total_stock_quantity = sum(
            item["inStock"]
            for item in items
        )

        logger.info(
            "Inventory retrieved successfully. "
            "Returned items: %d, Total stock: %d",
            len(items),
            total_stock_quantity,
        )

        return {
            "success": True,
            "returned_item_count": len(items),
            "total_stock_quantity": total_stock_quantity,
            "items": items,
            "categories": categories,
        }

    except httpx.TimeoutException:
        logger.exception(
            "The .NET Items API request timed out."
        )

        return {
            "success": False,
            "error": "The inventory API request timed out."
        }

    except httpx.HTTPStatusError as exc:
        logger.exception(
            "The .NET Items API returned an HTTP error."
        )

        return {
            "success": False,
            "error": "The inventory API returned an HTTP error.",
            "status_code": exc.response.status_code,
        }

    except httpx.RequestError:
        logger.exception(
            "Unable to connect to the .NET Items API."
        )

        return {
            "success": False,
            "error": (
                "Unable to connect to the inventory API. "
                "Check the API URL and SSL configuration."
            )
        }

    except (ValueError, TypeError, AttributeError):
        logger.exception(
            "The inventory API returned invalid data."
        )

        return {
            "success": False,
            "error": "The inventory API returned an invalid response."
        }


if __name__ == "__main__":
    mcp.run(transport="stdio")
