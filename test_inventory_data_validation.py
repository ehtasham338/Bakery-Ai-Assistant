
from copy import deepcopy

from mcp_server.bakery_tools import validate_inventory_api_response


valid_data = {
    "items": [
        {
            "itemId": 19,
            "name": "Cookies",
            "inStock": 6,
            "price": 22.00,
            "imageUrl": "/images/cookies.png",
            "sourceType": "Bought",
        }
    ],
    "categories": [
        {
            "id": 62,
            "name": "Brownies",
            "iconUrl": "/images/brownies.png",
        }
    ],
}


def test_valid_data():
    print("\nTEST 1: Valid API response")

    items, categories = validate_inventory_api_response(
        deepcopy(valid_data)
    )

    assert len(items) == 1
    assert len(categories) == 1
    assert items[0]["name"] == "Cookies"
    assert items[0]["inStock"] == 6

    print("PASSED: Valid API data accepted.")


def test_invalid_data(name, data):
    print(f"\n{name}")

    try:
        validate_inventory_api_response(data)

    except (ValueError, TypeError, AttributeError):
        print("PASSED: Invalid API data rejected.")
        return

    raise AssertionError("Invalid API data was accepted!")


def main():
    test_valid_data()

    invalid_cases = [
        (
            "TEST 2: Invalid top-level response",
            None,
        ),
        (
            "TEST 3: Items is not a list",
            {"items": "invalid", "categories": []},
        ),
        (
            "TEST 4: Item is not a dictionary",
            {"items": ["Cookies"], "categories": []},
        ),
        (
            "TEST 5: Missing item name",
            {
                "items": [
                    {"itemId": 1, "inStock": 5, "price": 10}
                ],
                "categories": [],
            },
        ),
        (
            "TEST 6: Negative stock",
            {
                "items": [
                    {
                        "itemId": 1,
                        "name": "Cookies",
                        "inStock": -5,
                        "price": 10,
                    }
                ],
                "categories": [],
            },
        ),
        (
            "TEST 7: Invalid price",
            {
                "items": [
                    {
                        "itemId": 1,
                        "name": "Cookies",
                        "inStock": 5,
                        "price": "invalid",
                    }
                ],
                "categories": [],
            },
        ),
        (
            "TEST 8: Invalid category",
            {
                "items": [],
                "categories": ["Brownies"],
            },
        ),
    ]

    for name, data in invalid_cases:
        test_invalid_data(name, data)

    print("\nALL DATA VALIDATION TESTS COMPLETED.")


if __name__ == "__main__":
    main()
