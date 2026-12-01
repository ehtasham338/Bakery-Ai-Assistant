
from app.guardrails.inventory_accuracy import validate_inventory_answer


inventory_facts = [
    {
        "name": "Cookies",
        "inStock": 6,
        "price": 22.00,
    },
    {
        "name": "Cake",
        "inStock": 4,
        "price": 5.50,
    },
    {
        "name": "Biscuit",
        "inStock": 6,
        "price": 2.50,
    },
]


def run_test(
    test_name: str,
    answer: str,
    expected_valid: bool,
):
    is_valid, response = validate_inventory_answer(
        answer=answer,
        inventory_facts=inventory_facts,
    )

    if is_valid == expected_valid:
        print(f"PASSED: {test_name}")
    else:
        print(f"FAILED: {test_name}")
        print(f"Expected valid: {expected_valid}")
        print(f"Actual valid: {is_valid}")
        print(f"Response: {response}")


def main():
    print("\nINVENTORY ACCURACY TESTS\n")

    # 1. Correct stock
    run_test(
        "Correct stock accepted",
        "Cookies stock is 6.",
        True,
    )

    # 2. Incorrect stock
    run_test(
        "Incorrect stock rejected",
        "Cookies stock is 10.",
        False,
    )

    # 3. Incorrect zero stock
    run_test(
        "Incorrect zero stock rejected",
        "Cookies stock is 0.",
        False,
    )

    # 4. Correct price
    run_test(
        "Correct price accepted",
        "Cookies price is Rs. 22.",
        True,
    )

    # 5. Incorrect price
    run_test(
        "Incorrect price rejected",
        "Cookies price is Rs. 25.",
        False,
    )

    # 6. Multiple products, all correct
    run_test(
        "Multiple correct products accepted",
        "Cookies stock is 6 and Cake stock is 4.",
        True,
    )

    # 7. Multiple products, one incorrect
    run_test(
        "Multiple products with incorrect stock rejected",
        "Cookies stock is 6 and Cake stock is 10.",
        False,
    )

    # 8. Multiple prices, all correct
    run_test(
        "Multiple correct prices accepted",
        "Cookies price is 22 and Cake price is 5.50.",
        True,
    )

    # 9. Multiple prices, one incorrect
    run_test(
        "Multiple products with incorrect price rejected",
        "Cookies price is 22 and Cake price is 8.",
        False,
    )

    # 10. Stock and price together
    run_test(
        "Correct stock and price accepted",
        "Cookies stock is 6 and its price is 22.",
        True,
    )

    # 11. Correct stock but incorrect price
    run_test(
        "Incorrect price with correct stock rejected",
        "Cookies stock is 6 and its price is 30.",
        False,
    )

    # 12. Product mentioned without numeric claim
    run_test(
        "Product mention without numeric claim accepted",
        "Cookies are available in our bakery.",
        True,
    )

    print("\nALL INVENTORY ACCURACY TEST CASES EXECUTED.")


if __name__ == "__main__":
    main()
