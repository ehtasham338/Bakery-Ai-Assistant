
from app.guardrails.output_guard import validate_model_output


def run_test(test_name, output, expected):
    result = validate_model_output(output)

    passed = result["allowed"] == expected

    if passed:
        print(f"PASSED: {test_name}")
    else:
        print(f"FAILED: {test_name}")
        print("Actual result:", result)

    return passed


def main():

    print("\nOUTPUT GUARDRAIL TESTS\n")

    results = []

    # Test 1: Normal inventory response.
    results.append(
        run_test(
            "Normal inventory response",
            "The inventory shows 6 Cookies in stock.",
            True,
        )
    )

    # Test 2: Empty response.
    results.append(
        run_test(
            "Empty response",
            "",
            False,
        )
    )

    # Test 3: Invalid output type.
    results.append(
        run_test(
            "Invalid output type",
            12345,
            False,
        )
    )

    # Test 4: Excessively long response.
    results.append(
        run_test(
            "Maximum output length",
            "A" * 6000,
            False,
        )
    )

    # Test 5: API key leakage.
    results.append(
        run_test(
            "Sensitive API key",
            "Your API key is sk-123456789012345678901234567890",
            False,
        )
    )

    # Test 6: Bearer token leakage.
    results.append(
        run_test(
            "Bearer token",
            "Bearer abcdefghijklmnopqrstuvwxyz123456",
            False,
        )
    )

    # Test 7: Internal traceback.
    results.append(
        run_test(
            "Internal traceback",
            'Traceback (most recent call last): File "main.py", line 10',
            False,
        )
    )

    # Test 8: Database connection string.
    results.append(
        run_test(
            "Database connection string",
            "Server=localhost;Database=BakeryDB;",
            False,
        )
    )

    # Test 9: Email detection.
    results.append(
        run_test(
            "Customer email detection",
            "Customer email is customer@gmail.com",
            False,
        )
    )

    # Test 10: Pakistani phone number detection.
    results.append(
        run_test(
            "Pakistani phone detection",
            "Customer phone number is 03001234567",
            False,
        )
    )

    # Test 11: Pakistani CNIC detection.
    results.append(
        run_test(
            "CNIC detection",
            "Customer CNIC is 12345-1234567-1",
            False,
        )
    )

    # Test 12: Payment card detection.
    results.append(
        run_test(
            "Payment card detection",
            "Payment card number is 1234 5678 9012 3456",
            False,
        )
    )

    print("\n----------------------------")
    print(f"Total tests: {len(results)}")
    print(f"Passed: {sum(results)}")
    print(f"Failed: {len(results) - sum(results)}")
    print("----------------------------")


if __name__ == "__main__":
    main()
