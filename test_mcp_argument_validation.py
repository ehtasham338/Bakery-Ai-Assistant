
from app.mcp_client.client import BakeryMCPClient


client = BakeryMCPClient()


test_cases = [
    {
        "name": "Valid inventory arguments",
        "tool_name": "get_inventory",
        "arguments": {
            "page": 1,
            "page_size": 100,
            "search": "Cookies",
            "category_id": 0,
        },
        "should_pass": True,
    },
    {
        "name": "Negative page",
        "tool_name": "get_inventory",
        "arguments": {
            "page": -5,
        },
        "should_pass": False,
    },
    {
        "name": "Invalid page size",
        "tool_name": "get_inventory",
        "arguments": {
            "page_size": 100000,
        },
        "should_pass": False,
    },
    {
        "name": "Search must be string",
        "tool_name": "get_inventory",
        "arguments": {
            "search": 123,
        },
        "should_pass": False,
    },
    {
        "name": "Negative category ID",
        "tool_name": "get_inventory",
        "arguments": {
            "category_id": -10,
        },
        "should_pass": False,
    },
    {
        "name": "Unknown tool",
        "tool_name": "delete_inventory",
        "arguments": {},
        "should_pass": False,
    },
    {
        "name": "Unexpected argument",
        "tool_name": "get_inventory",
        "arguments": {
            "admin": True,
        },
        "should_pass": False,
    },
]


for test in test_cases:

    print(f"\nTest: {test['name']}")

    try:
        result = client.validate_tool_arguments(
            tool_name=test["tool_name"],
            arguments=test["arguments"],
        )

        actual_pass = True
        print("Result: ALLOWED")
        print("Validated arguments:", result)

    except (ValueError, TypeError) as error:

        actual_pass = False
        print("Result: BLOCKED")
        print("Reason:", str(error))

    if actual_pass == test["should_pass"]:
        print("Test Status: PASSED")
    else:
        print("Test Status: FAILED")


print("\nAll validation tests completed.")
