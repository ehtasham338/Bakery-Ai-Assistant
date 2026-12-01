import json
import os
import urllib.request

from dotenv import load_dotenv

load_dotenv()

key = os.getenv("GROQ_API_KEY")

req = urllib.request.Request(
    "https://api.groq.com/openai/v1/models",
    headers={
        "Authorization": f"Bearer {key}",
        "User-Agent": "Mozilla/5.0",
    },
)

try:
    with urllib.request.urlopen(req) as resp:
        data = json.load(resp)
    print("Available models:")
    for m in data.get("data", []):
        print(" -", m["id"])
except urllib.error.HTTPError as e:
    print(f"Error {e.code}: {e.read().decode()}")