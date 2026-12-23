import json
from pathlib import Path

# Test the API with a simple request
import json
import urllib.request

# Read the API response for /ask
try:
    response = urllib.request.urlopen("http://localhost:8000/ask",
                                      data=json.dumps({"question": "What was Microsoft revenue in 2023?"}).encode(),
                                      headers={'Content-Type': 'application/json'})
    data = json.loads(response.read())
    print("API Response:")
    print(json.dumps(data, indent=2))
except Exception as e:
    print(f"Error: {e}")
    print("Try: python -m filings_rag.api --port 8000")