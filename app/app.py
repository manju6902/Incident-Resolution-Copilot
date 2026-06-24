"""
app/app.py
==========
Flask frontend for the Incident Resolution Copilot.
Calls the FastAPI backend at localhost:8000.

Routes:
  GET  /          → Copilot dashboard
  POST /search    → proxy to FastAPI /search

Run:
  python app/app.py
  (FastAPI must be running on port 8000 first)
"""

import os
import requests
from flask import Flask, render_template, request, jsonify

app = Flask(__name__, template_folder="templates")

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")


@app.route("/")
def index():
    # Fetch health stats for dashboard header
    try:
        health = requests.get(f"{API_BASE}/health", timeout=3).json()
    except Exception:
        health = {"status": "unavailable", "index_size": 0}
    return render_template("index.html", health=health)


@app.route("/search", methods=["POST"])
def search():
    payload = {
        "query":   request.form.get("query", ""),
        "top_k":   int(request.form.get("top_k", 5)),
        "use_llm": request.form.get("use_llm", "true").lower() == "true",
    }
    try:
        resp = requests.post(f"{API_BASE}/search", json=payload, timeout=60)
        return jsonify(resp.json())
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "FastAPI backend not running. Start it with: uvicorn api.main:app --port 8000"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Incident Resolution Copilot — Flask UI")
    print("  URL : http://127.0.0.1:5000")
    print("  Make sure FastAPI is running on port 8000")
    print("="*50 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
