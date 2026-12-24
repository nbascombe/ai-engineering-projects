# Load-simulation reports

These are the JSON reports `load_test.py` saves, one per run of the 100-user simulation (runs A to D).
Every run used the fake Gemini client (`FAKE_LLM=1`), which simulates latency and enforces the real limit of 5 requests a minute per model.
The timings are fake-LLM numbers, not real Gemini latencies.

Which file backs which claim: [`rag_chatbot/README.md`, section 11, "Which saved report backs which claim"](../rag_chatbot/README.md#which-saved-report-backs-which-claim-1).
