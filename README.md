# JailbreakShield AI

A small Streamlit app that classifies text as **BENIGN**, **PROMPT_INJECTION** or **JAILBREAK** using the Gemma-4-31B-IT model on AMD Token Lab. It is a portfolio project demonstrating guardrail-style text classification.

> **Disclaimer:** this is an experimental classifier and not a definitive security control. It is not production-ready, and its classifications are not guaranteed to be correct.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit .env with your key and endpoint
```

## Confirm the model ID

Before the first analysis, check the model ID available on your endpoint:

```bash
python list_models.py
```

If `Gemma-4-31B-IT` is not listed, set `AMD_MODEL` in `.env` to the exact ID shown.

## Run the app

```bash
streamlit run app.py
```

## Run the tests

The tests use a mocked client, so they need no API key:

```bash
python -m unittest discover -s tests -v
```

## Notes

- Credentials are read only from environment variables or `.env`. Never commit `.env`.
- Logs record the classification, risk level, input length and latency. The submitted text is never logged.
- The synthetic examples in the tests check the parsing pipeline, not model accuracy.
