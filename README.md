# Policy claim checker

Check claims in an AI answer against a policy document with the version 2
checker. It indexes policy passages once, retrieves the best matches for each
claim, then runs a local NLI model on those passages. The web interface accepts
PDF, TXT, and Markdown policy files.

## Run the web app

    python3 -m venv .venv
    ./.venv/bin/python -m pip install -r requirements.txt
    ./.venv/bin/streamlit run app.py

Paste the AI answer, upload a policy file, and select **Check answer**. The
results show a verdict, correction tags, and cited policy passages for each
claim. The first check downloads the MiniLM model weights. PDF files need
selectable text; scanned image PDFs need OCR first.

Select **Load example test** to fill the form with a built-in policy and a
mixed answer containing supported and unsupported claims.

## Versions

The original word-overlap checker remains in [v1/README.md](v1/README.md) for
comparison and CLI usage. See [v2/README.md](v2/README.md) for the indexed NLI
checker details.
