# Assignment 1 · Detecting Scientific Conflicts with Prompting

Aggarwal · Engineering with Generative AI · Winter semester 2026/27

## Submission

- `gold/` contains the three reference-label JSON files, including full bibliographic details and locations of the evidence.
- `papers.json` contains all six full-text PDF links, file hashes, and the text boundaries used to extract the abstracts.
- `prompts/` contains the direct zero-shot prompt, the structured zero-shot prompt, and their shared output instructions.
- `results/` contains the six model outputs as JSON, their verbatim response text, run metadata, and the comparison with the reference labels.
- `report/Assignment_1_Report_Aggarwal.pdf` is the two-page report.

## Reproduce the JSON outputs

Use Python 3.10 or later and an installed, signed-in OpenAI Codex CLI with access to `gpt-6.2-sol`. The recorded run used Codex CLI `0.174.0-alpha.17`. From the repository root, install the PDF parser and run the experiment:

```sh
python -m pip install -r requirements.txt
python run_experiment.py
```

The script downloads and verifies the six PDFs, extracts the abstracts once, and sends the same abstracts to each strategy in a fresh, isolated request. The downloaded PDFs are cached in `.papers/`. The run uses the installed CLI's normal authentication. Source extraction can also be checked without running a model:

```sh
python run_experiment.py --check-inputs
```

If a paper host is temporarily unavailable, use the exact PDF identified in `papers.json` and place it in `.papers/` under its listed filename. The SHA-256 check detects changed PDF versions. The runner uses the same model, reasoning setting (`low`), and JSON schema for both strategies. It rejects requests in which the model uses tools. It writes fresh results to `rerun/` by default, preserving the original results. The hosted model can vary in wording or classification on reruns. `results/run.json` records the abstract and prompt hashes for comparison.

See the report for the tool-use disclosure and the explanation of the scoring criteria.
