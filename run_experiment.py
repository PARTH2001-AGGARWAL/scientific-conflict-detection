"""Run both abstract-only prompting strategies on each paper pair."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import re
import subprocess
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent
STRATEGIES = ("direct", "structured")
CATEGORIES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "conflicting_claim": {"type": "string"},
        "conflict_type": {"type": "string", "enum": CATEGORIES},
        "explanation": {"type": "string"},
    },
    "required": ["conflicting_claim", "conflict_type", "explanation"],
    "additionalProperties": False,
}
MODEL = "gpt-6.2-sol"
REASONING_EFFORT = "low"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch_pdf(paper, cache_dir):
    path = cache_dir / paper["file"]
    if path.exists():
        content = path.read_bytes()
    else:
        request = urllib.request.Request(
            paper["url"], headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
    if not content.startswith(b"%PDF-") or sha256(content) != paper["sha256"]:
        raise ValueError(f"{path.name}: the source PDF differs from the checked copy")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)
    return content


def extract_abstract(paper, cache_dir):
    pdf = fetch_pdf(paper, cache_dir)
    text = PdfReader(io.BytesIO(pdf)).pages[paper["page"] - 1].extract_text()
    if "start" in paper:
        start = text.index(paper["start"]) + len(paper["start"])
    else:
        start = text.index(paper["start_before"])
    excerpt = text[start:text.index(paper["end"], start)]
    if paper.get("remove_footnote_marker"):
        excerpt = re.sub(r"(?<=\.)1\s*$", "", excerpt)
    excerpt = unicodedata.normalize("NFKC", excerpt)
    # Join words split at line ends. Preserve semantic dashes elsewhere.
    excerpt = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=[a-z])", "", excerpt)
    excerpt = " ".join(excerpt.split())
    # These are PDF extraction artifacts in the reviewed source pages.
    for malformed, corrected in (
        ("T IME -LLM", "Time-LLM"),
        ("TIME -LLM", "Time-LLM"),
        ("pro ficient", "proficient"),
        ("specifi c[", "specific ["),
        ("specific[", "specific ["),
        ("868 e872", "868–872"),
        ("others ’", "others’"),
        ("familiaris ,", "familiaris,"),
        ("CV ,", "CV,"),
        ("Escud ́ e", "Escudé"),
    ):
        excerpt = excerpt.replace(malformed, corrected)
    if len(excerpt.split()) < 50:
        raise ValueError(f"{paper['file']}: unexpectedly short abstract")
    return excerpt


def paper_blocks(pair, cache_dir):
    a = extract_abstract(pair["paper_a"], cache_dir)
    b = extract_abstract(pair["paper_b"], cache_dir)
    return f"Paper A — Abstract\n{a}\n\nPaper B — Abstract\n{b}"


def model_output(raw):
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or parsed.keys() != RESPONSE_SCHEMA["properties"].keys():
        raise ValueError("the response must be an object with exactly the three requested fields")
    if any(not isinstance(value, str) or not value.strip() for value in parsed.values()):
        raise ValueError("the requested fields must be nonempty strings")
    if parsed["conflict_type"] not in CATEGORIES:
        raise ValueError("unknown conflict type")
    return parsed


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_case(pair_id, strategy, block, common, output, schema_path):
    template = ROOT / "prompts" / f"{strategy}.txt"
    prompt = f"{template.read_text(encoding='utf-8').strip()}\n\n{common}\n\n{block}"
    command = [
        "codex", "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules",
        "--skip-git-repo-check", "--sandbox", "read-only", "--json", "--color", "never",
        "--model", MODEL, "--output-schema", str(schema_path),
        "-c", 'approval_policy="never"',
        "-c", f'model_reasoning_effort="{REASONING_EFFORT}"', "-",
    ]
    with tempfile.TemporaryDirectory(prefix="assignment1-case-") as cwd:
        completed = subprocess.run(
            command, input=prompt, text=True, encoding="utf-8", cwd=cwd,
            capture_output=True, timeout=180,
        )
    stem = f"{pair_id}-{strategy}"
    if completed.returncode:
        raise RuntimeError(f"{stem}: {completed.stderr.strip()}\n{completed.stdout.strip()}")
    events = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    items = [event["item"] for event in events if event["type"] == "item.completed"]
    if any(item["type"] not in {"agent_message", "reasoning"} for item in items):
        raise ValueError(f"{stem}: the abstract-only run attempted to use tools")
    messages = [item["text"] for item in items if item["type"] == "agent_message"]
    completed_turn = next(event for event in events if event["type"] == "turn.completed")
    if not messages:
        raise ValueError(f"{stem}: no final answer")
    raw = messages[-1]
    (output / f"{stem}.raw.txt").write_bytes(raw.encode("utf-8"))
    parsed = model_output(raw)
    write_json(output / f"{stem}.json", parsed)
    print(f"{stem}: {parsed['conflict_type']}", flush=True)
    return {
        "pair_id": pair_id,
        "strategy": strategy,
        "abstract_block_sha256": sha256(block.encode()),
        "prompt_sha256": sha256(prompt.encode()),
        "usage": completed_turn["usage"],
        "status": "completed_without_tools",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".papers")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    catalog = json.loads((ROOT / "papers.json").read_text(encoding="utf-8"))
    inputs = {key: paper_blocks(pair, args.cache) for key, pair in catalog.items()}
    if args.check_inputs:
        for key, block in inputs.items():
            print(f"{key}: {len(block.split())} words, SHA-256 {sha256(block.encode())}")
        return

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    common = (ROOT / "prompts" / "format.txt").read_text(encoding="utf-8").strip()
    version = subprocess.check_output(["codex", "--version"], encoding="utf-8").strip()
    with tempfile.TemporaryDirectory(prefix="assignment1-schema-") as temporary:
        schema_path = Path(temporary) / "schema.json"
        write_json(schema_path, RESPONSE_SCHEMA)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(run_case, pair_id, strategy, block, common, output, schema_path)
                for pair_id, block in inputs.items()
                for strategy in STRATEGIES
            ]
            runs = [future.result() for future in futures]
    write_json(output / "run.json", {
        "model_id": MODEL,
        "runtime_build": version,
        "settings": {"reasoning_effort": REASONING_EFFORT, "output_schema": RESPONSE_SCHEMA},
        "runs": runs,
    })


if __name__ == "__main__":
    main()
