"""Run the harness-evolution experiment with a small frozen LLM.

Model: Qwen2.5-0.5B-Instruct (GGUF Q4_K_M) via llama.cpp, temperature 0.
No fine-tuning: only the harness changes between variants.

Protocol (Meta-Harness style, miniature):
  1. Evaluate variants baseline -> structured -> placement -> review on the
     DEV tasks; keep a variant only if it does not regress criteria rate.
  2. Evaluate baseline vs the kept "evolved" harness on HELD-OUT tasks
     never used for variant selection.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from harness import Harness, load_tasks, summarise

HERE = Path(__file__).parent
MODEL_PATH = HERE / "models" / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
MODEL_NAME = "Qwen2.5-0.5B-Instruct (GGUF Q4_K_M, llama.cpp, température 0)"


def make_generator():
    from llama_cpp import Llama

    llm = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=2048,
        n_threads=4,
        verbose=False,
    )

    def generate(prompt: str) -> str:
        out = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=240,
            repeat_penalty=1.1,
        )
        return out["choices"][0]["message"]["content"] or ""

    return generate


def run_variant(generate, variant: str, tasks: list[dict], split: str) -> list[dict]:
    rows = []
    for task in tasks:
        harness = Harness(generate, variant)
        row = harness.run(task, HERE / "outputs" / split / variant)
        print(
            f"[{split}/{variant}] {task['id']}: {row['passed']}/{row['total']} "
            f"all_pass={row['all_pass']} file={row['filename']} calls={row['model_calls']}",
            flush=True,
        )
        rows.append(row)
    return rows


def main() -> None:
    tasks = load_tasks(HERE / "tasks.json")
    generate = make_generator()
    started = time.time()

    # Dev iteration: baseline, a structured-prompt attempt, then the
    # "evolved" harness (deterministic placement/format + review gate).
    # Keep the evolved harness only if it beats baseline on dev.
    dev = {}
    for variant in ("baseline", "structured", "evolved"):
        rows = run_variant(generate, variant, tasks["dev"], "dev")
        dev[variant] = {"summary": summarise(rows), "rows": rows}
        print(f"  -> dev {variant}: {dev[variant]['summary']}", flush=True)
    kept = (
        "evolved"
        if dev["evolved"]["summary"]["criteria_rate"]
        > dev["baseline"]["summary"]["criteria_rate"]
        else "baseline"
    )

    held_out = {}
    for variant in ("baseline", kept):
        rows = run_variant(generate, variant, tasks["held_out"], "held_out")
        held_out[variant] = {"summary": summarise(rows), "rows": rows}
        print(f"  -> held-out {variant}: {held_out[variant]['summary']}", flush=True)

    results = {
        "model": MODEL_NAME,
        "frozen_model": True,
        "kept_variant": kept,
        "dev": dev,
        "held_out": held_out,
        "duration_s": round(time.time() - started, 1),
    }
    (HERE / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: results[k] for k in ("model", "kept_variant", "duration_s")}))
    for split in ("dev", "held_out"):
        for variant, data in results[split].items():
            print(split, variant, data["summary"])


if __name__ == "__main__":
    main()
