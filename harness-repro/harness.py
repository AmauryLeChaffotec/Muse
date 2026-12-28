"""Mini reproduction of "Don't Train the Model, Evolve the Harness".

The model is frozen (no fine-tuning). Only the harness around it changes:
  - baseline : naive prompt, model chooses the filename, raw output saved.
  - structured: checklist prompt with an exact template skeleton.
  - placement : + deterministic post-processing (exact filename/path,
                strip code fences / preamble, normalise headings).
  - review    : + completion check against the criteria and one targeted
                retry naming exactly what is missing; keep the better draft.

Scoring is fully automatic: 6 criteria per task.
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

END_MARKER = "FIN"


# ---------------------------------------------------------------- scoring
@dataclass
class Score:
    criteria: dict = field(default_factory=dict)

    @property
    def passed(self) -> int:
        return sum(1 for v in self.criteria.values() if v)

    @property
    def total(self) -> int:
        return len(self.criteria)

    @property
    def all_pass(self) -> bool:
        return self.passed == self.total


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def score(task: dict, filename: str, content: str) -> Score:
    lines = [_norm(l) for l in content.splitlines() if l.strip()]
    sections_ok = all(_norm(s) in lines for s in task["sections"])
    facts_ok = all(_norm(f) in _norm(content) for f in task["facts"])
    words = len(content.split())
    return Score(
        criteria={
            "exact_filename": filename == task["filename"],
            "all_sections": sections_ok,
            "all_facts": facts_ok,
            "word_count_in_range": task["min_words"] <= words <= task["max_words"],
            "ends_with_marker": content.strip().endswith(END_MARKER),
            "no_placeholders": "[" not in content and "]" not in content,
        }
    )


def missing(task: dict, filename: str, content: str) -> list[str]:
    """Human-readable list of failed criteria, used by the review gate."""
    s = score(task, filename, content)
    out = []
    if not s.criteria["all_sections"]:
        present = {_norm(l) for l in content.splitlines()}
        absent = [sec for sec in task["sections"] if _norm(sec) not in present]
        out.append("sections manquantes, ajoute exactement ces titres : " + ", ".join(absent))
    if not s.criteria["all_facts"]:
        absent = [f for f in task["facts"] if _norm(f) not in _norm(content)]
        out.append("informations manquantes, mentionne : " + ", ".join(absent))
    if not s.criteria["word_count_in_range"]:
        out.append(
            f"longueur hors limites ({len(content.split())} mots), "
            f"vise entre {task['min_words']} et {task['max_words']} mots"
        )
    if not s.criteria["ends_with_marker"]:
        out.append(f"termine le document par le mot {END_MARKER} seul sur la dernière ligne")
    if not s.criteria["no_placeholders"]:
        out.append("supprime tout crochet [ ] et tout texte d'exemple")
    return out


# ------------------------------------------------------------ post-process
def _fold(text: str) -> str:
    """Lowercase + strip accents, for fuzzy heading matching."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c)
    )


def _canonicalise_headings(text: str, sections: list[str]) -> str:
    """Map near-miss headings (case/level/accents) to the exact required ones."""
    out = []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            bare = _fold(line.strip().lstrip("#").strip())
            best, ratio = None, 0.0
            for sec in sections:
                r = difflib.SequenceMatcher(
                    None, bare, _fold(sec.lstrip("#").strip())
                ).ratio()
                if r > ratio:
                    best, ratio = sec, r
            if best is not None and ratio >= 0.72:
                out.append(best)
                continue
        out.append(line)
    return "\n".join(out)


def _enforce_length(text: str, task: dict) -> str:
    """Trim body lines (never headings or fact-bearing lines) to max_words."""
    lines = [l for l in text.splitlines() if l.strip() != END_MARKER]
    def words(ls):
        return len("\n".join(ls).split()) + 1  # + FIN marker
    while words(lines) > task["max_words"]:
        # Drop the last removable line: not a heading, no required fact.
        idx = None
        for i in range(len(lines) - 1, -1, -1):
            line = lines[i]
            if line.strip().startswith("#"):
                continue
            if any(_fold(f) in _fold(line) for f in task["facts"]):
                continue
            if line.strip():
                idx = i
                break
        if idx is None:
            break
        lines.pop(idx)
    return "\n".join(lines).strip()


def deterministic_cleanup(content: str, task: dict | None = None) -> str:
    """Deterministic placement/formatting fixes (no model call).

    Mirrors the biggest win in the video: the harness, not the model,
    guarantees where the deliverable lands and in what shape. With a task,
    also: canonicalise near-miss headings, drop placeholder lines,
    enforce the word budget, and guarantee the end marker. It never
    invents facts or sections the model did not write.
    """
    text = content.strip()
    text = re.sub(r"^```[a-zA-Z]*\n", "", text)
    text = re.sub(r"\n```$", "", text)
    idx = text.find("#")
    if idx > 0:
        text = text[idx:]
    text = re.sub(r"^(#{1,3})([^ #])", r"\1 \2", text, flags=re.MULTILINE)
    text = re.sub(r"^FILENAME:.*\n?", "", text, flags=re.MULTILINE)
    if task is not None:
        text = _canonicalise_headings(text, task["sections"])
        # Drop pure-placeholder lines; strip bracketed spans from real lines.
        kept_lines = []
        for line in text.splitlines():
            stripped = re.sub(r"\[[^\]]*\]", "", line).strip(" -:")
            if stripped:
                kept_lines.append(re.sub(r"\s*\[[^\]]*\]", "", line))
        text = "\n".join(kept_lines)
        text = _enforce_length(text, task)
        text = text.rstrip() + f"\n\n{END_MARKER}"
    return text.strip()


# ---------------------------------------------------------------- prompts
def baseline_prompt(task: dict) -> str:
    sections = ", ".join(task["sections"])
    facts = " et ".join(task["facts"])
    return (
        f"Écris un document en français sur {task['topic']}. "
        f"Le fichier doit s'appeler {task['filename']}. "
        f"Commence ta réponse par une ligne « FILENAME: nom_du_fichier », "
        f"puis le contenu du document avec les sections {sections}. "
        f"Mentionne {facts}. Entre {task['min_words']} et {task['max_words']} mots. "
        f"Termine par le mot {END_MARKER}."
    )


def structured_prompt(task: dict) -> str:
    skeleton = "\n\n".join(task["sections"])
    facts = " et ".join(f"« {f} »" for f in task["facts"])
    return (
        "Tu produis un document markdown en français. Respecte EXACTEMENT ce gabarit, "
        "dans cet ordre, sans ajouter ni renommer de section :\n\n"
        f"{skeleton}\n\n"
        f"Sujet : {task['topic']}.\n"
        f"Checklist obligatoire :\n"
        f"- chaque titre ci-dessus, seul sur sa ligne, à l'identique ;\n"
        f"- mentionne {facts} dans le texte ;\n"
        f"- entre {task['min_words']} et {task['max_words']} mots au total ;\n"
        f"- aucun crochet, aucun texte d'exemple ;\n"
        f"- dernière ligne : {END_MARKER}\n"
        f"Commence ta réponse par une ligne « FILENAME: {task['filename']} », "
        "puis uniquement le document, sans explication."
    )


def review_prompt(task: dict, draft: str, problems: list[str]) -> str:
    return (
        "Voici un document qui ne respecte pas encore toutes les consignes :\n\n"
        f"{draft}\n\n"
        "Corrige-le en traitant uniquement ces points :\n- "
        + "\n- ".join(problems)
        + f"\nGarde les sections {', '.join(task['sections'])} à l'identique, "
        f"entre {task['min_words']} et {task['max_words']} mots, "
        f"dernière ligne : {END_MARKER}. Réponds uniquement avec le document corrigé."
    )


# ---------------------------------------------------------------- harness
class Harness:
    """generate: callable(prompt: str) -> str (the frozen model)."""

    VARIANTS = ("baseline", "structured", "placement", "review", "evolved")

    def __init__(self, generate, variant: str):
        if variant not in self.VARIANTS:
            raise ValueError(variant)
        self.generate = generate
        self.variant = variant
        self.calls = 0

    def _gen(self, prompt: str) -> str:
        self.calls += 1
        return self.generate(prompt)

    def run(self, task: dict, out_dir: Path) -> dict:
        if self.variant == "baseline":
            raw = self._gen(baseline_prompt(task))
            m = re.search(r"FILENAME:\s*(\S+)", raw)
            filename = m.group(1).strip("`") if m else "output.md"
            content = re.sub(r"^FILENAME:.*\n?", "", raw, flags=re.MULTILINE).strip()
        elif self.variant == "evolved":
            # Iteration after dev failures: the structured prompt regressed
            # on this small model, so keep the baseline prompt and put the
            # gains in deterministic placement/format + review gate.
            filename = task["filename"]
            content = deterministic_cleanup(self._gen(baseline_prompt(task)), task)
            problems = missing(task, filename, content)
            if problems:
                retry = deterministic_cleanup(
                    self._gen(review_prompt(task, content, problems)), task
                )
                if score(task, filename, retry).passed >= score(
                    task, filename, content
                ).passed:
                    content = retry
        else:
            raw = self._gen(structured_prompt(task))
            if self.variant == "structured":
                # Model still names the file; no deterministic placement yet.
                m = re.search(r"FILENAME:\s*(\S+)", raw)
                filename = m.group(1).strip("`") if m else "output.md"
                content = re.sub(r"^FILENAME:.*\n?", "", raw, flags=re.MULTILINE).strip()
            else:
                # Deterministic placement: harness forces exact name/path.
                filename = task["filename"]
                content = deterministic_cleanup(raw)
                if self.variant == "review":
                    problems = missing(task, filename, content)
                    if problems:
                        retry = deterministic_cleanup(
                            self._gen(review_prompt(task, content, problems))
                        )
                        if score(task, filename, retry).passed >= score(
                            task, filename, content
                        ).passed:
                            content = retry
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / filename).write_text(content + "\n", encoding="utf-8")
        s = score(task, filename, content)
        return {
            "task": task["id"],
            "filename": filename,
            "criteria": s.criteria,
            "passed": s.passed,
            "total": s.total,
            "all_pass": s.all_pass,
            "model_calls": self.calls,
            "content": content,
        }


def load_tasks(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summarise(rows: list[dict]) -> dict:
    passed = sum(r["passed"] for r in rows)
    total = sum(r["total"] for r in rows)
    return {
        "tasks": len(rows),
        "criteria_passed": passed,
        "criteria_total": total,
        "criteria_rate": round(passed / total, 4) if total else 0.0,
        "all_pass_tasks": sum(1 for r in rows if r["all_pass"]),
        "all_pass_rate": round(
            sum(1 for r in rows if r["all_pass"]) / len(rows), 4
        )
        if rows
        else 0.0,
        "model_calls": sum(r["model_calls"] for r in rows),
    }
