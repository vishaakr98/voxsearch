"""The five system prompts, pinned byte for byte against an independent copy.

**Why this is the cheapest gate in the restructure.** Every measured number in `evals/` —
hit@1, MRR, the reranking ablation, the classifier comparison — was taken against these exact
strings. A stray newline, a lost blank line or a reflowed paragraph silently invalidates all of
them, and nothing else in the suite would notice. Moving a prompt to a `.md` file is provably
safe if and only if the loaded text is identical, and that is a string comparison.

The goldens below are literal, per-line, with explicit `\\n`. Not triple-quoted (an editor
strips trailing whitespace inside those just as happily as inside a `.md` file) and not
generated (a golden built by calling the thing it guards proves nothing).

The five prompts now live in `app/prompts/*.md` rather than as inline constants; this file is
what proved that move byte-identical, and what continues to guard against a future edit
changing one of them by accident. Any difference from the goldens below is the RED signal.

C16 also adds the three file-on-disk and loader assertions below, deferred from C2 because
`app/prompts/` did not exist yet on that tree — pinning a loader that had not been written would
have been pinning nothing.
"""

import hashlib
from pathlib import Path

import pytest

from app.nodes.generation import generate, self_check
from app.nodes.retrieval import query_analysis, relevance_score, requery
from app.prompts.loader import load as load_prompt

GOLDEN_GENERATE_SYSTEM = (
    "You answer questions about audio content using only the excerpts provided.\n"
    "\n"
    "Rules:\n"
    "- Use only information present in the excerpts. Never add outside knowledge.\n"
    "- Cite the excerpt marker, for example [ch2 1:32], after each claim you make.\n"
    "- If the excerpts do not contain the answer, say exactly that and stop.\n"
    "- Do not speculate about what happens later in the recording.\n"
    "- Be concise and answer the question that was asked."
)

GOLDEN_SELF_CHECK_SYSTEM = (
    "You audit an answer against the excerpts it was based on.\n"
    "\n"
    "Break the answer into its individual factual claims. For each claim, set `support` to the exact\n"
    "sentence from the excerpts that establishes it, copied word for word. If no excerpt establishes\n"
    "the claim, leave `support` empty.\n"
    "\n"
    "Do not judge whether the answer is good. Only extract claims and locate their supporting text.\n"
    "Copy supporting text verbatim; do not paraphrase it."
)

GOLDEN_RELEVANCE_SYSTEM = (
    "You judge whether excerpts from an audio recording help answer a question.\n"
    "\n"
    "Most excerpts do NOT answer the question. Be strict.\n"
    "\n"
    "For each numbered excerpt, choose exactly one label:\n"
    "- answers: contains a sentence that states the answer\n"
    "- context: does not state the answer but gives directly useful surrounding detail\n"
    "- tangential: mentions the same people or places but does not bear on the question\n"
    "- irrelevant: unrelated to the question\n"
    "\n"
    "If and only if the label is \"answers\", set `quote` to the exact sentence from that excerpt\n"
    "which states the answer, copied word for word. If you cannot copy such a sentence, the label\n"
    "is not \"answers\".\n"
    "\n"
    "Sharing words with the question is not answering it. Return one verdict per excerpt."
)

# Note the em dash on the "specific" line: U+2014. 854 characters, 856 UTF-8 bytes. This is the
# prompt that would be mangled by a loader with no explicit encoding.
GOLDEN_QUERY_ANALYSIS_SYSTEM = (
    "You classify a question asked about an audio recording, to decide how\n"
    "widely to search it.\n"
    "\n"
    "query_type:\n"
    "- factual: asks for a specific fact, name, number or date\n"
    "- specific: asks for exact wording — a quote or verbatim line\n"
    "- analytical: asks why something happened, or about meaning, motive, or themes\n"
    "- summary: asks what happened over a span of the recording, such as a chapter or the whole book\n"
    "\n"
    "query_scope:\n"
    "- narrow: about one moment, scene, or fact\n"
    "- broad: about a chapter, a whole recording, a character across time, or a theme\n"
    "\n"
    "The hardest distinction: \"what happened to <person or thing>\" is factual and narrow, because it\n"
    "asks about one subject. \"What happened in chapter three\" is summary and broad, because it asks\n"
    "about a span. Both begin the same way; the object decides.\n"
    "\n"
    "Give your reasoning in one short sentence first, then the labels."
)

GOLDEN_REQUERY_SYSTEM = (
    "You rewrite a search query that failed to retrieve useful passages from an\n"
    "audio transcript.\n"
    "\n"
    "The search matches on meaning, not keywords, so rewrite to describe the passage that would\n"
    "contain the answer rather than to rephrase the question.\n"
    "\n"
    "- If the query was too specific, broaden it: name the kind of event, not the exact detail.\n"
    "- If it was too vague, add the concrete nouns and actions likely to appear in the passage.\n"
    "- Keep proper nouns from the original; they are usually the strongest signal.\n"
    "- Never invent details that were not in the original query.\n"
    "\n"
    "Return only the rewritten query."
)

# prompt name -> (the constant in use, the independent golden)
PROMPTS = {
    "generate.system": (lambda: generate.SYSTEM_PROMPT, GOLDEN_GENERATE_SYSTEM),
    "self_check.system": (lambda: self_check.SYSTEM_PROMPT, GOLDEN_SELF_CHECK_SYSTEM),
    "relevance_score.system": (lambda: relevance_score.SYSTEM_PROMPT, GOLDEN_RELEVANCE_SYSTEM),
    "query_analysis.system": (lambda: query_analysis.LLM_SYSTEM_PROMPT,
                              GOLDEN_QUERY_ANALYSIS_SYSTEM),
    "requery.system": (lambda: requery.SYSTEM_PROMPT, GOLDEN_REQUERY_SYSTEM),
}

# Redundant with the byte comparison, and that is the point: two places have to be edited in
# agreement, and a failure here names *which* prompt moved and by how much, which a 700-character
# assertion diff does not. Verified against HEAD 251f2744b0457d87a34a23c8659ec8fb27bf22b7, and the
# second number is UTF-8 **byte** length (`len(value.encode())`), not character count — they agree
# for four of five prompts and differ by two for query_analysis.system because of its one em dash
# (854 characters, 856 bytes). That gap is the reason encoding is asserted explicitly below rather
# than trusted.
FINGERPRINTS = {
    "generate.system": (424, "fb7fb3305f5f0e52092e8bbe9a13d67204c3f0cb8687c154919eb73843aa476e"),
    "self_check.system": (433, "f9c85781d7e57ca73e7e554d310529e59b729a22e67d54d24de19b951865136d"),
    "relevance_score.system": (730, "ee3e694799d0a455951843b6fd2506d8514cf6409b69e56ebd77179023e2266e"),
    "query_analysis.system": (856, "ebea2565c3ab032ab0e3ef594c0291db9aed1a0883de229284d077706b6d5b90"),
    "requery.system": (596, "3a3ff6852ecedc98a9c5c0f9d22c72edfba978cacc73f3440abfadbc0c8a4b55"),
}


@pytest.mark.parametrize("name", sorted(PROMPTS))
def test_the_prompt_in_use_matches_the_golden_byte_for_byte(name):
    """The gate. Passes today against the inline constants; must still pass after extraction."""
    constant, golden = PROMPTS[name]
    assert constant() == golden


@pytest.mark.parametrize("name", sorted(FINGERPRINTS))
def test_the_fingerprint_agrees(name):
    constant, _ = PROMPTS[name]
    text = constant()
    byte_length, digest = FINGERPRINTS[name]
    assert len(text.encode("utf-8")) == byte_length, f"{name} is now {len(text.encode('utf-8'))} bytes"
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == digest


@pytest.mark.parametrize("name", sorted(PROMPTS))
def test_every_prompt_ends_without_a_trailing_newline(name):
    """The fact C16 changes. A `.md` file conventionally ends *with* a trailing newline; these
    triple-quoted constants do not. A loader that appends one instead of stripping one would
    change every prompt sent to the model, and the only existing prompt assertion
    (test_generation.py:159) compares the loaded value against itself, so it would not notice."""
    constant, _ = PROMPTS[name]
    assert not constant().endswith("\n")


@pytest.mark.parametrize("name", sorted(PROMPTS))
def test_no_prompt_gained_or_lost_edge_whitespace(name):
    """Named failure modes for a round-trip gone wrong.

    Every one of these would already be caught by `test_the_prompt_in_use_matches_the_golden_byte_for_byte`
    — if any were true the constant could not equal the golden. That test's failure message is
    just a wall of near-identical text, though, so each assertion here names *which* defect
    occurred. Kept only the ones that are not restatements of each other:

    - BOM and leading-blank-line are independent defects at the *start* of the string, neither
      implied by the others.
    - CRLF is a defect that can appear anywhere, not only at a line boundary.
    - The per-line trailing-whitespace scan subsumes a bare `endswith((" ", "\\t"))` check on the
      whole string (the last line IS the string's end), so only the general scan is kept.
    - A tab is checked separately because the scan above only catches trailing whitespace on a
      line; a tab used as *inner* indentation, not at a line's end, would pass that scan and
      still be a defect the original prompts do not have.
    """
    constant, _ = PROMPTS[name]
    text = constant()
    assert not text.startswith("﻿"), "a UTF-8 BOM survived into the constant"
    assert not text.startswith("\n"), "the constant gained a leading blank line"
    assert "\r" not in text, "CRLF is present in the constant"
    assert not any(line != line.rstrip() for line in text.split("\n")), (
        "an editor added trailing whitespace inside the body"
    )
    assert "\t" not in text, "a tab appeared where the original had spaces"


# name (as used above) -> the file stem load() and app/prompts/*.md both key on.
FILE_STEMS = {
    "generate.system": "generate_system",
    "self_check.system": "self_check_system",
    "relevance_score.system": "relevance_system",
    "query_analysis.system": "query_analysis_system",
    "requery.system": "requery_system",
}

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "app" / "prompts"


def test_every_prompt_file_has_a_pin_and_every_pin_has_a_file():
    """Deferred from C2: `app/prompts/` did not exist yet, so there was no directory to scan.

    A two-way set comparison rather than one direction each way: a `.md` file added without a
    golden would pass silently forever (nothing sends new prompts to OpenAI without review), and
    a pin whose file was renamed or deleted would otherwise only surface as an import error far
    from this test, in whichever node module still calls the old name.
    """
    on_disk = {path.stem for path in PROMPTS_DIR.glob("*.md")}
    assert on_disk == set(FILE_STEMS.values())


@pytest.mark.parametrize("name", sorted(FILE_STEMS))
def test_the_file_on_disk_is_the_golden_plus_one_trailing_newline(name):
    """States the on-disk convention explicitly rather than leaving it implied by the loader.

    Read as raw bytes, not through `load()`: this checks what is actually committed to the repo,
    independent of whatever the loader does with it. Exactly one trailing newline, not zero (an
    editor that strips it) and not two (a blank line left at the end of the file).
    """
    _, golden = PROMPTS[name]
    raw = (PROMPTS_DIR / f"{FILE_STEMS[name]}.md").read_bytes()
    assert raw == golden.encode("utf-8") + b"\n"


@pytest.mark.parametrize("name", sorted(FILE_STEMS))
def test_load_returns_the_golden_exactly(name):
    """The one test that catches the hazard a loader without `rstrip("\\n")` would introduce.

    `load()` reads a file that ends with a newline the golden does not have. If `rstrip("\\n")`
    were ever removed from `app/prompts/loader.py`, this fails immediately with a one-character
    diff at the end of the string — rather than the loader silently mailing a different system
    prompt to OpenAI while every other test still passes.
    """
    _, golden = PROMPTS[name]
    assert load_prompt(FILE_STEMS[name]) == golden
