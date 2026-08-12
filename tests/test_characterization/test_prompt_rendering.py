"""Every prompt this pipeline sends, pinned byte for byte.

These goldens were captured from the f-string implementations that predate `ChatPromptTemplate`.
They exist for one reason: **a prompt that renders differently is a different experiment.** Every
measured number in `evaluation/` — hit@1, MRR, the reranking ablation, the classifier comparison —
was taken against these exact strings. A stray newline, a reordered clause or a lost blank line
silently invalidates all of them, and nothing else in the suite would notice.

That makes this the cheapest gate in the migration: converting a prompt to a template is
provably safe if and only if the rendered text is identical, and that is a string comparison.

Deliberately literal rather than computed. A golden built by calling the same function it is
meant to guard proves nothing.
"""

from app.nodes.generation import generate, self_check
from app.nodes.retrieval import query_analysis, relevance_score, requery

CONTEXT = "[ch1 0:12] the keeper trimmed the wick\n\n[ch2 1:32] the ship struck the shoal"
QUESTION = "Who was the keeper?"
FEEDBACK = "cited [ch9 9:99] which was not provided"


def state(query_type: str, feedback: str | None = None) -> dict:
    built = {"query": QUESTION, "assembled_context": CONTEXT, "query_type": query_type}
    if feedback:
        built["check_feedback"] = feedback
        built["retry_count"] = 1
    return built


# ----------------------------------------------------------------- generate: 2 styles x 2 retries

GOLDEN_GENERATE_FACTUAL = (
    "Excerpts:\n"
    "\n"
    "[ch1 0:12] the keeper trimmed the wick\n"
    "\n"
    "[ch2 1:32] the ship struck the shoal\n"
    "\n"
    "Question: Who was the keeper?\n"
    "\n"
    "Answer directly in one or two sentences, then cite."
)

GOLDEN_GENERATE_SUMMARY = (
    "Excerpts:\n"
    "\n"
    "[ch1 0:12] the keeper trimmed the wick\n"
    "\n"
    "[ch2 1:32] the ship struck the shoal\n"
    "\n"
    "Question: Who was the keeper?\n"
    "\n"
    "Give a brief structured overview in chronological order, citing as you go."
)

# The corrections block appends only on a retry. Note the single space before "Return only" —
# it comes from concatenating two string literals, and it is part of what the model saw.
GOLDEN_GENERATE_FACTUAL_RETRY = GOLDEN_GENERATE_FACTUAL + (
    "\n"
    "\n"
    "Corrections required: cited [ch9 9:99] which was not provided "
    "Return only the corrected answer, with no commentary about this instruction."
)

GOLDEN_GENERATE_SUMMARY_RETRY = GOLDEN_GENERATE_SUMMARY + (
    "\n"
    "\n"
    "Corrections required: cited [ch9 9:99] which was not provided "
    "Return only the corrected answer, with no commentary about this instruction."
)


def test_generate_prompt_factual():
    assert generate.build_prompt(state("factual")) == GOLDEN_GENERATE_FACTUAL


def test_generate_prompt_summary():
    """The style line is the only difference, and it is selected by query_type."""
    assert generate.build_prompt(state("summary")) == GOLDEN_GENERATE_SUMMARY


def test_generate_prompt_factual_on_retry():
    assert generate.build_prompt(state("factual", FEEDBACK)) == GOLDEN_GENERATE_FACTUAL_RETRY


def test_generate_prompt_summary_on_retry():
    assert generate.build_prompt(state("summary", FEEDBACK)) == GOLDEN_GENERATE_SUMMARY_RETRY


def test_an_unknown_query_type_falls_back_to_factual():
    assert generate.build_prompt(state("nonsense")) == GOLDEN_GENERATE_FACTUAL


def test_feedback_without_a_retry_count_is_not_appended():
    """`check_feedback` survives in state after a successful retry, so the retry counter is what
    decides — appending on feedback alone would re-send corrections the model already applied."""
    built = {"query": QUESTION, "assembled_context": CONTEXT, "query_type": "factual",
             "check_feedback": FEEDBACK}
    assert generate.build_prompt(built) == GOLDEN_GENERATE_FACTUAL


# ----------------------------------------------------------------- relevance: numbering is a contract

GOLDEN_RELEVANCE = (
    "Question: Who was the keeper?\n"
    "\n"
    "Excerpts:\n"
    "\n"
    "1. the keeper trimmed the wick\n"
    "\n"
    "2. the ship struck the shoal"
)

# Batched scoring offsets the numbering so indices stay unique across batches; `verify()` maps a
# verdict back to a chunk by that number, so the offset arithmetic is load-bearing.
GOLDEN_RELEVANCE_OFFSET = (
    "Question: Who was the keeper?\n"
    "\n"
    "Excerpts:\n"
    "\n"
    "6. one\n"
    "\n"
    "7. two"
)


def test_relevance_prompt():
    chunks = [{"text": "the keeper trimmed the wick"}, {"text": "the ship struck the shoal"}]
    assert relevance_score.build_prompt(QUESTION, chunks, 0) == GOLDEN_RELEVANCE


def test_relevance_prompt_numbering_survives_an_offset():
    chunks = [{"text": "one"}, {"text": "two"}]
    assert relevance_score.build_prompt(QUESTION, chunks, 5) == GOLDEN_RELEVANCE_OFFSET


# ----------------------------------------------------------------- the system prompts
#
# Pinned by their opening line rather than in full: the bodies are long, and a diff of the whole
# thing in review is noise. The opening line plus the length catches a truncation or a reorder,
# which is what a template conversion would plausibly break.

SYSTEM_PROMPT_SHAPES = {
    "generate": (generate.SYSTEM_PROMPT,
                 "You answer questions about audio content using only the excerpts provided.", 424),
    "relevance": (relevance_score.SYSTEM_PROMPT,
                  "You judge whether excerpts from an audio recording help answer a question.", 730),
    "self_check": (self_check.SYSTEM_PROMPT,
                   "You audit an answer against the excerpts it was based on.", 433),
    "query_analysis": (query_analysis.LLM_SYSTEM_PROMPT,
                       "You classify a question asked about an audio recording, to decide how", 854),
    "requery": (requery.SYSTEM_PROMPT,
                "You rewrite a search query that failed to retrieve useful passages from an", 596),
}


def test_no_system_prompt_contains_a_literal_brace():
    """The one hazard of moving to `ChatPromptTemplate`, asserted rather than assumed.

    A template treats `{` and `}` as variable delimiters where an f-string constant did not, so a
    literal brace in a prompt body becomes either a KeyError or a silently swallowed section. This
    is clean today; the assertion is here so that adding one becomes a loud failure rather than a
    mystery at render time.
    """
    for name, (prompt, _, _) in SYSTEM_PROMPT_SHAPES.items():
        assert "{" not in prompt and "}" not in prompt, f"{name} would break templating"


def test_system_prompts_open_as_expected():
    for name, (prompt, opening, length) in SYSTEM_PROMPT_SHAPES.items():
        assert prompt.splitlines()[0] == opening, name
        assert len(prompt) == length, f"{name} changed length: {len(prompt)}"


# ------------------------------------------------- braces in *content*, which is the real hazard
#
# The prompt constants are brace-free and a test above keeps them that way. The exposure that
# remains is the interpolated values, and every one of them is attacker- or model-controlled:
# the user's question, transcript text, the model's own answer, and `check_feedback` — which
# `self_check.describe()` builds out of model-generated claims and invented citation markers.
#
# An f-string did not care. A template does: a literal `{` in the *template text* is a
# placeholder. These pin that every such value is passed as a variable, so a brace flows through
# as data. If someone later concatenates one into the template, these fail with a KeyError.

BRACEY = 'what happens at {chapter} — the {"note": "odd"} bit?'


def test_a_brace_in_the_question_survives_generation():
    built = {"query": BRACEY, "assembled_context": CONTEXT, "query_type": "factual"}
    assert BRACEY in generate.build_prompt(built)


def test_a_brace_in_the_context_survives_generation():
    built = {"query": QUESTION, "assembled_context": BRACEY, "query_type": "factual"}
    assert BRACEY in generate.build_prompt(built)


def test_a_brace_in_the_correction_feedback_survives():
    """The nastiest of the five: this string is assembled from model output on the retry path,
    so it is the one nobody would think to check by hand."""
    built = {"query": QUESTION, "assembled_context": CONTEXT, "query_type": "factual",
             "check_feedback": BRACEY, "retry_count": 1}
    assert BRACEY in generate.build_prompt(built)


def test_a_brace_in_an_excerpt_survives_relevance_scoring():
    assert BRACEY in relevance_score.build_prompt(QUESTION, [{"text": BRACEY}], 0)


def test_a_brace_survives_the_remaining_three_prompts():
    assert BRACEY in query_analysis.build_prompt(BRACEY)
    assert BRACEY in requery.build_prompt(BRACEY, BRACEY)
    assert BRACEY in self_check.build_prompt(BRACEY, BRACEY)


# ------------------------------------------------------------- the template is the single source

def test_every_template_carries_its_system_prompt():
    """The template holds the system message too, so there is one definition rather than a
    constant and a separate `system=` argument that can drift apart."""
    for module, constant in (
        (generate, generate.SYSTEM_PROMPT),
        (relevance_score, relevance_score.SYSTEM_PROMPT),
        (self_check, self_check.SYSTEM_PROMPT),
        (requery, requery.SYSTEM_PROMPT),
        (query_analysis, query_analysis.LLM_SYSTEM_PROMPT),
    ):
        rendered = module.PROMPT.format_messages(
            **{name: "x" for name in module.PROMPT.input_variables}
        )
        assert rendered[0].text == constant, module.__name__
