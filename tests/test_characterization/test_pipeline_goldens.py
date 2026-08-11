"""Whole-pipeline goldens: what VoxSearch returns today, pinned byte for byte.

**This file pins incidentals deliberately.** Nothing here is a specification. It records the
exact output of the current pipeline for a fixed fixture and three fixed questions, so that any
change during the LangChain migration has to be looked at and agreed to rather than discovered
later. Scores, chunk boundaries, warning wording and the order of retrieved passages are all
fair game to change — but not by accident, and not without someone reading the diff.

Two values are normalised rather than pinned, because they are not properties of the pipeline:

* `elapsed_seconds` is wall clock and differs every run.
* Retrieval scores are rounded to 1e-6. Inner products are deterministic for a fixed model and
  index, but the last bits of a float are not portable across BLAS builds, and a golden that
  fails on a different machine teaches people to ignore it.

Everything else is exact. If one of these fails, read the diff before touching the golden: the
whole point is that `assembled_context` changing means the model now sees a different prompt,
which invalidates every measured number in the project.
"""

import json

from app.graphs.states import new_query_state
from tests.test_api.test_routes import sse_events


def normalise(response: dict) -> dict:
    """Drops wall clock and rounds scores; see the module docstring."""
    response = json.loads(json.dumps(response))
    response.pop("elapsed_seconds", None)
    for chunk in response.get("retrieved", []):
        chunk["score"] = round(chunk["score"], 6)
    return response


GOLDEN_ASK = {'Summarise the story.': {'answer': 'A canned answer. [ch1 0:12]',
                          'audio_references': [{'chapter_id': 1,
                                                'end_time': 30.8,
                                                'label': '[ch1 0:12]',
                                                'start_time': 12.1},
                                               {'chapter_id': 1,
                                                'end_time': 43.6,
                                                'label': '[ch1 0:24]',
                                                'start_time': 24.3},
                                               {'chapter_id': 1,
                                                'end_time': 55.7,
                                                'label': '[ch1 0:37]',
                                                'start_time': 37.2},
                                               {'chapter_id': 1,
                                                'end_time': 75.5,
                                                'label': '[ch1 0:49]',
                                                'start_time': 49.1}],
                          'chunks_total': 17,
                          'chunks_visible': 17,
                          'query_scope': 'broad',
                          'query_type': 'summary',
                          'requery_count': 0,
                          'retrieved': [{'chapter_id': 1,
                                         'end_time': 30.8,
                                         'score': 0.329468,
                                         'start_time': 12.1,
                                         'text': "The keeper's name was Elias Thorn, and he had "
                                                 'served the light for thirty-one years. He had '
                                                 'never missed a single night, not even the '
                                                 'winter his wife died. The villagers at Kessel '
                                                 'rarely spoke to him, and he rarely gave them '
                                                 'reason to.'},
                                        {'chapter_id': 1,
                                         'end_time': 43.6,
                                         'score': 0.300317,
                                         'start_time': 24.3,
                                         'text': 'The villagers at Kessel rarely spoke to him, '
                                                 'and he rarely gave them reason to. Every '
                                                 'evening at dusk he climbed the hundred and '
                                                 'four steps to the lamp room. He trimmed the '
                                                 'wick, filled the reservoir, and wound the '
                                                 'clockwork that turned the lens.'},
                                        {'chapter_id': 1,
                                         'end_time': 55.7,
                                         'score': 0.252346,
                                         'start_time': 37.2,
                                         'text': 'He trimmed the wick, filled the reservoir, and '
                                                 'wound the clockwork that turned the lens. The '
                                                 'lens itself had come from Birmingham in '
                                                 'eighteen seventy-two, packed in straw. Elias '
                                                 'considered it the only honest piece of '
                                                 'machinery he had ever met.'},
                                        {'chapter_id': 1,
                                         'end_time': 75.5,
                                         'score': 0.335418,
                                         'start_time': 49.1,
                                         'text': 'Elias considered it the only honest piece of '
                                                 'machinery he had ever met. In the mornings he '
                                                 'wrote the weather into a ledger, in a hand '
                                                 'that never varied. Wind from the northeast, he '
                                                 'would write. Visibility poor. Nothing sighted. '
                                                 'For eleven thousand nights that was the whole '
                                                 'of the news from Kessel Point.'},
                                        {'chapter_id': 1,
                                         'end_time': 88.7,
                                         'score': 0.398066,
                                         'start_time': 68.8,
                                         'text': 'For eleven thousand nights that was the whole '
                                                 'of the news from Kessel Point. He kept a cat '
                                                 'he refused to name, on the grounds that naming '
                                                 'things invited grief. The cat slept on the '
                                                 'ledger and left the impression of itself '
                                                 'across the columns.'},
                                        {'chapter_id': 2,
                                         'end_time': 119.0,
                                         'score': 0.301536,
                                         'start_time': 92.9,
                                         'text': 'The storm that took the Marianne arrived on '
                                                 'the fourteenth of October. Elias had recorded '
                                                 'a falling glass that morning and thought '
                                                 "little more of it. By nine o'clock the wind "
                                                 'had come around to the southwest and doubled. '
                                                 'He heard the ship before he saw her, a sound '
                                                 'like a door forced open.'},
                                        {'chapter_id': 2,
                                         'end_time': 132.2,
                                         'score': 0.361018,
                                         'start_time': 112.4,
                                         'text': 'He heard the ship before he saw her, a sound '
                                                 'like a door forced open. The Marianne struck '
                                                 'the outer shoal at half past ten and broke in '
                                                 'two by midnight. Elias went down the hundred '
                                                 'and four steps with a lantern and a coil of '
                                                 'rope.'},
                                        {'chapter_id': 2,
                                         'end_time': 145.3,
                                         'score': 0.285224,
                                         'start_time': 125.7,
                                         'text': 'Elias went down the hundred and four steps '
                                                 'with a lantern and a coil of rope. He waded to '
                                                 'the shoal nine times, and nine times he came '
                                                 'back with someone. Nine survivors, out of a '
                                                 'complement of twenty-three. He counted them '
                                                 'twice.'},
                                        {'chapter_id': 2,
                                         'end_time': 165.1,
                                         'score': 0.287064,
                                         'start_time': 138.9,
                                         'text': 'He counted them twice. The village took them '
                                                 'in, and for a fortnight Kessel Point was full '
                                                 'of strangers. A newspaper in the county town '
                                                 'printed his name above a drawing of the tower. '
                                                 'Elias found the drawing inaccurate and the '
                                                 'account of himself worse.'},
                                        {'chapter_id': 2,
                                         'end_time': 185.0,
                                         'score': 0.299017,
                                         'start_time': 158.6,
                                         'text': 'Elias found the drawing inaccurate and the '
                                                 'account of himself worse. They gave him a '
                                                 'medal in the spring, which he put in the '
                                                 'drawer with the spare wicks. In the ledger for '
                                                 'the fourteenth of October he had written only '
                                                 'four words. Gale southwest. Vessel lost.'},
                                        {'chapter_id': 2,
                                         'end_time': 185.0,
                                         'score': 0.234861,
                                         'start_time': 178.4,
                                         'text': 'Gale southwest. Vessel lost. That was the '
                                                 'whole of it, and he never revised it.'},
                                        {'chapter_id': 3,
                                         'end_time': 214.9,
                                         'score': 0.284078,
                                         'start_time': 188.5,
                                         'text': 'The Board wrote to him in the third winter '
                                                 'after the Marianne. The light was to be '
                                                 "automated, and the keeper's post discontinued. "
                                                 'Elias read the letter twice, then went up and '
                                                 'wound the clockwork as usual. The engineers '
                                                 'came in April and took nine days to do what he '
                                                 'had done nightly.'},
                                        {'chapter_id': 3,
                                         'end_time': 234.7,
                                         'score': 0.266659,
                                         'start_time': 208.2,
                                         'text': 'The engineers came in April and took nine days '
                                                 'to do what he had done nightly. They were '
                                                 'courteous, and they asked him nothing, which '
                                                 'he understood. On the last evening he climbed '
                                                 'the steps and did not trim the wick. He sat in '
                                                 'the lamp room until the automatic mechanism '
                                                 'turned the lens without him.'},
                                        {'chapter_id': 3,
                                         'end_time': 261.0,
                                         'score': 0.292798,
                                         'start_time': 241.2,
                                         'text': 'He did not leave because of the letter, though '
                                                 'the letter is what the village said. He left '
                                                 'because the light no longer required anyone to '
                                                 'be awake for it. The cat went with him in a '
                                                 'basket and objected for the length of the '
                                                 'journey.'},
                                        {'chapter_id': 3,
                                         'end_time': 274.1,
                                         'score': 0.322314,
                                         'start_time': 254.3,
                                         'text': 'The cat went with him in a basket and objected '
                                                 'for the length of the journey. He took the '
                                                 'ledgers, all thirty-four of them, and the '
                                                 'drawing from the newspaper. The lighthouse at '
                                                 'Kessel Point is still lit, and no one has '
                                                 'named it yet.'}],
                          'retry_count': 0,
                          'self_check': {'citation_coverage': 1.0,
                                         'citations_valid': True,
                                         'cited': True,
                                         'claims_examined': 0,
                                         'grounded': True,
                                         'invented_citations': [],
                                         'no_spoilers': True,
                                         'passed': True,
                                         'refusal': False,
                                         'spoiler_breaches': [],
                                         'unsupported_claims': []},
                          'top_k': 15,
                          'warnings': ['llm query analysis unavailable; used rule-based '
                                       'classifier']},
 'What happened to the lighthouse?': {'answer': 'A canned answer. [ch1 0:12]',
                                      'audio_references': [{'chapter_id': 1,
                                                            'end_time': 18.9,
                                                            'label': '[ch1 0:00]',
                                                            'start_time': 0.0}],
                                      'chunks_total': 17,
                                      'chunks_visible': 17,
                                      'query_scope': 'narrow',
                                      'query_type': 'factual',
                                      'requery_count': 0,
                                      'retrieved': [{'chapter_id': 1,
                                                     'end_time': 18.9,
                                                     'score': 0.576084,
                                                     'start_time': 0.0,
                                                     'text': 'The lighthouse at Kessel Point had '
                                                             'stood for ninety years before '
                                                             'anyone thought to name it. It sat '
                                                             'on a spur of black rock that the '
                                                             'sea had been patiently '
                                                             "dismantling. The keeper's name was "
                                                             'Elias Thorn, and he had served the '
                                                             'light for thirty-one years.'},
                                                    {'chapter_id': 3,
                                                     'end_time': 214.9,
                                                     'score': 0.476378,
                                                     'start_time': 188.5,
                                                     'text': 'The Board wrote to him in the '
                                                             'third winter after the Marianne. '
                                                             'The light was to be automated, and '
                                                             "the keeper's post discontinued. "
                                                             'Elias read the letter twice, then '
                                                             'went up and wound the clockwork as '
                                                             'usual. The engineers came in April '
                                                             'and took nine days to do what he '
                                                             'had done nightly.'},
                                                    {'chapter_id': 3,
                                                     'end_time': 274.1,
                                                     'score': 0.577363,
                                                     'start_time': 254.3,
                                                     'text': 'The cat went with him in a basket '
                                                             'and objected for the length of the '
                                                             'journey. He took the ledgers, all '
                                                             'thirty-four of them, and the '
                                                             'drawing from the newspaper. The '
                                                             'lighthouse at Kessel Point is '
                                                             'still lit, and no one has named it '
                                                             'yet.'}],
                                      'retry_count': 0,
                                      'self_check': {'citation_coverage': 1.0,
                                                     'citations_valid': True,
                                                     'cited': True,
                                                     'claims_examined': 0,
                                                     'grounded': True,
                                                     'invented_citations': [],
                                                     'no_spoilers': True,
                                                     'passed': True,
                                                     'refusal': False,
                                                     'spoiler_breaches': [],
                                                     'unsupported_claims': []},
                                      'top_k': 3,
                                      'warnings': ['llm query analysis unavailable; used '
                                                   'rule-based classifier']},
 'Who was the keeper?': {'answer': 'A canned answer. [ch1 0:12]',
                         'audio_references': [{'chapter_id': 1,
                                               'end_time': 18.9,
                                               'label': '[ch1 0:00]',
                                               'start_time': 0.0},
                                              {'chapter_id': 1,
                                               'end_time': 30.8,
                                               'label': '[ch1 0:12]',
                                               'start_time': 12.1}],
                         'chunks_total': 17,
                         'chunks_visible': 17,
                         'query_scope': 'narrow',
                         'query_type': 'factual',
                         'requery_count': 0,
                         'retrieved': [{'chapter_id': 1,
                                        'end_time': 18.9,
                                        'score': 0.322936,
                                        'start_time': 0.0,
                                        'text': 'The lighthouse at Kessel Point had stood for '
                                                'ninety years before anyone thought to name it. '
                                                'It sat on a spur of black rock that the sea had '
                                                "been patiently dismantling. The keeper's name "
                                                'was Elias Thorn, and he had served the light '
                                                'for thirty-one years.'},
                                       {'chapter_id': 1,
                                        'end_time': 30.8,
                                        'score': 0.555612,
                                        'start_time': 12.1,
                                        'text': "The keeper's name was Elias Thorn, and he had "
                                                'served the light for thirty-one years. He had '
                                                'never missed a single night, not even the '
                                                'winter his wife died. The villagers at Kessel '
                                                'rarely spoke to him, and he rarely gave them '
                                                'reason to.'},
                                       {'chapter_id': 3,
                                        'end_time': 214.9,
                                        'score': 0.369004,
                                        'start_time': 188.5,
                                        'text': 'The Board wrote to him in the third winter '
                                                'after the Marianne. The light was to be '
                                                "automated, and the keeper's post discontinued. "
                                                'Elias read the letter twice, then went up and '
                                                'wound the clockwork as usual. The engineers '
                                                'came in April and took nine days to do what he '
                                                'had done nightly.'}],
                         'retry_count': 0,
                         'self_check': {'citation_coverage': 1.0,
                                        'citations_valid': True,
                                        'cited': True,
                                        'claims_examined': 0,
                                        'grounded': True,
                                        'invented_citations': [],
                                        'no_spoilers': True,
                                        'passed': True,
                                        'refusal': False,
                                        'spoiler_breaches': [],
                                        'unsupported_claims': []},
                         'top_k': 3,
                         'warnings': ['llm query analysis unavailable; used rule-based '
                                      'classifier']}}


# The exact string handed to the model. The single highest-leverage golden in the repo: it pins
# the chunker's output, chronological ordering, de-duplication, the `[chN M:SS]` header format
# and the token-budget trim all at once. A change here is a change to the prompt, and every
# measured number in this project assumes today's prompt.
GOLDEN_ASSEMBLED_CONTEXT = (
    "[ch1 0:00] The lighthouse at Kessel Point had stood for ninety years before anyone thought "
    "to name it. It sat on a spur of black rock that the sea had been patiently dismantling. The "
    "keeper's name was Elias Thorn, and he had served the light for thirty-one years.\n\n"
    "[ch1 0:12] The keeper's name was Elias Thorn, and he had served the light for thirty-one "
    "years. He had never missed a single night, not even the winter his wife died. The villagers "
    "at Kessel rarely spoke to him, and he rarely gave them reason to.\n\n"
    "[ch3 3:08] The Board wrote to him in the third winter after the Marianne. The light was to "
    "be automated, and the keeper's post discontinued. Elias read the letter twice, then went up "
    "and wound the clockwork as usual. The engineers came in April and took nine days to do what "
    "he had done nightly."
)

# The `query_graph` fixture has no model at all, so all three LLM stages fail open. Pinned as an
# equality rather than a membership check: this asserts the strings, their order, and that the
# reducer concatenated them — three things that would otherwise need three separate tests, and
# the ordering is what the streaming endpoint currently gets wrong.
GOLDEN_GRAPH_ERRORS = [
    "llm query analysis unavailable; used rule-based classifier",
    "relevance scoring unavailable; kept all chunks unscored",
    "generation unavailable; returned excerpts instead",
]

# The SSE contract the Streamlit frontend is written against.
GOLDEN_SSE_VOCABULARY = ["done", "stage", "start", "token"]
GOLDEN_SSE_SHAPE = ["stage", "start", "token", "stage", "done"]
GOLDEN_SSE_STAGES = [
    "analyse_query",
    "spoiler_filter",
    "faiss_search",
    "score_relevance",
    "context_assembly",
    "generate",
    "self_check",
    "spoiler_postcondition",
]


def test_ask_response_is_unchanged(client):
    """The whole pipeline plus `build_ask_response`, for three questions of different shapes.

    One factual/narrow, one factual/narrow with a different answer span, and one summary/broad —
    the last matters because `analyse_query` raises `top_k` to 15 for it, so it is the only one
    of the three that exercises the wide-retrieval path and the context budget.
    """
    for question, expected in GOLDEN_ASK.items():
        actual = normalise(
            client.post("/qa/ask", json={"query": question, "book_id": "kessel-point"}).json()
        )
        assert actual == expected, f"the response for {question!r} changed"


def test_assembled_context_is_unchanged(query_graph):
    final = query_graph.invoke(new_query_state("Who was the keeper?", "kessel-point"))
    assert final["assembled_context"] == GOLDEN_ASSEMBLED_CONTEXT


def test_the_full_run_error_list_is_unchanged(query_graph):
    final = query_graph.invoke(new_query_state("Who was the keeper?", "kessel-point"))
    assert final["errors"] == GOLDEN_GRAPH_ERRORS


def test_the_sse_event_vocabulary_is_unchanged(client):
    """A new event kind is a frontend change, not an implementation detail."""
    events = sse_events(
        client.post("/qa/ask/stream", json={"query": "Who was the keeper?", "book_id": "kessel-point"})
    )
    assert sorted({kind for kind, _ in events}) == GOLDEN_SSE_VOCABULARY


def test_the_sse_event_order_is_unchanged(client):
    """Collapsed to transitions, because the number of token events is not a contract.

    `stage` before `start` before tokens before `done` is: the reader learns what is happening,
    then the answer area is cleared, then it fills, then the full payload replaces it. Reordering
    any of those is visible to a user.
    """
    events = sse_events(
        client.post("/qa/ask/stream", json={"query": "Who was the keeper?", "book_id": "kessel-point"})
    )
    kinds = [kind for kind, _ in events]
    transitions = [k for i, k in enumerate(kinds) if i == 0 or kinds[i - 1] != k]
    assert transitions == GOLDEN_SSE_SHAPE


def test_the_streamed_stages_are_unchanged(client):
    """Every node the answer passed through, in order, as the browser sees it.

    This is the SSE-side twin of `test_streaming_yields_one_update_per_node`: an unannounced LLM
    stage shows up here as an extra name, and with a hosted provider an extra stage is an extra
    bill on every question.
    """
    events = sse_events(
        client.post("/qa/ask/stream", json={"query": "Who was the keeper?", "book_id": "kessel-point"})
    )
    stages = [json.loads(data) for kind, data in events if kind == "stage"]
    assert stages == GOLDEN_SSE_STAGES
