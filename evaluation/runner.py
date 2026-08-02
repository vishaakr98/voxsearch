from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from app.nodes.chunking.chunk import Chunk, Chunker, Segment
from app.nodes.embedding.embed import Embedder
from app.nodes.retrieval.query_analysis import analyse_query
from app.services.faiss_service import build_index
from evaluation import metrics
from evaluation.dataset import EvalDataset, EvalQuestion, count_relevant, is_relevant

CUTOFFS = (1, 3, 5, 10)
RETRIEVE_DEPTH = 10


@dataclass(frozen=True)
class EvalConfig:
    chunk_size: int = 254
    overlap_ratio: float = 0.20
    embedding_model: str = "all-MiniLM-L6-v2"

    @property
    def overlap_tokens(self) -> int:
        return int(self.chunk_size * self.overlap_ratio)

    def label(self) -> str:
        return f"size={self.chunk_size} overlap={self.overlap_ratio:.2f}"


@dataclass(frozen=True)
class QuestionOutcome:
    question: str
    query_type_expected: str
    query_type_predicted: str
    chosen_top_k: int
    first_hit_rank: int | None
    total_relevant: int
    within_chosen_top_k: bool
    retrieved: tuple[tuple[float, int, str], ...] = ()

    @property
    def missed_entirely(self) -> bool:
        return self.first_hit_rank is None


@dataclass(frozen=True)
class EvalResult:
    config: EvalConfig
    corpus_chunks: int
    scored: int
    unanswerable: tuple[str, ...]
    hit_at: dict[int, float]
    recall_at: dict[int, float]
    precision_at_5: float
    mrr: float
    ndcg_at_5: float
    random_hit_at: dict[int, float]
    classifier_accuracy: float
    per_question: tuple[QuestionOutcome, ...] = field(default=())


def build_corpus(segments: Sequence[Segment], config: EvalConfig, embedder: Embedder):
    chunker = Chunker(
        embedder.tokenizer, size_tokens=config.chunk_size, overlap_tokens=config.overlap_tokens
    )
    chunks = chunker.chunk(segments)
    return chunks, build_index(chunks, embedder.encode_chunks(chunks), embedder.model_name)


def evaluate_question(
    question: EvalQuestion, chunks: Sequence[Chunk], index, embedder: Embedder
) -> tuple[QuestionOutcome, list[bool]]:
    analysis = analyse_query({"query": question.question})  # type: ignore[arg-type]
    hits = index.search(embedder.encode([question.question])[0], top_k=RETRIEVE_DEPTH)
    relevances = [is_relevant(hit.chunk, question) for hit in hits]

    first_hit = next((i for i, flag in enumerate(relevances, start=1) if flag), None)
    chosen = analysis["top_k"]
    outcome = QuestionOutcome(
        question=question.question,
        query_type_expected=question.query_type,
        query_type_predicted=analysis["query_type"],
        chosen_top_k=chosen,
        first_hit_rank=first_hit,
        total_relevant=count_relevant(chunks, question),
        within_chosen_top_k=first_hit is not None and first_hit <= chosen,
        retrieved=tuple(
            (round(hit.score, 3), hit.chunk.chapter_id, hit.chunk.text[:70]) for hit in hits[:5]
        ),
    )
    return outcome, relevances


def run_eval(
    segments: Sequence[Segment],
    dataset: EvalDataset,
    config: EvalConfig,
    embedder: Embedder,
) -> EvalResult:
    chunks, index = build_corpus(segments, config, embedder)

    outcomes: list[QuestionOutcome] = []
    relevance_lists: list[list[bool]] = []
    unanswerable: list[str] = []

    for question in dataset.questions:
        outcome, relevances = evaluate_question(question, chunks, index, embedder)
        if outcome.total_relevant == 0:
            unanswerable.append(question.question)
            continue
        outcomes.append(outcome)
        relevance_lists.append(relevances)

    scored = len(outcomes)
    hit_at = {
        k: metrics.mean([metrics.hit_at_k(r, k) for r in relevance_lists]) for k in CUTOFFS
    }
    recall_at = {
        k: metrics.mean(
            [
                metrics.recall_at_k(r, k, o.total_relevant)
                for r, o in zip(relevance_lists, outcomes)
            ]
        )
        for k in CUTOFFS
    }
    gains = [[1.0 if flag else 0.0 for flag in r] for r in relevance_lists]

    return EvalResult(
        config=config,
        corpus_chunks=len(chunks),
        scored=scored,
        unanswerable=tuple(unanswerable),
        hit_at=hit_at,
        recall_at=recall_at,
        precision_at_5=metrics.mean([metrics.precision_at_k(r, 5) for r in relevance_lists]),
        mrr=metrics.mean([metrics.reciprocal_rank(r) for r in relevance_lists]),
        ndcg_at_5=metrics.mean(
            [metrics.ndcg_at_k(g, 5, o.total_relevant) for g, o in zip(gains, outcomes)]
        ),
        random_hit_at={
            k: metrics.mean(
                [metrics.random_hit_at_k(len(chunks), o.total_relevant, k) for o in outcomes]
            )
            for k in CUTOFFS
        },
        classifier_accuracy=metrics.mean(
            [
                1.0 if o.query_type_predicted == o.query_type_expected else 0.0
                for o in outcomes
            ]
        ),
        per_question=tuple(outcomes),
    )
