"""Structured financial sentiment & event-shock scoring pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Protocol

import pandas as pd

POS_WEIGHTS: Dict[str, float] = {
    "beat": 0.75,
    "beats": 0.75,
    "surge": 0.80,
    "surges": 0.80,
    "raise": 0.70,
    "raises": 0.70,
    "upgrade": 0.75,
    "upgrades": 0.75,
    "record": 0.60,
    "strong": 0.55,
    "expansion": 0.55,
    "buyback": 0.50,
    "partnership": 0.45,
    "growth": 0.50,
    "outperform": 0.70,
}

NEG_WEIGHTS: Dict[str, float] = {
    "miss": -0.75,
    "misses": -0.75,
    "cut": -0.70,
    "cuts": -0.70,
    "warn": -0.70,
    "warns": -0.70,
    "downgrade": -0.80,
    "bottleneck": -0.60,
    "probe": -0.65,
    "regulatory": -0.45,
    "softening": -0.55,
    "overhang": -0.55,
    "weaker": -0.65,
    "decline": -0.60,
    "loss": -0.70,
}

NEGATIONS = {"not", "no", "never", "neither", "without", "fails", "failed"}
INTENSIFIERS = {"sharply": 1.3, "significantly": 1.25, "strongly": 1.25, "major": 1.2, "record": 1.2}

EVENT_PATTERNS: Dict[str, tuple] = {
    "earnings": ("earnings", "revenue", "bookings", "margin", "dividend"),
    "guidance": ("guidance", "outlook", "estimates", "consensus"),
    "regulatory": ("probe", "regulatory", "antitrust", "sec"),
    "corporate_action": ("buyback", "partnership", "acquisition", "merger"),
}


@dataclass(frozen=True)
class SentimentResult:
    """Structured output for a scored financial headline."""

    headline: str
    score: float
    confidence: float
    event_type: str
    matched_terms: List[str]


class SentimentScorer(Protocol):
    """Protocol allowing drop-in replacement with an LLM or FinBERT scorer."""

    def score_headline(self, headline: str) -> SentimentResult:
        ...


class LexiconSentimentScorer:
    """Deterministic financial NLP scorer with negation-window and event-type extraction."""

    _token_re = re.compile(r"[a-z]+")

    def score_headline(self, headline: str) -> SentimentResult:
        """Score a financial headline into [-1.0, 1.0] with event tag and confidence."""
        tokens = self._token_re.findall(headline.lower())
        raw_sum = 0.0
        matched: List[str] = []

        for idx, tok in enumerate(tokens):
            weight = POS_WEIGHTS.get(tok) or NEG_WEIGHTS.get(tok)
            if weight is None:
                continue

            # Check 2-token negation window before the sentiment term
            window = tokens[max(0, idx - 2) : idx]
            if any(w in NEGATIONS for w in window):
                weight = -0.85 * weight
                matched.append(f"~{tok}")
            else:
                matched.append(tok)

            boost = 1.0
            for w in window:
                if w in INTENSIFIERS:
                    boost = max(boost, INTENSIFIERS[w])
            raw_sum += weight * boost

        # Smooth squashing to [-1, 1]
        score = float(max(-1.0, min(1.0, raw_sum / 1.5))) if matched else 0.0
        confidence = float(min(0.98, 0.35 + 0.22 * len(matched))) if matched else 0.20

        event_type = "general"
        token_set = set(tokens)
        for ev, kws in EVENT_PATTERNS.items():
            if token_set.intersection(kws):
                event_type = ev
                break

        return SentimentResult(
            headline=headline,
            score=round(score, 4),
            confidence=round(confidence, 4),
            event_type=event_type,
            matched_terms=matched,
        )

    def score_dataframe(self, news_df: pd.DataFrame) -> pd.DataFrame:
        """Score a news DataFrame and aggregate daily symbol-level sentiment."""
        if news_df.empty:
            return pd.DataFrame(columns=["date", "symbol", "sentiment_score", "news_count"])

        scores = [self.score_headline(h).score for h in news_df["headline"]]
        scored = news_df.copy()
        scored["sentiment_score"] = scores
        agg = (
            scored.groupby(["date", "symbol"], as_index=False)
            .agg(sentiment_score=("sentiment_score", "mean"), news_count=("sentiment_score", "count"))
        )
        return agg

    def score_batch(self, headlines: Iterable[str]) -> List[SentimentResult]:
        """Score an iterable of headlines."""
        return [self.score_headline(h) for h in headlines]
