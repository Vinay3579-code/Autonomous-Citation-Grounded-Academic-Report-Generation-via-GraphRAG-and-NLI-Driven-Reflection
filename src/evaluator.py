"""Sentence-level NLI Verification & 4-Pillar Confidence Evaluator.

Fixes legacy single-blob truncation and hardcoded label indices by dynamically
reading ``model.config.id2label`` and verifying individual factual claims
against cited/retrieved source passages.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.documents import Document

from src.config import config, get_logger
from src.schemas import ClaimVerification, SectionEvaluation

logger = get_logger(__name__)

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "been", "into", "their", "these", "those", "which", "such",
    "also", "can", "may", "will", "not", "but", "its", "more", "than", "using",
}


def resolve_nli_label_indices(id2label: dict[int, str] | dict[str, str]) -> dict[str, int]:
    """Map semantic NLI classes ('contradiction', 'neutral', 'entailment') to logit indices."""
    mapping: dict[str, int] = {}
    for raw_idx, raw_label in id2label.items():
        idx = int(raw_idx)
        label = str(raw_label).strip().lower()
        if "contra" in label or "refute" in label:
            mapping["contradiction"] = idx
        elif "entail" in label or "support" in label:
            mapping["entailment"] = idx
        elif "neutral" in label or "not" in label or "noinfo" in label:
            mapping["neutral"] = idx

    # Safe fallback for standard MNLI ordering if model config uses LABEL_0/1/2
    if "contradiction" not in mapping:
        mapping["contradiction"] = 0
    if "neutral" not in mapping:
        mapping["neutral"] = 1 if len(id2label) >= 3 else 0
    if "entailment" not in mapping:
        mapping["entailment"] = 2 if len(id2label) >= 3 else 1
    return mapping


def _extract_factual_sentences(text: str, max_sentences: int = 12) -> list[str]:
    """Extract prose/bullet claims while skipping markdown headings and table rules."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#") or stripped.startswith("|") or re.match(r"^[-*_]{3,}$", stripped):
            continue
        stripped = re.sub(r"^[-*•]\s+", "", stripped)
        cleaned_lines.append(stripped)

    joined = " ".join(cleaned_lines)
    raw_sentences = re.split(r"(?<=[.!?])\s+", joined)
    sentences = [s.strip() for s in raw_sentences if len(s.strip()) >= 25]
    return sentences[:max_sentences]


def _lexical_claim_score(sentence: str, premise: str) -> ClaimVerification:
    """Deterministic lexical overlap proxy used when neural NLI is disabled or offline."""
    sent_words = {
        w for w in re.findall(r"\b[a-z0-9]{3,}\b", sentence.lower()) if w not in _STOPWORDS
    }
    prem_words = {
        w for w in re.findall(r"\b[a-z0-9]{3,}\b", premise.lower()) if w not in _STOPWORDS
    }
    if not sent_words:
        return ClaimVerification(
            sentence=sentence, entailment=0.5, neutral=0.5, contradiction=0.0, label="neutral"
        )
    overlap = len(sent_words & prem_words) / len(sent_words)
    entailment = round(min(1.0, overlap * 1.4), 4)
    contradiction = round(max(0.0, 0.25 - overlap), 4) if overlap < 0.1 else 0.0
    neutral = round(max(0.0, 1.0 - entailment - contradiction), 4)
    label = "entailed" if entailment >= 0.45 else ("contradicted" if contradiction > 0.2 else "neutral")
    return ClaimVerification(
        sentence=sentence,
        entailment=entailment,
        neutral=neutral,
        contradiction=contradiction,
        label=label,  # type: ignore[arg-type]
    )


class Evaluator:
    """Evaluates section quality via sentence-level NLI consistency, citations, and structure."""

    def __init__(self, nli_model_name: str | None = None, enable_nli_model: bool | None = None) -> None:
        self.nli_model_name = nli_model_name or config.nli_model
        self.enable_nli_model = (
            config.enable_nli_model if enable_nli_model is None else enable_nli_model
        )
        self.model: Any = None
        self.tokenizer: Any = None
        self.label_indices: dict[str, int] = {"contradiction": 0, "neutral": 1, "entailment": 2}
        self._load_failed = False

    def _load(self) -> bool:
        if not self.enable_nli_model or self._load_failed:
            return False
        if self.model is not None:
            return True
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            logger.info("Loading NLI model: %s", self.nli_model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.nli_model_name)
            self.model.eval()
            if torch.cuda.is_available():
                self.model = self.model.to("cuda")
            self.label_indices = resolve_nli_label_indices(
                getattr(self.model.config, "id2label", {})
            )
            logger.info("NLI label mapping resolved: %s", self.label_indices)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not load NLI model '%s' (%s); falling back to lexical verification.",
                self.nli_model_name,
                exc,
            )
            self._load_failed = True
            return False

    def _score_pair_neural(self, premise: str, hypothesis: str) -> ClaimVerification:
        import torch

        inputs = self.tokenizer(
            premise[:1800],
            hypothesis[:500],
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()

        c_prob = float(probs[self.label_indices["contradiction"]])
        e_prob = float(probs[self.label_indices["entailment"]])
        n_idx = self.label_indices["neutral"]
        n_prob = float(probs[n_idx]) if n_idx < len(probs) and n_idx not in (
            self.label_indices["contradiction"],
            self.label_indices["entailment"],
        ) else max(0.0, 1.0 - c_prob - e_prob)

        if c_prob >= max(e_prob, n_prob):
            label = "contradicted"
        elif e_prob >= max(c_prob, n_prob):
            label = "entailed"
        else:
            label = "neutral"

        return ClaimVerification(
            sentence=hypothesis,
            entailment=round(e_prob, 4),
            neutral=round(n_prob, 4),
            contradiction=round(c_prob, 4),
            label=label,  # type: ignore[arg-type]
        )

    def _select_premise_for_sentence(
        self, sentence: str, context_docs: list[Document]
    ) -> str:
        """Use the specifically cited chunk(s) if the sentence has [k] markers, else all context."""
        cited_nums = [int(m) for m in re.findall(r"\[(\d+)\]", sentence)]
        selected_texts: list[str] = []
        for num in cited_nums:
            idx = num - 1
            if 0 <= idx < len(context_docs):
                selected_texts.append(context_docs[idx].page_content)
        if selected_texts:
            return " ".join(selected_texts)
        return " ".join(doc.page_content for doc in context_docs)

    def evaluate_consistency_nli(
        self, generated_text: str, context_docs: list[Document]
    ) -> tuple[float, list[ClaimVerification], str]:
        """Run sentence-level NLI consistency verification against retrieved passages."""
        if not context_docs:
            return 1.0, [], "no_context"

        sentences = _extract_factual_sentences(generated_text)
        if not sentences:
            return 0.0, [], "no_claims"

        use_neural = self._load()
        mode = "nli" if use_neural else "lexical_fallback"
        verifications: list[ClaimVerification] = []

        for sent in sentences:
            premise = self._select_premise_for_sentence(sent, context_docs)
            if use_neural:
                verifications.append(self._score_pair_neural(premise, sent))
            else:
                verifications.append(_lexical_claim_score(sent, premise))

        # Penalize contradictions strongly while rewarding entailment
        claim_scores = [
            max(0.0, min(1.0, 1.0 - v.contradiction - 0.15 * max(0.0, v.neutral - v.entailment)))
            for v in verifications
        ]
        consistency = sum(claim_scores) / len(claim_scores)
        return round(consistency, 4), verifications, mode

    def evaluate_evidence_support(
        self, generated_text: str, context_docs: list[Document]
    ) -> float:
        """Ratio of sentences backed by explicit inline citation markers."""
        if not context_docs:
            return 1.0
        sentences = _extract_factual_sentences(generated_text, max_sentences=50)
        if not sentences:
            return 0.0
        cited = sum(1 for s in sentences if re.search(r"\[\d+\]", s))
        return round(cited / len(sentences), 4)

    def evaluate_citation_coverage(
        self, citations_map: list[Any], context_docs: list[Document]
    ) -> float:
        """Diversity of distinct cited sources relative to available context."""
        if not context_docs:
            return 1.0
        sources: set[str] = set()
        for item in citations_map:
            src = item.source if hasattr(item, "source") else item.get("source", "")
            if src:
                sources.add(src)
        target = min(2.0, float(len(context_docs)))
        return round(min(1.0, len(sources) / max(target, 1.0)), 4)

    def evaluate_structural_completeness(self, generated_text: str) -> float:
        """Check that the section has substantive academic length and formatting."""
        stripped = generated_text.strip()
        if len(stripped) < 120:
            return 0.0
        if len(stripped) < 250:
            return 0.6
        return 1.0

    def evaluate_detailed(
        self,
        generated_text: str,
        context_docs: list[Document],
        citations_map: list[Any],
        *,
        attempts: int = 1,
        reflection_triggered: bool = False,
    ) -> SectionEvaluation:
        """Compute full 4-pillar confidence audit and per-claim NLI details."""
        consistency, claims, mode = self.evaluate_consistency_nli(generated_text, context_docs)
        support = self.evaluate_evidence_support(generated_text, context_docs)
        coverage = self.evaluate_citation_coverage(citations_map, context_docs)
        structure = self.evaluate_structural_completeness(generated_text)

        overall = round(
            0.50 * consistency + 0.20 * support + 0.10 * coverage + 0.20 * structure,
            4,
        )
        logger.info(
            "[Confidence Eval | %s] NLI=%.2f | Support=%.2f | Coverage=%.2f | Structure=%.2f => Total=%.2f",
            mode,
            consistency,
            support,
            coverage,
            structure,
            overall,
        )
        return SectionEvaluation(
            consistency_nli=consistency,
            evidence_support=support,
            citation_coverage=coverage,
            structural_completeness=structure,
            overall_confidence=overall,
            attempts=attempts,
            reflection_triggered=reflection_triggered,
            verified_claims=claims,
            verification_mode=mode,
        )

    def evaluate(
        self, generated_text: str, context_docs: list[Document], citations_map: list[Any]
    ) -> float:
        """Backwards-compatible float confidence score."""
        return self.evaluate_detailed(generated_text, context_docs, citations_map).overall_confidence


evaluator = Evaluator()
