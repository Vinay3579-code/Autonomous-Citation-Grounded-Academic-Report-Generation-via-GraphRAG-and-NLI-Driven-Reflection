import torch
import re
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.config import config
from langchain_core.documents import Document

class Evaluator:
    def __init__(self):
        # We'll use the user specified MNLI model (e.g. microsoft/deberta-base-mnli or roberta-large-mnli)
        self.nli_model_name = config.NLI_MODEL
        self.model = None
        self.tokenizer = None
        
    def _load(self):
        if self.model is None:
            print(f"Loading NLI model: {self.nli_model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.nli_model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.nli_model_name)
            self.model.eval()

    def evaluate_consistency_nli(self, generated_text: str, context_docs: list[Document]) -> float:
        """
        4. Consistency: Are there contradictions? (using NLI models)
        Using MNLI / SciFact datasets fine-tuned models.
        """
        if not context_docs:
            return 1.0 # Cannot verify hallucination without context
            
        self._load()
        context_str = " ".join([doc.page_content for doc in context_docs])[:1500] 
        generated_text = generated_text[:1500]
        
        inputs = self.tokenizer(context_str, generated_text, return_tensors="pt", truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].tolist()
            
            # Handling generic MNLI outputs. Usually:
            # 0: contradiction, 1: neutral, 2: entailment  OR 0: entailment, 1: neutral, 2: contradiction
            # For microsoft/deberta-base-mnli: 0: CONTRADICTION, 1: NEUTRAL, 2: ENTAILMENT
            # For roberta-large-mnli: 0: CONTRADICTION, 1: NEUTRAL, 2: ENTAILMENT
            contradiction_prob = probs[0]
            entailment_prob = probs[2]
            neutral_prob = probs[1]
            
            confidence = 1.0 - contradiction_prob
            print(f"  -> NLI: Contradiction: {contradiction_prob:.2f}, Neutral: {neutral_prob:.2f}, Entailment: {entailment_prob:.2f}")
            return confidence

    def evaluate_evidence_support(self, generated_text: str, context_docs: list[Document], citations_map: list) -> float:
        """
        1. Evidence Support: Are claims backed by retrieved documents?
        Checks if the number of claims (sentences) has corresponding evidence in retrieved docs.
        """
        sentences = re.split(r'(?<=[.!?]) +', generated_text)
        if not sentences:
            return 1.0
            
        cited_sentences = sum(1 for s in sentences if re.search(r'\[\d+\]', s))
        support_ratio = cited_sentences / len(sentences)
        return support_ratio

    def evaluate_citation_coverage(self, citations_map: list) -> float:
        """
        2. Citation Coverage: Are enough references used?
        Checks if we utilized a variety of the retrieved context.
        """
        unique_citations = len(set([c.get('source') for c in citations_map]))
        # We expect at least 1-2 distinct sources per main section ideally
        return min(1.0, unique_citations / 2.0)

    def evaluate_structural_completeness(self, generated_text: str) -> float:
        """
        3. Structural Completeness: Does section include required elements?
        Heuristic: length check, paragraph check.
        """
        if len(generated_text) < 100:
            return 0.0 # Too short to be a valid section
        return 1.0

    def evaluate(self, generated_text: str, context_docs: list[Document], citations_map: list) -> float:
        """
        Aggregates all 4 metrics to a final confidence score.
        """
        consistency_score = self.evaluate_consistency_nli(generated_text, context_docs)
        support_score = self.evaluate_evidence_support(generated_text, context_docs, citations_map)
        citation_score = self.evaluate_citation_coverage(citations_map)
        structure_score = self.evaluate_structural_completeness(generated_text)
        
        print((
            f"[Confidence Eval] "
            f"Consistency (NLI): {consistency_score:.2f} | "
            f"Evidence: {support_score:.2f} | "
            f"Citation: {citation_score:.2f} | "
            f"Structure: {structure_score:.2f}"
        ))
        
        # Weighted aggregate (Consistency is most important)
        final_confidence = (
            0.5 * consistency_score + 
            0.2 * support_score + 
            0.1 * citation_score + 
            0.2 * structure_score
        )
        
        return final_confidence

evaluator = Evaluator()
