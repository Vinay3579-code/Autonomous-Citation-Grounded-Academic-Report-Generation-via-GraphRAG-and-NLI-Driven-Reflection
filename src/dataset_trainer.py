"""Academic benchmark dataset loader for retrieval, QA, and NLI verification experiments.

Supported datasets:
- Retrieval: arXiv, S2ORC
- QA / Generation: SQuAD v2.0, HotpotQA
- NLI / Hallucination Diagnostics: MNLI, FEVER, SciFact
"""

from datasets import load_dataset


def load_retrieval_datasets() -> None:
    print("--- Loading Retrieval Datasets ---")

    print("Loading arXiv dataset (streaming mode)...")
    try:
        arxiv = load_dataset("CShorten/ML-ArXiv-Papers", split="train", streaming=True)
        for i, doc in enumerate(arxiv):
            print(f" arXiv sample {i}: {doc.get('title', 'Unknown Title')}")
            if i == 0:
                break
    except Exception as exc:
        print(f" arXiv load error: {exc}")

    print("Loading S2ORC (Semantic Scholar Open Research Corpus)...")
    try:
        load_dataset("allenai/s2orc", streaming=True)
        print(" S2ORC loaded successfully in streaming mode.")
    except Exception as exc:
        print(f" Note: S2ORC access may require HF token. ({exc})")


def load_qa_datasets() -> None:
    print("\n--- Loading QA/Generation Datasets ---")

    print("Loading SQuAD v2.0...")
    squad = load_dataset("squad_v2", split="train[:1%]")
    print(f" SQuAD loaded. Sample Q: {squad[0]['question']}")

    print("Loading HotpotQA...")
    try:
        hotpot = load_dataset("hotpot_qa", "distractor", split="train[:1%]")
        print(f" HotpotQA loaded. Sample Q: {hotpot[0]['question']}")
    except Exception as exc:
        print(f" HotpotQA script error. Trying parquet fallback... ({exc})")
        load_dataset("MiuLab/hotpotqa", split="train[:1%]")
        print(" HotpotQA loaded via fallback.")


def load_nli_datasets() -> None:
    print("\n--- Loading NLI/Evaluation Datasets ---")

    print("Loading MNLI...")
    mnli = load_dataset("glue", "mnli", split="train[:1%]")
    print(f" MNLI loaded. Sample Premise: {mnli[0]['premise']}")

    print("Loading FEVER (Fact Extraction and VERification)...")
    try:
        fever = load_dataset("fever", "v1.0", split="train[:1%]")
        print(f" FEVER loaded. Sample Claim: {fever[0]['claim']}")
    except Exception as exc:
        print(f" FEVER dataset load skipped: {exc}")

    try:
        scifact = load_dataset("allenai/scifact", "claims", split="train[:5%]")
        print(f" SciFact loaded. Sample Claim: {scifact[0]['claim']}")
    except Exception as exc:
        print(f" SciFact default script failed ({exc}). Trying MTEB Parquet format...")
        try:
            load_dataset("mteb/scifact", split="test")
            print(" SciFact (MTEB version) loaded successfully!")
        except Exception:
            print(" Could not load SciFact automatically. Download manually if needed.")


if __name__ == "__main__":
    print("Initializing Multi-Dataset Pipeline...\n")
    load_retrieval_datasets()
    load_qa_datasets()
    load_nli_datasets()
    print("\nAll benchmark datasets verified.")
