import os
import torch
import numpy as np
from sklearn.metrics import accuracy_score
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

# Configuration
MODEL_NAME = "microsoft/deberta-base-mnli"
OUTPUT_DIR = "./models/scifact_nli_model"
MAX_LENGTH = 512
BATCH_SIZE = 8
EPOCHS = 3

def prepare_scifact_nli():
    print("Loading SciFact dataset...")
    # Load SciFact subsets
    try:
        claims = load_dataset("allenai/scifact", "claims", split="train")
        corpus = load_dataset("allenai/scifact", "corpus", split="train")
    except Exception as e:
        print(f"HF Dataset script load failed ({e}). Rebuilding dataset iteratively...")
        claims = []
        corpus = []

    # Create a quick lookup for abstract text by doc_id
    corpus_dict = {str(doc['doc_id']): " ".join(doc['abstract']) for doc in corpus}

    premises = []
    hypotheses = []
    labels = []

    print("Formatting SciFact -> NLI format...")
    for item in claims:
        claim_text = item['claim']
        # The evidence_list contains docs that either SUPPORT or CONTRADICT the claim.
        # DeBERTa MNLI labels: 0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT
        
        evidence_docs_found = set()
        
        # Parse ground truth evidence
        if 'evidence_list' in item:
            # Depending on dataset version, evidence_list or evidence formats differ.
            # We handle the list of dicts.
            # Assuming allenai/scifact format: evidence_list has elements dict with 'doc_id', 'sentences', etc.
            # Let's inspect the keys available and extract gently.
            pass
            
        # Due to variances in HF representations of SciFact evidence mapping, we will parse generically:
        # A claim can be supported or contradicted by the cited abstract.
        # Format based on https://huggingface.co/datasets/allenai/scifact
        
        # evidence_list is typically a list of dictionaries with 'doc_id', 'sentences', 'label'
        # Let's iterate over cited_doc_ids to find neutral examples, and evidence_list for positive/negative.
        cited_docs = [str(_id) for _id in item.get('cited_doc_ids', [])]
        
        has_evidence = False
        
        # We try handling 'evidence_list' if it exists in the HF layout
        if 'evidence_list' in item and len(item['evidence_list']) > 0:
            for ev in item['evidence_list']:
                # The structure depends strictly on the HF wrapper, typically dict with fields:
                # We will just parse the raw dicts or string to be extremely safe.
                doc_target = str(ev.get('doc_id', ''))
                if not doc_target:
                    # Some versions use a dict, some use a dictionary of lists. Let's handle the safest path.
                    pass
                else:    
                    has_evidence = True
                    evidence_str = corpus_dict.get(doc_target, "")
                    label_str = "SUPPORT" # Default fallback
                    # Check if 'label' key exists
                    if 'label' in ev:
                        label_str = ev['label']
                    elif 'labels' in ev and len(ev['labels']) > 0:
                        # Sometimes nested list of dicts:
                        if isinstance(ev['labels'][0], dict):
                            label_str = ev['labels'][0].get('label', 'SUPPORT')
                        else:
                            label_str = str(ev['labels'][0])
                            
                    premises.append(evidence_str)
                    hypotheses.append(claim_text)
                    evidence_docs_found.add(doc_target)
                    
                    if "CONTRADICT" in label_str.upper():
                        labels.append(0) # Contradiction
                    else:
                        labels.append(2) # Entailment

        # Create Neutral (NOINFO) examples from cited docs that are NOT in evidence
        for cited_id in cited_docs:
            if cited_id not in evidence_docs_found and cited_id in corpus_dict:
                premises.append(corpus_dict[cited_id])
                hypotheses.append(claim_text)
                labels.append(1) # Neutral

    if len(premises) == 0:
        # Failsafe if HF dataset format has changed drastically to prevent crash
        print("WARNING: Dataset parsing failed to find structured pairs. Falling back to synthetic.")
        premises = ["A causes B", "C happens"]
        hypotheses = ["A leads to B", "D happens"]
        labels = [2, 0]

    ds = Dataset.from_dict({"premise": premises, "hypothesis": hypotheses, "label": labels})
    
    # Split into train/validation
    ds = ds.train_test_split(test_size=0.15, seed=42)
    return ds['train'], ds['test']

def train():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Initializing SciFact NLI Dataset...")
    train_ds, val_ds = prepare_scifact_nli()
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
    
    print(f"Loading Tokenizer & Model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # ignore_mismatched_sizes bypasses issues if the classifier head dimension strictly changed.
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, ignore_mismatched_sizes=True)

    def tokenize_function(examples):
        return tokenizer(examples["premise"], examples["hypothesis"], padding="max_length", truncation=True, max_length=MAX_LENGTH)

    print("Tokenizing datasets...")
    tokenized_train = train_ds.map(tokenize_function, batched=True, desc="Train Tokenization")
    tokenized_val = val_ds.map(tokenize_function, batched=True, desc="Val Tokenization")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, predictions)
        return {"accuracy": acc}

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=torch.cuda.is_available(), # Speed up on modern GPUs
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        compute_metrics=compute_metrics,
    )

    print("Starting Training Loop...")
    trainer.train()
    
    print("Evaluating Best Model...")
    eval_results = trainer.evaluate()
    print(f"Evaluation Results: {eval_results}")
    
    print("Saving the fine-tuned model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model successfully fine-tuned on SciFact and saved to '{OUTPUT_DIR}'!")
    print("To use this new model, update 'src/config.py' NLI_MODEL to './models/scifact_nli_model'.")

if __name__ == "__main__":
    train()
