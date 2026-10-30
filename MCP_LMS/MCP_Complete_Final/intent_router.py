"""Small local sentence-embedding classifier that picks which SQL template a spoken query asks for.

Every example question in sql_templates is embedded once with all-MiniLM-L6-v2 (22M
parameters, models/intent_encoder); a query takes the label of its most similar examples.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "intent_encoder"
TOP_K = 3   # nearest examples that vote on the label
MIN_SIMILARITY = 0.6  # a query this far from every template example goes to Gemini


class IntentClassifier:
    def __init__(self, labeled_examples, model_dir=DEFAULT_MODEL):
        # read only the local copy; never reach out to the Hub
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).eval()
        self.labels = [label for label, _ in labeled_examples]
        self.examples = self.embed([example for _, example in labeled_examples])

    def embed(self, texts):
        """Unit-length mean-pooled sentence embeddings, as all-MiniLM-L6-v2 was trained to produce."""
        torch = self._torch
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(pooled, dim=-1)

    def classify(self, query):
        """Return (label, similarity): the majority label among the TOP_K nearest examples,
        and the best similarity any example with that label reached."""
        similarities = (self.examples @ self.embed([query])[0]).tolist()
        nearest = sorted(range(len(similarities)), key=similarities.__getitem__, reverse=True)[:TOP_K]
        votes = {}
        for i in nearest:
            votes[self.labels[i]] = votes.get(self.labels[i], 0) + 1
        # ties go to the label whose example came closest
        label = max(votes, key=lambda l: (votes[l], max(similarities[i] for i in nearest if self.labels[i] == l)))
        return label, max(similarities[i] for i in nearest if self.labels[i] == label)
