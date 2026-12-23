"""
English text normalization, clinical keyword taxonomy, and frozen Transformer
hidden-state / emotion-logit extraction.
"""

from typing import Dict, List, Any, Optional

import numpy as np

CLINICAL_TOPIC_TAXONOMY: Dict[str, List[str]] = {
    "Interpersonal Conflict & Anger": [
        "never listen", "dont listen", "not listening", "listen to me", "ignore me",
        "shouting", "screaming", "argument", "fed up", "nobody cares",
        "hate", "fight", "shut up", "leave me alone",
    ],
    "Workplace & Life Stress": [
        "deadline", "workload", "boss", "burnout", "pressure", "money", "loan",
        "bills", "overwhelmed", "fatigue", "tired", "exhausted", "insomnia", "no sleep",
    ],
    "Emotional & Panic States": [
        "panic", "anxiety", "depression", "fear", "scared", "afraid",
        "stress", "shaking", "tremor", "crying", "tears", "hopeless",
    ],
    "Health & Somatic Symptoms": [
        "nausea", "vomiting", "pain", "weakness", "fever",
        "pet scan", "biopsy", "chemo", "chemotherapy", "radiation",
    ],
    "Positive & Coping Moments": [
        "relief", "happy", "celebrate", "cleared", "remission",
        "grateful", "meditation", "yoga", "pranayama", "recovery", "support group",
    ],
}


def detect_language(text: str) -> str:
    """English-only pipeline."""
    return "English"


def extract_clinical_entities(text: str) -> Dict[str, List[str]]:
    if not text or not text.strip():
        return {}
    tl = text.lower()
    found: Dict[str, List[str]] = {}
    for category, terms in CLINICAL_TOPIC_TAXONOMY.items():
        hits = [term for term in terms if term in tl]
        if hits:
            found[category] = hits
    return found


class TextEncoderExtractor:
    """
    Lazy-loaded English/pretrained Transformer encoder extracting mean-pooled hidden states
    and zero-shot emotion class probabilities.
    """

    def __init__(
        self,
        model_id: str = "j-hartmann/emotion-english-distilroberta-base",
        enable_neural: bool = True,
    ) -> None:
        self.model_id = model_id
        self.enable_neural = enable_neural
        self._loaded = False
        self.tokenizer = None
        self.model = None
        self.id2label: Dict[int, str] = {}
        self.device = "cpu"

    def _ensure_model(self) -> None:
        if self._loaded or not self.enable_neural:
            return
        self._loaded = True
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
            self.model.eval().to(self.device)
            self.id2label = getattr(self.model.config, "id2label", {})
        except Exception:
            self.tokenizer = None
            self.model = None

    def extract_embedding_and_probs(self, text: str) -> Dict[str, Any]:
        """Returns mean-pooled last hidden state and softmax emotion probabilities."""
        self._ensure_model()
        if self.model is None or self.tokenizer is None:
            return {"embedding": None, "probs": {}}

        import torch

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = self.model(**encoded, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            probs_tensor = torch.softmax(outputs.logits[0], dim=-1).cpu().numpy()

        probs = {
            str(self.id2label.get(i, i)).lower(): float(p)
            for i, p in enumerate(probs_tensor)
        }
        return {
            "embedding": pooled[0].cpu().numpy().astype(np.float32),
            "probs": probs,
        }

    def extract_batch_embeddings(
        self, texts: List[str], batch_size: int = 32
    ) -> Optional[np.ndarray]:
        """Extracts [N, hidden_dim] mean-pooled embeddings in batches for fast feature caching."""
        self._ensure_model()
        if self.model is None or self.tokenizer is None:
            return None

        import torch

        all_embs: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch_texts = [t if t.strip() else " " for t in texts[start : start + batch_size]]
            encoded = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                max_length=128,
                padding=True,
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                outputs = self.model(**encoded, output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1]
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                all_embs.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(all_embs, axis=0) if all_embs else None
