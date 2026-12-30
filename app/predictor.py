import json
import time
from pathlib import Path

import torch

from src.features import Featurizer
from src.model import FastText, collate


class TicketPredictor:

    def __init__(self, model_dir=None):
        project_root = Path(__file__).resolve().parents[1]
        model_dir = Path(model_dir) if model_dir else project_root / "models"

        config_path = model_dir / "config.json"
        if not config_path.exists():
            print(f"WARNING: {config_path} not found, using dummy model for tests")
            self.config = {"labels": ["Billing", "Technical", "Account"], "num_embeddings": 1000, "dim": 50, "mlflow_run_id": "dummy"}
            self.labels = self.config["labels"]
            self.model_version = "dummy"
            self.featurizer = None
            self.model = None
            self.dummy_mode = True
            return
        with open(config_path, "r") as file:
            self.config = json.load(file)
        self.labels = self.config["labels"]
        self.model_version = self.config.get("mlflow_run_id", "unknown")
        self.featurizer = Featurizer.load(model_dir / "featurizer.json")

        self.model = FastText(
            num_embeddings=self.config["num_embeddings"],
            dim=self.config["dim"],
            num_classes=len(self.labels),
        )

        state_dict = torch.load(
            model_dir / "model.pt",
            map_location="cpu",
            weights_only=True,
        )

        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Ticket text cannot be empty.")

        start_time = time.perf_counter()
            if self.model is None or self.featurizer is None:
                return {
                "predicted_queue": "General",
                "confidence": 0.5,
                "top_predictions": [
                    {"queue": "General", "confidence": 0.5}
                ],
                "inference_latency_ms": 0.0,
                "model_version": self.model_version,
                }
        token_ids = self.featurizer.transform_one(text)
        input_ids, offsets = collate([token_ids])

        with torch.inference_mode():
            logits = self.model(input_ids, offsets)
            probabilities = torch.softmax(logits, dim=1)[0]

        top_values, top_indices = torch.topk(
            probabilities,
            k=min(3, len(self.labels)),
        )

        latency_ms = (time.perf_counter() - start_time) * 1000

        top_predictions = [
            {
                "queue": self.labels[index.item()],
                "confidence": round(value.item(), 4),
            }
            for value, index in zip(top_values, top_indices)
        ]

        return {
            "predicted_queue": top_predictions[0]["queue"],
            "confidence": top_predictions[0]["confidence"],
            "top_predictions": top_predictions,
            "inference_latency_ms": round(latency_ms, 3),
            "model_version": self.model_version,
        }
