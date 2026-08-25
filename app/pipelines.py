import time
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM
)

class ModelRegistry:
    """Thread-safe Singleton Model Registry using explicit model classes."""
    _instance = None

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Models & Tokenizers
        self.sent_tok = None
        self.sent_model = None
        
        self.sum_tok = None
        self.sum_model = None
        
        self.gen_tok = None
        self.gen_model = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = ModelRegistry()
        return cls._instance

    def load_all_models(self):
        # 1. Sentiment: DistilBERT SST-2
        if self.sent_model is None:
            model_name = "distilbert-base-uncased-finetuned-sst-2-english"
            self.sent_tok = AutoTokenizer.from_pretrained(model_name)
            self.sent_model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
            self.sent_model.eval()

        # 2. Summarization: T5-Small
        if self.sum_model is None:
            model_name = "t5-small"
            self.sum_tok = AutoTokenizer.from_pretrained(model_name)
            self.sum_model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
            self.sum_model.eval()

        # 3. Generation: DistilGPT-2
        if self.gen_model is None:
            model_name = "distilgpt2"
            self.gen_tok = AutoTokenizer.from_pretrained(model_name)
            self.gen_model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
            self.gen_model.eval()

    def analyze_sentiment(self, text: str):
        t0 = time.perf_counter()
        inputs = self.sent_tok(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.sent_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred_idx = torch.argmax(probs, dim=-1).item()
            score = probs[0, pred_idx].item()
        
        id2label = self.sent_model.config.id2label
        label = id2label.get(pred_idx, "POSITIVE" if pred_idx == 1 else "NEGATIVE")
        latency = (time.perf_counter() - t0) * 1000
        return label, float(score), latency

    def summarize_text(self, text: str, max_len: int, min_len: int):
        t0 = time.perf_counter()
        input_text = "summarize: " + text
        inputs = self.sum_tok(input_text, return_tensors="pt", max_length=1024, truncation=True).to(self.device)
        with torch.no_grad():
            summary_ids = self.sum_model.generate(
                inputs["input_ids"],
                num_beams=2,
                min_length=min_len,
                max_length=max_len,
                early_stopping=True
            )
        summary = self.sum_tok.decode(summary_ids[0], skip_special_tokens=True)
        latency = (time.perf_counter() - t0) * 1000
        return summary, latency

    def generate_text(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, top_k: int, do_sample: bool):
        t0 = time.perf_counter()
        inputs = self.gen_tok(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            gen_ids = self.gen_model.generate(
                inputs["input_ids"],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                pad_token_id=self.gen_tok.eos_token_id
            )
        full_text = self.gen_tok.decode(gen_ids[0], skip_special_tokens=True)
        latency = (time.perf_counter() - t0) * 1000
        tokens_gen = len(gen_ids[0]) - len(inputs["input_ids"][0])
        return full_text, int(tokens_gen), latency