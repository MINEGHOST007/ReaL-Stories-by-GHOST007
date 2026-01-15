"""
real_stories.py

A practical, self-contained implementation inspired by:
- "ReaL Stories: RL for Adaptive AI Storytelling" (user-provided RL.pdf). :contentReference[oaicite:0]{index=0}
- TorchRL multi-agent DDPG tutorial (multiagent_competitive_ddpg.py) adapted conceptually. :contentReference[oaicite:1]{index=1}

WHAT THIS FILE DOES (short):
- Extracts text from a folder of Indian story PDFs (./indian_stories_pdfs/)
- Builds prompt-completion supervised dataset (prefix->suffix) for fine-tuning a small generative LM.
- Fine-tunes (supervised) a HuggingFace causal LM (default: distilgpt2) on the dataset.
- Wraps a simple "multi-agent" scheme: two small policy heads ("creative" and "coherent") that bias LM logits.
- Implements PPO (clipped surrogate) to train those agent heads based on binary human rewards collected via a Flask web UI.
- Provides a Flask app to prompt the model, show completions, collect thumbs-up/down and sliders for metrics (creativity, coherence, human-likeness, engagement).
- Stores feedback in SQLite and in a replay buffer (JSONL). Includes evaluation scripts (histograms).
- Supports multilingual text (tokenizer/model selection) and contains hooks to use Indic models.
- Includes safety filter hooks (simple profanity blocklist).

LIMITATIONS & IMPORTANT NOTES (please read):
- This is a self-contained, runnable scaffold designed to work for small-scale experiments on a single GPU/CPU.
- It does NOT reimplement TorchRL's exact transforms/collectors/PPOLoss. Instead it implements a faithful, practical PPO for language models (clipped surrogate) and a multi-agent composition via additive logit heads. This makes it runnable "out of the box" without requiring heavy TorchRL/VMAS setup while preserving the conceptual multi-group dynamics requested.
- Fine-tuning large models (Llama, Mistral, etc.) is resource-intensive; for quick tests this script defaults to a small model (distilgpt2). Swap `MODEL_NAME` to a larger/multilingual model as needed (e.g., "ai4bharat/indic-bert" is not a causal LM; consider `ai4bharat/indic-transformers` or multilingual mBART variants or Meta Llama where available).
- Training large LLMs or production deployment requires careful monitoring, substantial compute, and compliance with model licenses.

USAGE EXAMPLES:
# 1. Extract and prepare dataset:
python real_stories.py --extract_pdfs --prepare_dataset

# 2. Supervised fine-tune (small model, quick demo):
python real_stories.py --supervised_ft --epochs 1 --model_name distilgpt2

# 3. Start web UI to collect feedback (and generate using current model):
python real_stories.py --run_server --host 0.0.0.0 --port 5000

# 4. Run PPO training loop using collected feedback:
python real_stories.py --ppo_train --ppo_epochs 3 --batch_size 8

COMMAND-LINE FLAGS: use -h for details.

"""

import argparse
import os
import sys
import json
import random
import sqlite3
import time
import math
import tempfile
import threading
import io
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional

# Data and PDF reading
try:
    import pdfplumber
except Exception:
    pdfplumber = None

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    import pytesseract
    from PIL import Image
except Exception:
    pytesseract = None
    Image = None

# ML deps (transformers, torch)
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        Trainer,
        TrainingArguments,
        DataCollatorForLanguageModeling,
    )
except Exception as e:
    print("Missing ML dependencies. Please install torch and transformers.")
    print("pip install torch transformers datasets sentencepiece")
    raise

# Web UI (Flask)
try:
    from flask import (
        Flask,
        render_template_string,
        request,
        redirect,
        url_for,
        jsonify,
    )
except Exception:
    print("Please install Flask: pip install flask")
    raise

# Visualization
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

# For language detection (optional)
try:
    from langdetect import detect
except Exception:
    detect = None

# -----------------------------------------------------------------------------
# Global configuration & defaults
# -----------------------------------------------------------------------------
MODEL_NAME = "distilgpt2"  # default small causal LM; replace for multilingual as needed
INDIAN_PDFS_DIR = "./indian_stories_pdfs/"
DATASET_DIR = "./dataset/"
REPLAY_DIR = "./replay_buffer/"
MODEL_DIR = "./saved_model/"
DB_PATH = "./feedback.db"
FEEDBACK_TABLE = "feedback"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

# Generation config
GEN_MAX_TOKENS = 128
TOP_K = 50
TOP_P = 0.95
TEMPERATURE = 1.0
NUM_COMPETIONS_PER_PROMPT = 3

# PPO hyperparameters (matching the user's requested defaults from the prompt)
PPO_EPOCHS = 4
PPO_CLIP_EPS = 0.2
PPO_LR = 2e-5
PPO_ENT_COEF = 0.01
PPO_VF_COEF = 0.5
PPO_BATCH_SIZE = 8
PPO_MAX_GRAD_NORM = 1.0

# Supervised fine-tune defaults
FT_EPOCHS = 1
FT_BATCH_SIZE = 4
FT_LR = 5e-5

# Safety / filtering
PROFANITY_BLOCKLIST = {"badword1", "badword2"}  # extend as needed

# Misc
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(REPLAY_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# Utilities: PDF extraction, dataset creation
# -----------------------------------------------------------------------------
def extract_text_with_pymupdf(pdf_path: str) -> str:
    """Fallback extraction using PyMuPDF"""
    if fitz is None:
        return ""
    
    try:
        doc = fitz.open(pdf_path)
        all_text = []
        for page_num in range(doc.page_count):
            page = doc[page_num]
            text = page.get_text()
            if text and len(text.strip()) > 10:
                all_text.append(f"--- Page {page_num+1} ---\n{text}")
        doc.close()
        return "\n\n".join(all_text)
    except Exception as e:
        print(f"PyMuPDF extraction failed: {e}")
        return ""


def diagnose_pdf(pdf_path: str):
    """Diagnose PDF structure to understand why extraction fails"""
    if fitz is None:
        print("PyMuPDF not available for diagnosis")
        return
    
    try:
        doc = fitz.open(pdf_path)
        print(f"PDF Diagnosis for {pdf_path}:")
        print(f"  - Pages: {doc.page_count}")
        print(f"  - Metadata: {doc.metadata}")
        
        # Check first few pages
        for i in range(min(3, doc.page_count)):
            page = doc[i]
            text = page.get_text()
            print(f"  - Page {i+1}: {len(text)} chars, {len(page.get_images())} images")
            
            # Check if page has text objects
            text_dict = page.get_text("dict")
            text_blocks = len(text_dict.get("blocks", []))
            print(f"    Text blocks: {text_blocks}")
            
            if text_blocks == 0:
                print(f"    -> Page {i+1} appears to be image-based")
        
        doc.close()
    except Exception as e:
        print(f"PDF diagnosis failed: {e}")


def extract_text_with_ocr(pdf_path: str) -> str:
    """OCR extraction for image-based PDFs"""
    if fitz is None or pytesseract is None or Image is None:
        return ""
    
    try:
        doc = fitz.open(pdf_path)
        all_text = []
        
        # Configure tesseract for Hindi and English
        config = '--oem 3 --psm 6 -l eng+hin'
        
        for page_num in range(doc.page_count):  # Process all pages
            page = doc[page_num]
            
            # Convert page to image
            mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better OCR
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            
            # Convert to PIL Image
            img = Image.open(io.BytesIO(img_data))
            
            # OCR the image
            text = pytesseract.image_to_string(img, config=config)
            
            if text and len(text.strip()) > 10:
                all_text.append(f"--- Page {page_num+1} ---\n{text}")
                print(f"OCR Page {page_num+1}: extracted {len(text)} characters")
            else:
                print(f"OCR Page {page_num+1}: no text extracted")
        
        doc.close()
        return "\n\n".join(all_text)
    except Exception as e:
        print(f"OCR extraction failed: {e}")
        return ""


def extract_text_from_pdfs(pdf_dir: str = INDIAN_PDFS_DIR, out_txt_dir: str = "./extracted_texts/") -> List[str]:
    """
    Extracts text from PDFs in pdf_dir, writes .txt files to out_txt_dir,
    and returns list of txt file paths. Uses multiple extraction methods for complex PDFs.
    """
    if pdfplumber is None and fitz is None:
        raise ImportError("Neither pdfplumber nor PyMuPDF installed. pip install pdfplumber PyMuPDF")

    os.makedirs(out_txt_dir, exist_ok=True)
    txt_paths = []
    pdf_files = sorted(Path(pdf_dir).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {pdf_dir}. Place Indian story PDFs there (e.g., Panchatantra, Jataka Tales).")
        return txt_paths

    for pdf_path in pdf_files:
        txt_out = Path(out_txt_dir) / (pdf_path.stem + ".txt")
        print(f"Extracting {pdf_path} -> {txt_out}")
        
        # First, diagnose the PDF
        diagnose_pdf(str(pdf_path))
        
        text_joined = ""
        
        # Check if PDF is image-based and try OCR first
        if fitz is not None:
            doc = fitz.open(str(pdf_path))
            first_page = doc[0]
            text_dict = first_page.get_text("dict")
            text_blocks = len(text_dict.get("blocks", []))
            actual_text = first_page.get_text().strip()
            doc.close()
            
            # If no meaningful text or very few text blocks, try OCR
            if (text_blocks == 0 or len(actual_text) < 50) and pytesseract is not None:
                print("PDF appears to be image-based, trying OCR first...")
                text_joined = extract_text_with_ocr(str(pdf_path))
                if text_joined:
                    print(f"OCR: Successfully extracted {len(text_joined)} characters")
        
        # If OCR didn't work or PDF has text, try traditional methods
        if len(text_joined.strip()) < 100:
            # Try pdfplumber first
            if pdfplumber is not None:
                try:
                    all_text = []
                    with pdfplumber.open(pdf_path) as pdf:
                        print(f"PDF has {len(pdf.pages)} pages")
                        for i, page in enumerate(pdf.pages):
                            # Try multiple extraction methods
                            text = page.extract_text()
                            if not text or len(text.strip()) < 10:
                                # Try extracting from text objects directly
                                text_objects = page.chars
                                if text_objects:
                                    # Sort by y-coordinate (top to bottom) then x-coordinate (left to right)
                                    text_objects.sort(key=lambda obj: (obj['top'], obj['x0']))
                                    text = ' '.join([obj['text'] for obj in text_objects if obj['text'].strip()])
                            
                            if not text or len(text.strip()) < 10:
                                # Try extracting tables and convert to text
                                tables = page.extract_tables()
                                if tables:
                                    table_text = []
                                    for table in tables:
                                        for row in table:
                                            if row:
                                                table_text.append(' '.join([cell for cell in row if cell]))
                                    text = '\n'.join(table_text)
                            
                            if text and len(text.strip()) > 10:
                                all_text.append(f"--- Page {i+1} ---\n{text}")
                                print(f"Page {i+1}: extracted {len(text)} characters")
                            else:
                                print(f"Page {i+1}: no text extracted")
                    
                    if all_text:
                        text_joined = "\n\n".join(all_text)
                        print(f"pdfplumber: Successfully extracted {len(text_joined)} characters")
                except Exception as e:
                    print(f"pdfplumber extraction failed: {e}")
        
        # If pdfplumber failed or extracted little text, try PyMuPDF
        if len(text_joined.strip()) < 100 and fitz is not None:
            print("Trying PyMuPDF as fallback...")
            text_joined = extract_text_with_pymupdf(str(pdf_path))
            if text_joined:
                print(f"PyMuPDF: Successfully extracted {len(text_joined)} characters")
        
        # If still no text, try OCR (for image-based PDFs)
        if len(text_joined.strip()) < 100 and pytesseract is not None:
            print("Trying OCR as final fallback...")
            text_joined = extract_text_with_ocr(str(pdf_path))
            if text_joined:
                print(f"OCR: Successfully extracted {len(text_joined)} characters")
        
        if text_joined and len(text_joined.strip()) > 100:
            with open(txt_out, "w", encoding="utf-8") as f:
                f.write(text_joined)
            txt_paths.append(str(txt_out))
            print(f"Total extracted: {len(text_joined)} characters")
        else:
            print(f"No text extracted from {pdf_path}")
    return txt_paths


def simple_clean_text(text: str) -> str:
    # Basic cleaning; preserve multilingual characters
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def build_prompt_completion_pairs_from_texts(
    txt_paths: List[str], out_jsonl: str = DATASET_DIR + "stories_dataset.jsonl", min_len: int = 40, max_len: int = 1024
) -> int:
    """
    Improved story extraction: tries to identify story boundaries and creates better prompt-completion pairs.
    """
    pairs = []
    for p in txt_paths:
        with open(p, "r", encoding="utf-8") as f:
            raw = f.read()
        
        print(f"Processing {p}: {len(raw)} characters")
        
        # Clean and split by pages first
        pages = raw.split("--- Page")
        stories = []
        
        for page in pages:
            if not page.strip():
                continue
            clean = simple_clean_text(page)
            
            # Try to identify story boundaries (look for common story indicators) need to add more markers - each document is a story 
            story_markers = [
                "Story:", "कहानी:", "Once upon a time", "एक बार", "Long ago", "बहुत पहले",
                "There was", "एक था", "एक थी", "एक थे", "In a village", "गाँव में",
                "The end", "समाप्त", "End of story", "कहानी का अंत"
            ]
            # Split by story markers
            story_parts = [clean]
            for marker in story_markers:
                new_parts = []
                for part in story_parts:
                    if marker.lower() in part.lower():
                        splits = part.split(marker)
                        new_parts.extend([s.strip() for s in splits if s.strip()])
                    else:
                        new_parts.append(part)
                story_parts = new_parts
            
            # If no story markers found, split by paragraphs
            if len(story_parts) == 1:
                paras = [para.strip() for para in clean.split("\n\n") if len(para.strip()) > min_len]
                story_parts = paras
            
            stories.extend([s for s in story_parts if len(s.strip()) > min_len])
        
        print(f"Found {len(stories)} potential stories")
        
        # Create pairs from stories
        for story in stories:
            tokens = story.split()
            if len(tokens) < min_len:
                continue
            
            # Create multiple pairs per story with different split points
            n_pairs = max(1, min(5, len(tokens) // 100))  # Up to 5 pairs per story
            for _ in range(n_pairs):
                # Split at different points to create variety
                # Ensure we have enough tokens for a valid split
                if len(tokens) < min_len + 20:
                    continue
                    
                max_split = min(len(tokens) - 20, max_len)
                if max_split <= min_len:
                    max_split = min_len + 1
                    
                split_idx = random.randint(min_len, max_split)
                prefix = " ".join(tokens[:split_idx])
                suffix_len = min(200, len(tokens) - split_idx)
                suffix = " ".join(tokens[split_idx: split_idx + suffix_len])
                
                # Add story context to prompt
                prompt = f"Continue this story: {prefix}"
                pairs.append({"prompt": prompt, "completion": suffix})
        
        print(f"Created {len(pairs)} pairs from {p}")
    
    # Save JSONL
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for pair in pairs:
            fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pairs)} prompt-completion pairs to {out_jsonl}")
    return len(pairs)


# -----------------------------------------------------------------------------
# Dataset and DataLoader for supervised fine-tuning
# -----------------------------------------------------------------------------
class StoryDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer: AutoTokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                # Simple formatting: "<|PROMPT|>{prompt}<|ENDPROMPT|><|COMPLETION|>{completion}<|END|>"
                text = obj["prompt"].strip() + "\n\n" + obj["completion"].strip()
                self.examples.append(text)
        print(f"Loaded {len(self.examples)} examples from {jsonl_path}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        text = self.examples[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# -----------------------------------------------------------------------------
# Simple Multi-Agent components: creative & coherent policy heads
# -----------------------------------------------------------------------------
class LogitBiasPolicyHead(nn.Module):
    """
    A tiny policy network that takes LM hidden states and outputs additive logit biases.
    This approximates the idea of two "agents" contributing to generation:
      - creative_agent produces imaginative logit perturbations
      - coherent_agent produces logical/flow-preserving perturbations
    During generation we combine base LM logits + alpha1 * creative_bias + alpha2 * coherent_bias
    """

    def __init__(self, hidden_size: int, vocab_size: int, bottleneck: int = 128):
        super().__init__()
        self.net = nn.Sequential(
 
        )
        # initialize small
        for p in self.net.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: [batch, seq_len, hidden_size]
        # produce biases per token position
        bs, seq_len, h = hidden_states.size()
        out = self.net(hidden_states)  # [bs, seq_len, vocab]
        return out  # additive biases


# -----------------------------------------------------------------------------
# Generation function using base LM + two agent heads
# -----------------------------------------------------------------------------
class StoryGenerator:
    def __init__(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer, creative_head: LogitBiasPolicyHead, coherent_head: LogitBiasPolicyHead, device=DEVICE):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.creative_head = creative_head.to(device)
        self.coherent_head = coherent_head.to(device)
        self.device = device
        # mixing parameters (learnable or fixed). Start with equal weights. need 
        self.alpha_creative = nn.Parameter(torch.tensor(0.5), requires_grad=True)
        self.alpha_coherent = nn.Parameter(torch.tensor(0.5), requires_grad=True)

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = GEN_MAX_TOKENS, temperature: float = TEMPERATURE, top_k: int = TOP_K, top_p: float = TOP_P, num_return_sequences: int = 1) -> List[Dict[str, Any]]:
        """
        Generate sequences by iteratively sampling tokens using combined logits.
        Returns list of dicts: {"text": str, "tokens": [int], "logprobs": [float]}
        """
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = enc["input_ids"]
        attention_mask = enc.get("attention_mask", None)
        bs = input_ids.size(0)
        results = []

        # We'll generate one sample at a time for simplicity
        for _ in range(num_return_sequences):
            cur_ids = input_ids.clone()
            logprobs = []
            for step in range(max_new_tokens):
                outputs = self.model(base_input_ids := cur_ids)  # model returns logits; caching not used for simplicity
                logits = outputs.logits  # [1, seq_len, vocab]
                hidden = outputs.hidden_states[-1] if hasattr(outputs, "hidden_states") and outputs.hidden_states else outputs.logits  # fallback
                # If model supports hidden states, get them; else approximate by using logits (less ideal)
                if hasattr(outputs, "hidden_states") and outputs.hidden_states:
                    hidden_states = outputs.hidden_states[-1]  # need to ensure config.output_hidden_states=True when loading model if training
                    print(f"hidden_states")
                else:
                    # approximate: map logits back to a hidden representation via linear layer (not ideal)
                    # create dummy hidden states by projecting logits
                    print(f"fallback")
                    vocab = logits.size(-1)
                    hidden_states = torch.tanh(torch.nn.functional.linear(F.softmax(logits[:, -1, :], dim=-1), torch.randn((vocab, self.creative_head.net[0].in_features), device=self.device)))
                    hidden_states = hidden_states.unsqueeze(1)

                # compute additive biases
                bias_creative = self.creative_head(hidden_states)[:, -1, :]
                bias_coherent = self.coherent_head(hidden_states)[:, -1, :]
                print(f"bias_creative: {bias_creative}")
                print(f"bias_coherent: {bias_coherent}")
                print(f"creative_head: {self.creative_head}")
                print(f"coherent_head: {self.coherent_head}")
                print(f"alpha_creative: {self.alpha_creative}")
                print(f"alpha_coherent: {self.alpha_coherent}")

                combined_logits = logits[:, -1, :] + self.alpha_creative * bias_creative + self.alpha_coherent * bias_coherent
                # Filter top_k/top_p and sample
                filtered_logits = top_k_top_p_filtering(combined_logits, top_k=top_k, top_p=top_p)
                probs = F.softmax(filtered_logits / max(1e-8, temperature), dim=-1)
                distrib = torch.distributions.Categorical(probs)
                sample = distrib.sample().unsqueeze(-1)
                logprob = distrib.log_prob(sample.squeeze(-1)).item()
                logprobs.append(logprob)
                cur_ids = torch.cat([cur_ids, sample], dim=-1)
                # simple end condition: stop if EOS token generated
                if sample.item() == self.tokenizer.eos_token_id:
                    break
            gen_text = self.tokenizer.decode(cur_ids[0, input_ids.size(1):], skip_special_tokens=True)
            results.append({"text": gen_text, "tokens": cur_ids[0].tolist(), "logprobs": logprobs})
        return results


def top_k_top_p_filtering(logits, top_k=0, top_p=1.0, filter_value=-float("Inf")):
    """ Filter a distribution of logits using top-k and/or nucleus (top-p) filtering """
    top_k = min(max(top_k, 0), logits.size(-1))  # Safety
    if top_k > 0:
        # Remove all tokens with a probability less than the top-k tokens
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # Remove tokens with cumulative probability above top_p
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        # Back to unsorted indices and set them to filter_value
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[..., indices_to_remove] = filter_value
    return logits


# -----------------------------------------------------------------------------
# Simple replay buffer (JSONL) and SQLite for feedback storage
# -----------------------------------------------------------------------------
def init_feedback_db(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    c = conn.cursor()
    c.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {FEEDBACK_TABLE} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prompt TEXT,
            completion TEXT,
            tokens TEXT,
            logprobs TEXT,
            creativity REAL,
            coherence REAL,
            human_like REAL,
            engagement REAL,
            thumbs_up INTEGER,
            timestamp REAL
        )
    """
    )
    conn.commit()
    return conn


def save_feedback_to_db(conn: sqlite3.Connection, record: Dict[str, Any]):
    c = conn.cursor()
    c.execute(
        f"""
        INSERT INTO {FEEDBACK_TABLE} (prompt, completion, tokens, logprobs, creativity, coherence, human_like, engagement, thumbs_up, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            record["prompt"],
            record["completion"],
            json.dumps(record.get("tokens", []), ensure_ascii=False),
            json.dumps(record.get("logprobs", []), ensure_ascii=False),
            float(record.get("creativity", 0.0)),
            float(record.get("coherence", 0.0)),
            float(record.get("human_like", 0.0)),
            float(record.get("engagement", 0.0)),
            int(1 if record.get("thumbs_up", False) else 0),
            float(record.get("timestamp", time.time())),
        ),
    )
    conn.commit()


def append_replay_jsonl(record: Dict[str, Any], path: str = os.path.join(REPLAY_DIR, "replay.jsonl")):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -----------------------------------------------------------------------------
# PPO training implementation (clipped surrogate) for policy heads + value baseline
# -----------------------------------------------------------------------------
class PPOTrainer:
    def __init__(
        self,
        generator: StoryGenerator,
        tokenizer: AutoTokenizer,
        model: AutoModelForCausalLM,
        device: torch.device = DEVICE,
        clip_eps: float = PPO_CLIP_EPS,
        ent_coef: float = PPO_ENT_COEF,
        vf_coef: float = PPO_VF_COEF,
        lr: float = PPO_LR,
    ):
        self.generator = generator
        self.tokenizer = tokenizer
        self.device = device
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        # Value baseline for advantage estimation: tiny MLP
        hidden_size = model.config.hidden_size if hasattr(model.config, "hidden_size") else 768
        self.value_head = nn.Sequential(nn.Linear(hidden_size, 128), nn.Tanh(), nn.Linear(128, 1)).to(device)
        # Optimizers: include both policy heads and alpha mixing params
        params = list(generator.creative_head.parameters()) + list(generator.coherent_head.parameters()) + list(self.value_head.parameters()) + [generator.alpha_creative, generator.alpha_coherent]
        self.optimizer = torch.optim.Adam(params, lr=lr, eps=1e-8)
        self.kl_coef = 0.0  # optional

    def compute_advantages(self, rewards: torch.Tensor, values: torch.Tensor, gamma: float = 1.0):
        # Simple advantage: reward - value (no GAE for simplicity)
        advantages = rewards - values.squeeze(-1)
        return advantages

    def ppo_update(self, batch: List[Dict[str, Any]], epochs: int = PPO_EPOCHS, batch_size: int = PPO_BATCH_SIZE):
        """
        Batch is a list of experiences:
          each experience: {"prompt", "tokens", "logprobs", "reward"}.
        We'll compute new logprobs under current policy heads by re-simulating generation token-by-token
        but with gradient enabled.
        For efficiency, we limit sequence lengths and do per-experience updates (small batch).
        """
        # Convert batch to tensors
        # For simplicity, treat each experience individually (micro-batches)
        for epoch in range(epochs):
            random.shuffle(batch)
            for i in range(0, len(batch), batch_size):
                mini = batch[i : i + batch_size]
                # Accumulate losses
                total_policy_loss = 0.0
                total_value_loss = 0.0
                total_ent_loss = 0.0
                self.optimizer.zero_grad()
                for exp in mini:
                    # Reconstruct input_ids from prompt+generated tokens (we assume tokens list includes prompt tokens + generation)
                    # To keep stable, we regenerate from prompt and compute logits for generated tokens only
                    prompt = exp["prompt"]
                    target_tokens = exp["tokens"]  # full sequence including prompt; we need to find generated tail
                    # Tokenize prompt
                    enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                    prompt_len = enc["input_ids"].size(1)
                    gen_tokens = torch.tensor(exp["tokens"][prompt_len:], dtype=torch.long, device=self.device).unsqueeze(0)  # [1, gen_len]
                    # Recompute logits with grad
                    # We'll use the model to obtain hidden states (we require output_hidden_states=True)
                    self.generator.model.config.output_hidden_states = True
                    out = self.generator.model(enc["input_ids"])
                    # We'll iteratively compute logprobs for gen tokens by running the model in teacher-forcing mode
                    # (not efficient, but simple)
                    cur_ids = enc["input_ids"].clone()
                    logprobs = []
                    values = []
                    for t_idx in range(gen_tokens.size(1)):
                        outputs = self.generator.model(cur_ids)
                        logits = outputs.logits  # [1, seq_len, vocab]
                        # hidden last layer as value base
                        if hasattr(outputs, "hidden_states") and outputs.hidden_states:
                            print(f"hidden_states")
                            hidden_states = outputs.hidden_states[-1]  # [1, seq_len, h]
                        else:
                            # fallback
                            print(f"fallback")
                            hidden_states = torch.tanh(logits.unsqueeze(-1).repeat(1, 1, 1))  # not ideal
                        last_hidden = hidden_states[:, -1, :]  # [1, h]
                        # compute biases from agent heads
                        bias_creative = self.generator.creative_head(hidden_states)[:, -1, :]  # [1, vocab]
                        bias_coherent = self.generator.coherent_head(hidden_states)[:, -1, :]
                        combined_logits = logits[:, -1, :] + self.generator.alpha_creative * bias_creative + self.generator.alpha_coherent * bias_coherent
                        filtered = top_k_top_p_filtering(combined_logits, top_k=TOP_K, top_p=TOP_P)
                        probs = F.softmax(filtered / max(1e-8, TEMPERATURE), dim=-1)
                        distrib = torch.distributions.Categorical(probs)
                        token_t = gen_tokens[:, t_idx]
                        # logprob under current policy
                        logprob_t = distrib.log_prob(token_t.squeeze(0))
                        entropy_t = distrib.entropy()
                        # value estimate
                        value_t = self.value_head(last_hidden)  # [1,1]
                        # accumulate
                        logprobs.append(logprob_t)
                        values.append(value_t.squeeze(-1))
                        # append the ground-truth next token (teacher forcing)
                        cur_ids = torch.cat([cur_ids, token_t.unsqueeze(-1)], dim=-1)
                    # Stack
                    logprobs_tensor = torch.stack(logprobs).sum()  # sum logprobs across generated tokens
                    values_tensor = torch.stack(values).mean()  # average value across tokens (simple)
                    # Reward scalar
                    reward = torch.tensor(float(exp["reward"]), device=self.device)
                    # Advantage
                    advantage = reward - values_tensor
                    # Old logprob from data (estimate)
                    old_logprob = torch.tensor(sum(exp.get("logprobs", []) or [0.0]), device=self.device)
                    # Policy loss: clipped surrogate
                    ratio = torch.exp(logprobs_tensor - old_logprob)
                    surr1 = ratio * advantage
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantage
                    policy_loss = -torch.min(surr1, surr2)
                    # Value loss
                    value_loss = F.mse_loss(values_tensor, reward)
                    # Entropy bonus (use last step entropy approximate)
                    ent_loss = -entropy_t.mean()
                    total_policy_loss += policy_loss
                    total_value_loss += value_loss
                    total_ent_loss += ent_loss
                # Combine losses
                loss = total_policy_loss + self.vf_coef * total_value_loss + self.ent_coef * total_ent_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.generator.creative_head.parameters(), PPO_MAX_GRAD_NORM)
                torch.nn.utils.clip_grad_norm_(self.generator.coherent_head.parameters(), PPO_MAX_GRAD_NORM)
                self.optimizer.step()
        # End of ppo_update


# -----------------------------------------------------------------------------
# Flask Web App for human feedback collection
# -----------------------------------------------------------------------------
FLASK_TEMPLATE = """
<!doctype html>
<title>ReaL Stories - Indian Adaptive Storytelling</title>
<h1>ReaL Stories - Adaptive Storytelling (Demo)</h1>
<form action="/generate" method="post">
  <label for="prompt">Prompt:</label><br>
  <textarea name="prompt" rows="4" cols="80">{{ default_prompt }}</textarea><br>
  <label for="language">Language (optional):</label>
  <input type="text" name="language" value="{{ language }}"><br>
  <label for="num">Number of completions:</label>
  <input type="number" name="num" value="{{ num }}"><br>
  <input type="submit" value="Generate">
</form>
<hr>
{% if generations %}
  <h2>Generated Completions</h2>
  {% for gen in generations %}
    <div style="border:1px solid #333;padding:10px;margin:10px;">
      <h3>Completion {{ loop.index }}</h3>
      <p>{{ gen["text"] }}</p>
      <form action="/feedback" method="post">
        <input type="hidden" name="prompt" value="{{ prompt }}">
        <input type="hidden" name="completion" value="{{ gen["text"] }}">
        <input type="hidden" name="tokens" value='{{ gen["tokens"]|tojson }}'>
        <input type="hidden" name="logprobs" value='{{ gen["logprobs"]|tojson }}'>
        <label>Thumbs up?</label>
        <input type="checkbox" name="thumbs_up" value="1"><br>
        Creativity (0-1): <input type="range" name="creativity" min="0" max="1" step="0.01" value="0.5"><br>
        Coherence (0-1): <input type="range" name="coherence" min="0" max="1" step="0.01" value="0.5"><br>
        Human-like (0-1): <input type="range" name="human_like" min="0" max="1" step="0.01" value="0.5"><br>
        Engagement (0-1): <input type="range" name="engagement" min="0" max="1" step="0.01" value="0.5"><br>
        <input type="submit" value="Submit feedback">
      </form>
    </div>
  {% endfor %}
{% endif %}
<hr>
<h3>Stats</h3>
<p>Total feedback entries: {{ feedback_count }}</p>
"""

def create_flask_app(generator: StoryGenerator, db_conn: sqlite3.Connection):
    app = Flask(__name__)

    @app.route("/", methods=["GET"])
    def index():
        # show simple form
        feedback_count = db_conn.execute(f"SELECT COUNT(*) FROM {FEEDBACK_TABLE}").fetchone()[0]
        return render_template_string(FLASK_TEMPLATE, default_prompt="Write a short story about a clever fox in Hindi.", language="Hindi", num=NUM_COMPETIONS_PER_PROMPT, generations=None, prompt="", feedback_count=feedback_count)

    @app.route("/generate", methods=["POST"])
    def generate_route():
        prompt = request.form.get("prompt", "")
        num = int(request.form.get("num", NUM_COMPETIONS_PER_PROMPT))
        gens = generator.generate(prompt, num_return_sequences=num)
        # Prepare simple sanitized outputs
        safe_gens = []
        for g in gens:
            text = g["text"]
            # safety filter
            if contains_profanity(text):
                text = "[REDACTED - unsafe content]"
            safe_gens.append({"text": text, "tokens": g.get("tokens", []), "logprobs": g.get("logprobs", [])})
        feedback_count = db_conn.execute(f"SELECT COUNT(*) FROM {FEEDBACK_TABLE}").fetchone()[0]
        return render_template_string(FLASK_TEMPLATE, default_prompt=prompt, language="", num=num, generations=safe_gens, prompt=prompt, feedback_count=feedback_count)

    @app.route("/feedback", methods=["POST"])
    def feedback_route():
        prompt = request.form.get("prompt", "")
        completion = request.form.get("completion", "")
        tokens = json.loads(request.form.get("tokens", "[]"))
        logprobs = json.loads(request.form.get("logprobs", "[]"))
        thumbs_up = bool(request.form.get("thumbs_up"))
        creativity = float(request.form.get("creativity", 0.0))
        coherence = float(request.form.get("coherence", 0.0))
        human_like = float(request.form.get("human_like", 0.0))
        engagement = float(request.form.get("engagement", 0.0))
        record = {
            "prompt": prompt,
            "completion": completion,
            "tokens": tokens,
            "logprobs": logprobs,
            "creativity": creativity,
            "coherence": coherence,
            "human_like": human_like,
            "engagement": engagement,
            "thumbs_up": thumbs_up,
            "timestamp": time.time(),
        }
        save_feedback_to_db(db_conn, record)
        append_replay_jsonl(record)
        return redirect(url_for("index"))

    return app


def contains_profanity(text: str) -> bool:
    lower = text.lower()
    for w in PROFANITY_BLOCKLIST:
        if w in lower:
            return True
    return False


# -----------------------------------------------------------------------------
# Evaluation scripts
# -----------------------------------------------------------------------------
def plot_feedback_histograms(db_conn: sqlite3.Connection, out_dir: str = "./eval_plots/"):
    os.makedirs(out_dir, exist_ok=True)
    cur = db_conn.cursor()
    rows = cur.execute(f"SELECT creativity, coherence, human_like, engagement FROM {FEEDBACK_TABLE}").fetchall()
    if not rows:
        print("No feedback data to plot.")
        return
    import numpy as np
    arr = np.array(rows)
    labels = ["creativity", "coherence", "human_like", "engagement"]
    for i, label in enumerate(labels):
        data = arr[:, i]
        plt.figure()
        plt.hist(data, bins=10)
        plt.title(f"Distribution of {label}")
        plt.xlabel("Score")
        plt.ylabel("Count")
        plt.savefig(os.path.join(out_dir, f"{label}_hist.png"))
        plt.close()
    print(f"Saved histograms to {out_dir}")


# -----------------------------------------------------------------------------
# Utility: supervised fine-tuning via Transformers Trainer
# -----------------------------------------------------------------------------
def supervised_fine_tune(model_name: str, dataset_jsonl: str, out_dir: str = MODEL_DIR, epochs: int = FT_EPOCHS, batch_size: int = FT_BATCH_SIZE, lr: float = FT_LR):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Ensure tokenizer has pad token
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.resize_token_embeddings(len(tokenizer))
    ds = StoryDataset(dataset_jsonl, tokenizer, max_length=512)
    # Data collator for causal LM
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    training_args = TrainingArguments(
        output_dir=out_dir,
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        save_steps=5000,
        save_total_limit=2,
        learning_rate=lr,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=ds, data_collator=data_collator)
    trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Supervised fine-tuning complete. Model saved to {out_dir}")


# -----------------------------------------------------------------------------
# Orchestration: main(), CLI, training loop integration
# -----------------------------------------------------------------------------
def load_model_and_components(model_dir: str = MODEL_DIR, model_name: str = MODEL_NAME):
    # Load tokenizer and model (prefer model_dir if exists)
    if os.path.isdir(model_dir) and os.path.exists(os.path.join(model_dir, "config.json")):
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
        model.resize_token_embeddings(len(tokenizer))
    # Ensure model produces hidden states when called (for PPO trainer)
    model.config.output_hidden_states = True
    hidden_size = model.config.hidden_size if hasattr(model.config, "hidden_size") else 768

    creative_head = LogitBiasPolicyHead(hidden_size=hidden_size, vocab_size=len(tokenizer))
    coherent_head = LogitBiasPolicyHead(hidden_size=hidden_size, vocab_size=len(tokenizer))
    generator = StoryGenerator(model, tokenizer, creative_head, coherent_head, device=DEVICE)
    return tokenizer, model, generator


def run_ppo_training_loop(generator: StoryGenerator, trainer_kwargs: Dict[str, Any], replay_jsonl: str = os.path.join(REPLAY_DIR, "replay.jsonl"), db_conn: Optional[sqlite3.Connection] = None, ppo_epochs: int = PPO_EPOCHS):
    # Load experiences from replay buffer and/or DB
    experiences = []
    if os.path.exists(replay_jsonl):
        with open(replay_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    # Reward: binary thumbs_up OR can be scaled using metrics (e.g., weighted sum)
                    reward = 1.0 if rec.get("thumbs_up", False) else 0.0
                    experiences.append({"prompt": rec["prompt"], "tokens": rec["tokens"], "logprobs": rec.get("logprobs", []), "reward": reward})
                except Exception:
                    continue
    # Also integrate DB entries (deduplicate)
    if db_conn is not None:
        cur = db_conn.cursor()
        rows = cur.execute(f"SELECT prompt, tokens, logprobs, thumbs_up, creativity, coherence, human_like, engagement FROM {FEEDBACK_TABLE}").fetchall()
        for r in rows:
            prompt, tokens_json, logp_json, thumbs_up, creativity, coherence, human_like, engagement = r
            tokens = json.loads(tokens_json)
            logps = json.loads(logp_json)
            # reward as binary thumbs up; alternatively combine metrics
            reward = 1.0 if thumbs_up == 1 else 0.0
            experiences.append({"prompt": prompt, "tokens": tokens, "logprobs": logps, "reward": reward})
    if not experiences:
        print("No experiences available for PPO. Collect feedback first via the web UI.")
        return
    ppo_trainer = PPOTrainer(generator, generator.tokenizer, generator.model, device=DEVICE, **trainer_kwargs)
    # Run multiple PPO epochs
    for ep in range(ppo_epochs):
        print(f"PPO epoch {ep+1}/{ppo_epochs} on {len(experiences)} experiences")
        ppo_trainer.ppo_update(experiences, epochs=1, batch_size=PPO_BATCH_SIZE)
    # Save policy heads and alpha params
    torch.save(generator.creative_head.state_dict(), os.path.join(MODEL_DIR, "creative_head.pt"))
    torch.save(generator.coherent_head.state_dict(), os.path.join(MODEL_DIR, "coherent_head.pt"))
    torch.save({"alpha_creative": generator.alpha_creative.detach().cpu(), "alpha_coherent": generator.alpha_coherent.detach().cpu()}, os.path.join(MODEL_DIR, "alphas.pt"))
    print("PPO training complete. Policy heads and alphas saved.")


def main():
    parser = argparse.ArgumentParser(description="ReaL Stories (adapted) - single-file runner")
    parser.add_argument("--extract_pdfs", action="store_true", help="Extract text from PDFs in the indian_stories_pdfs directory")
    parser.add_argument("--prepare_dataset", action="store_true", help="Build prompt-completion dataset from extracted texts")
    parser.add_argument("--supervised_ft", action="store_true", help="Run supervised fine-tuning on dataset")
    parser.add_argument("--run_server", action="store_true", help="Run Flask server to collect human feedback")
    parser.add_argument("--ppo_train", action="store_true", help="Run PPO training using collected feedback")
    parser.add_argument("--model_name", default=MODEL_NAME, help="HuggingFace model name for base LM")
    parser.add_argument("--model_dir", default=MODEL_DIR, help="Directory for saving/loading model and policy heads")
    parser.add_argument("--host", default="127.0.0.1", help="Host for Flask")
    parser.add_argument("--port", default=5000, type=int, help="Port for Flask")
    parser.add_argument("--epochs", default=FT_EPOCHS, type=int, help="Supervised fine-tune epochs")
    parser.add_argument("--ppo_epochs", default=PPO_EPOCHS, type=int, help="PPO epochs")
    parser.add_argument("--batch_size", default=FT_BATCH_SIZE, type=int, help="Batch size for supervised FT")
    args = parser.parse_args()

    # Step 1: PDF extraction
    if args.extract_pdfs:
        txts = extract_text_from_pdfs(INDIAN_PDFS_DIR, out_txt_dir="./extracted_texts/")
        if not txts:
            print("No extracted texts were produced.")
        else:
            print(f"Extracted {len(txts)} texts.")

    # Step 2: dataset preparation
    dataset_jsonl = os.path.join(DATASET_DIR, "stories_dataset.jsonl")
    if args.prepare_dataset:
        txts = list(Path("./extracted_texts").glob("*.txt"))
        txts_str = [str(p) for p in txts]
        if not txts_str:
            print("No extracted texts found; try --extract_pdfs first or place raw .txt files in ./extracted_texts/")
        else:
            build_prompt_completion_pairs_from_texts(txts_str, out_jsonl=dataset_jsonl)

    # Step 3: supervised fine-tuning
    if args.supervised_ft:
        if not os.path.exists(dataset_jsonl):
            print("Dataset not found. Run --prepare_dataset first.")
        else:
            supervised_fine_tune(args.model_name, dataset_jsonl, out_dir=args.model_dir, epochs=args.epochs, batch_size=args.batch_size)

    # Load model & generator
    tokenizer, model, generator = load_model_and_components(model_dir=args.model_dir, model_name=args.model_name)

    # Initialize DB
    db_conn = init_feedback_db(DB_PATH)

    # If run_server: start Flask app (blocking)
    if args.run_server:
        app = create_flask_app(generator, db_conn)
        print(f"Starting Flask server at http://{args.host}:{args.port}")
        app.run(host=args.host, port=args.port)

    # If ppo_train: run PPO training loop using collected feedback
    if args.ppo_train:
        trainer_kwargs = {"clip_eps": PPO_CLIP_EPS, "ent_coef": PPO_ENT_COEF, "vf_coef": PPO_VF_COEF, "lr": PPO_LR}
        run_ppo_training_loop(generator, trainer_kwargs, replay_jsonl=os.path.join(REPLAY_DIR, "replay.jsonl"), db_conn=db_conn, ppo_epochs=args.ppo_epochs)

    # Provide evaluation plotting
    try:
        plot_feedback_histograms(db_conn)
    except Exception as e:
        print("Plotting failed (matplotlib may be missing).", e)


if __name__ == "__main__":
    main()
