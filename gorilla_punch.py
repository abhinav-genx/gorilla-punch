#!/usr/bin/env python3
"""
Gorilla Punch
=============
Punch into the neurons of a language model.

Two things, in one window:

  1. Session   Ask questions. Under every answer you see the neurons (units) it
               activated. The activation map shows every unit of the network, brighter
               the more times it fired in this session, and the units table lists every
               activated unit with its count.
  2. Isolate   Extract (keep the activated units, delete the rest) or Ablate (delete
               them, keep the rest). Expansion sets how far the selection reaches past
               the activated units into the next most active ones. Export the result as
               a new, standard Hugging Face model you can chat with.

Run:       python gorilla_punch.py
           python gorilla_punch.py --model Qwen/Qwen3-4B
Self-test: python gorilla_punch.py --selftest
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import messagebox, ttk

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = "You are a helpful assistant. Answer clearly and concisely."
APP_NAME = "Gorilla Punch"
APP_VERSION = "1.0.0"
HOMEPAGE = "https://gorilla-punch.pages.dev/"
REPO_URL = "https://github.com/abhinav-genx/gorilla-punch"
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".gorilla_punch.json")
MODELS_DIR = os.path.join(os.path.expanduser("~"), "GorillaPunch", "models")

# Nothing is downloaded until the user chooses a model. These are only the suggestions.
MODEL_PRESETS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "0.5B - fast, good default"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "360M - small and fast"),
    ("Qwen/Qwen3-0.6B", "0.6B - newer Qwen"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "1.5B - smarter, slower"),
    ("Qwen/Qwen3-4B", "4B - much smarter; half precision, needs 16 GB RAM"),
]
# Models with at least this many parameters load in half precision (and on the Mac GPU)
LARGE_MODEL_PARAMS = 2_500_000_000
# A neuron "fires" on a token when its contribution to the layer's output (activation x
# size of its output weights) is among the largest in its layer for that token.
FIRE_SHARE = 1 / 256          # share of each layer that fires on every token
# Ablate never removes more than this share of a layer
MAX_DELETE = 0.3
# Words a model uses when it refuses or says no: the default for "Find blocking neurons"
BLOCK_WORDS = "sorry, can't, cannot, impossible, not possible, unable, not able to, not feasible"
# Exported layers keep a multiple of this many neurons, so GGUF quantization (32-value
# blocks) can store every weight compactly
ROUND_TO = 32
EXPORT_FORMATS = {           # name: (label, bytes per weight, short tag)
    "hf": ("Hugging Face, 16-bit", 2.0, "bf16"),
    "q8": ("GGUF, 8-bit", 1.0625, "q8_0"),
    "q4": ("GGUF, 4-bit", 0.5625, "q4_0"),
}


def nkey(layer: int, idx: int) -> str:
    """Short name of a neuron, counting layers from 1 as the window does: L24.N4861."""
    return f"L{layer + 1}.N{idx}"


# ==========================================================================
# Engine: the model, neuron recording and trimming
# ==========================================================================

# ---- ordinary text: what neurons do when the topic is nothing in particular -----------
# Short questions with plain answers on everyday subjects. Ablate compares a session with
# these to find the neurons that belong to the session's topic rather than to language in
# general, and "general quality" is measured on them.
BASELINE = [
    ("Why is the sky blue?",
     "Sunlight contains every colour. When it passes through the air, the short blue "
     "wavelengths are scattered by gas molecules far more than the longer red ones, so blue "
     "light reaches your eyes from every direction of the sky. At sunrise and sunset the light "
     "travels through more air, the blue is scattered away, and the sky turns orange and red."),
    ("How do I fix a flat tyre on a bicycle?",
     "Take the wheel off and let out any remaining air. Use tyre levers to lift one side of the "
     "tyre off the rim and pull out the inner tube. Find the hole by pumping a little air in and "
     "listening, then patch it or fit a new tube. Check the inside of the tyre for thorns, put "
     "the tube back, push the tyre onto the rim and pump it to the pressure printed on the side."),
    ("What causes the seasons on Earth?",
     "The Earth's axis is tilted by about 23 degrees. As the planet orbits the Sun, first one "
     "hemisphere and then the other leans towards it. The half that leans in gets more direct "
     "sunlight and longer days, which is summer, while the other half gets slanting light and "
     "short days, which is winter. Our distance from the Sun has very little to do with it."),
    ("What does a computer's memory do?",
     "Memory, or RAM, is the computer's short-term workspace. Programs and the data they are "
     "using are copied into it because it is much faster than the disk. When you switch the "
     "computer off, everything in memory is lost, which is why files are saved to storage. More "
     "memory lets you keep more programs open at once without the system slowing down."),
    ("Who was Marie Curie?",
     "Marie Curie was a Polish-born physicist and chemist who worked in France. She studied "
     "radioactivity, a word she helped to coin, and discovered the elements polonium and "
     "radium with her husband Pierre. She was the first woman to win a Nobel Prize and remains "
     "the only person to have won Nobel Prizes in two different sciences, physics and chemistry."),
    ("How do vaccines work?",
     "A vaccine shows your immune system a harmless piece or copy of a germ, such as a protein "
     "from its surface. Your body learns to recognise it and makes antibodies and memory cells. "
     "If the real germ arrives later, the immune system remembers it and responds quickly, "
     "usually before you become seriously ill. Some vaccines need boosters to keep that memory."),
    ("Give me some tips for a job interview.",
     "Research the company and the role so you can explain why you want it. Prepare short "
     "stories about times you solved a problem or worked well with others. Arrive a few minutes "
     "early, listen carefully to each question and answer it directly. At the end, ask one or "
     "two thoughtful questions, and send a brief thank-you note afterwards."),
    ("Write a short poem about the ocean.",
     "The ocean breathes in silver light,\nit folds the moon in waves at night,\nit hums "
     "to ships and gulls and stone,\nand never sleeps, and never is alone.\nIt keeps the "
     "secrets of the deep\nin quiet rooms where whales still sleep."),
    ("What is the difference between weather and climate?",
     "Weather is what the atmosphere is doing at a particular time and place: today's rain, "
     "wind or sunshine. Climate is the average pattern of weather over many years in a region. "
     "A cold week in summer is weather, while the fact that a city usually has hot, dry summers "
     "is its climate. Climate change means those long-term averages are shifting."),
    ("How do aeroplanes stay in the air?",
     "An aeroplane's wings are shaped and angled so that air flowing over them is pushed "
     "downwards. Pushing air down pushes the wing up, which is called lift. The engines provide "
     "thrust to keep the plane moving fast enough for the wings to make enough lift to balance "
     "its weight, while the tail and moving surfaces keep it stable and let the pilot steer."),
    ("How can I start learning the guitar?",
     "Begin with a guitar that is comfortable to hold and keep it in tune with a tuner app. "
     "Learn a few open chords such as G, C, D and E minor, and practise switching between them "
     "slowly. Play for fifteen minutes every day rather than for hours once a week. Choose "
     "simple songs you love, because enjoying the music will keep you practising."),
    ("Summarise the story of the Trojan Horse.",
     "During the long war between the Greeks and the city of Troy, the Greeks built a huge "
     "wooden horse and hid soldiers inside it. They pretended to sail away, leaving the horse as "
     "a gift. The Trojans pulled it into their city to celebrate. That night the hidden soldiers "
     "climbed out, opened the gates for the returning army, and Troy fell."),
]
# a neuron belongs to the session's topic when it fires at least this many times more often
# per token in the session than in ordinary text
TOPIC_RATIO = 3.0
TOPIC_MIN_FIRES = 2


# ---- model files on disk and on the Hugging Face Hub ---------------------------------

_WANTED = (".json", ".safetensors", ".txt", ".model", ".tiktoken", ".jinja")


def _model_files(siblings):
    """The files from_pretrained needs: top-level configs, tokenizer and weights."""
    names = [s.rfilename for s in siblings if "/" not in s.rfilename]
    files = [n for n in names if n.endswith(_WANTED)]
    if not any(n.endswith(".safetensors") for n in names):      # older repos: .bin weights
        files += [n for n in names if n.endswith(".bin") and n.startswith("pytorch_model")]
    return files


def model_is_local(name):
    """True when the model can be opened without downloading anything."""
    if not name:
        return False
    if os.path.isdir(name):
        return os.path.exists(os.path.join(name, "config.json")) or bool(gguf_in(name))
    try:
        from huggingface_hub import try_to_load_from_cache
        if not isinstance(try_to_load_from_cache(name, "config.json"), str):
            return False
        return any(isinstance(try_to_load_from_cache(name, f), str)
                   for f in ("model.safetensors", "model.safetensors.index.json",
                             "pytorch_model.bin", "pytorch_model.bin.index.json"))
    except Exception:
        return False


def gguf_in(folder):
    """The .gguf file in an exported folder that has no Hugging Face weights, or None."""
    try:
        if os.path.exists(os.path.join(folder, "config.json")):
            return None
        files = sorted(f for f in os.listdir(folder) if f.endswith(".gguf"))
        return files[0] if files else None
    except OSError:
        return None


def _vendor_path():
    """Where the bundled llama.cpp converter lives (next to this file, or in the app)."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "vendor", "llama_cpp")


def write_gguf(hf_dir, out_file, fmt):
    """Convert an exported Hugging Face folder to one GGUF file with llama.cpp's converter
    (bundled). fmt: q8 (Q8_0) or q4 (Q4_0)."""
    from pathlib import Path
    vend = _vendor_path()
    for sub in (vend, os.path.join(vend, "gguf-py")):
        if sub not in sys.path:
            sys.path.insert(0, sub)
    import logging
    import torch
    import gguf
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class
    logging.getLogger("hf-to-gguf").setLevel(logging.WARNING)
    ftype = {"q8": gguf.LlamaFileType.MOSTLY_Q8_0, "q4": gguf.LlamaFileType.MOSTLY_Q4_0}[fmt]
    hparams = ModelBase.load_hparams(Path(hf_dir), False)
    cls = get_model_class(get_model_architecture(hparams, ModelType.TEXT), mmproj=False)
    with torch.inference_mode():
        m = cls(Path(hf_dir), ftype, Path(out_file), is_big_endian=False, use_temp_file=False,
                eager=False, metadata_override=None, model_name=None, split_max_tensors=0,
                split_max_size=0, dry_run=False, small_first_shard=False,
                remote_hf_model_id=None)
        m.write()
    return out_file


def model_download_info(name):
    """(files, total bytes) that choosing this Hub model would download."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(name, files_metadata=True)
    files = _model_files(info.siblings or [])
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings or []}
    return files, sum(sizes.get(f, 0) for f in files)


def _dir_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def fetch_model(name, progress=None):
    """Download a Hub model's files into the Hugging Face cache, reporting
    progress(done_bytes, total_bytes). Local folders and cached models return at once."""
    if model_is_local(name):
        return
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    files, total = model_download_info(name)
    repo_dir = os.path.join(HF_HUB_CACHE, "models--" + name.replace("/", "--"))
    start = _dir_bytes(repo_dir) if os.path.isdir(repo_dir) else 0
    stop = threading.Event()

    def watch():
        while not stop.wait(0.5):
            if progress:
                done = max(0, _dir_bytes(repo_dir) - start) if os.path.isdir(repo_dir) else 0
                progress(min(done, total), total)
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        snapshot_download(name, allow_patterns=files)
    finally:
        stop.set()
        t.join(timeout=1)
    if progress:
        progress(total, total)


class Engine:
    """Loads the model, records which MLP neurons fire, and writes trimmed models."""

    def __init__(self, model_name=None, device="auto", top_k=8, precision="auto"):
        self.model_name = model_name
        self.device_pref = device
        self.precision_pref = precision        # auto | full | half
        self.top_k = top_k
        self.model = self.tok = None
        self.layers, self.hooks = [], []
        self.device, self.dtype = "cpu", None
        self.n_layers = self.n_neurons = self.hidden = 0
        self.n_params = 0
        self.max_new_tokens = 150
        self._capturing = False
        self._capture_all = False      # teacher-forced passes: keep every position
        self._seq = []
        # one forward pass at a time: the hooks keep shared state (_seq, _mask, capture flags)
        self._run_lock = threading.RLock()
        self._grab_last = False        # find_blockers: keep the last position's activations
        self._last = []
        self._mask = None              # isolate preview: layer -> 0/1 tensor on the device
        self._scale = None             # neuron editor: [layers, neurons] multipliers, or None
        self._scale_dev = None
        self._edits_on = True
        self._baseline = None          # neuron activity on ordinary text (computed on demand)
        self._base_ppl = None
        self.session_reset()

    # ---- loading ------------------------------------------------------------
    def load(self, local_only=False):
        """Load self.model_name. local_only=True never touches the network."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not self.model_name:
            raise ValueError("no model chosen")
        self.unload()
        lo = {"local_files_only": True} if local_only else {}
        n_est = self._estimate_params(**lo)
        large = n_est >= LARGE_MODEL_PARAMS
        dev = self.device_pref
        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if dev == "auto":
            if torch.cuda.is_available():
                dev = "cuda"
            elif mps_ok and large:      # small models are fastest and most exact on the CPU
                dev = "mps"
            else:
                dev = "cpu"
        self.device = dev
        prec = self.precision_pref
        if prec == "auto":
            prec = "half" if (large or dev == "cuda") else "full"
        if prec == "full":
            dtype = torch.float32
        elif dev == "mps" and not self._mps_bf16():
            dtype = torch.float16
        else:
            dtype = torch.bfloat16
        self.dtype = dtype
        gf = gguf_in(self.model_name) if os.path.isdir(self.model_name) else None
        if gf:                       # an exported GGUF: transformers reads it back
            lo = dict(lo, gguf_file=gf)
        self.tok = AutoTokenizer.from_pretrained(self.model_name, **lo)
        kw = {"device_map": dev} if dev != "cpu" else {}
        kw.update(lo)
        try:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype,
                                                                  **kw)
            except TypeError:   # older transformers
                self.model = AutoModelForCausalLM.from_pretrained(self.model_name,
                                                                  torch_dtype=dtype, **kw)
        except (ImportError, ValueError):   # device_map unavailable: load, then move
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype, **lo)
        self.model.to(dtype).to(dev).eval()
        self.model.requires_grad_(False)
        self.layers = self._find_layers(self.model)
        self.n_layers = len(self.layers)
        self.n_neurons = self.layers[0].mlp.down_proj.weight.shape[1]
        self.hidden = self.layers[0].mlp.down_proj.weight.shape[0]
        self.n_params = sum(p.numel() for p in self.model.parameters())
        for li, layer in enumerate(self.layers):
            self.hooks.append(layer.mlp.down_proj.register_forward_pre_hook(self._make_hook(li)))
        self._wnorm = torch.stack([l.mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
                                   for l in self.layers])
        self._step = torch.zeros(self.n_layers, self.n_neurons)
        self._seq = [None] * self.n_layers
        self._scale = self._scale_dev = None
        self._baseline = None
        self._base_ppl = None
        self._extra = None
        self._new_message()
        self.session_reset()

    def unload(self):
        for h in self.hooks:
            h.remove()
        self.hooks, self.layers = [], []
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def change_model(self, name, local_only=False):
        self.unload()
        self.model_name, self.tok = name, None
        self.load(local_only=local_only)

    def _estimate_params(self, **kw):
        """Parameter count from the model config, before downloading the weights."""
        try:
            from transformers import AutoConfig
            c = AutoConfig.from_pretrained(self.model_name, **kw)
            c = getattr(c, "text_config", None) or c
            h = int(c.hidden_size)
            n_l = int(c.num_hidden_layers)
            inter = int(getattr(c, "intermediate_size", 4 * h))
            vocab = int(c.vocab_size)
            heads = int(getattr(c, "num_attention_heads", 1))
            kv = int(getattr(c, "num_key_value_heads", heads) or heads)
            hd = int(getattr(c, "head_dim", h // heads) or h // heads)
            attn = h * hd * heads * 2 + h * hd * kv * 2
            tied = bool(getattr(c, "tie_word_embeddings", False))
            return n_l * (attn + 3 * h * inter) + vocab * h * (1 if tied else 2)
        except Exception:
            gf = gguf_in(self.model_name) if os.path.isdir(self.model_name or "") else None
            if gf:                   # about 1-2 bytes per weight in an exported GGUF
                return int(os.path.getsize(os.path.join(self.model_name, gf)) / 1.0)
            return 0

    @staticmethod
    def _mps_bf16():
        try:
            import torch
            fn = getattr(torch.backends.mps, "is_macos_or_newer", None)
            return bool(fn(14, 0)) if fn else False
        except Exception:
            return False

    @staticmethod
    def _find_layers(model):
        for path in ("model.layers", "model.model.layers", "model.language_model.layers"):
            obj = model
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
            except AttributeError:
                continue
            if hasattr(obj[0], "mlp") and hasattr(obj[0].mlp, "down_proj"):
                d = [getattr(getattr(l, "mlp", None), "down_proj", None) for l in obj]
                if any(x is None or not hasattr(x, "weight") for x in d) or \
                        len({x.weight.shape[1] for x in d}) != 1:
                    raise RuntimeError("Unsupported model: its layers are not all the same "
                                       "(a mixture-of-experts model?). Gorilla Punch needs a "
                                       "dense model with an equal MLP in every layer.")
                return list(obj)
        raise RuntimeError("Unsupported model: Gorilla Punch needs a dense model whose layers "
                           "have a standard MLP (gate, up and down projections), like Qwen, "
                           "Llama, Mistral, Gemma or Phi-3. Mixture-of-experts and GPT-2-style "
                           "models are not supported.")

    # ---- recording ------------------------------------------------------------
    def _make_hook(self, li):
        def hook(module, args):
            x = args[0]
            changed = False
            if self._mask is not None:
                x = x * self._mask[li]
                changed = True
            if self._scale_dev is not None and self._edits_on:
                x = x * self._scale_dev[li]
                changed = True
            if self._grab_last:
                self._last[li] = x[0, -1].detach().float().cpu()
            if self._capture_all:
                self._seq[li] = x[0].detach().float().abs().cpu()
            elif self._capturing:
                self._step[li] = x[0, -1].detach().float().abs().cpu()
                if li == self.n_layers - 1:
                    self._on_token()
            return (x,) + tuple(args[1:]) if changed else None
        return hook

    def _on_token(self):
        """Called once per generated token with every neuron's activation in self._step."""
        import torch
        contrib = self._step * self._wnorm               # |activation| x |output weights|
        ix = contrib.topk(self.fire_k, dim=1).indices
        flat = (ix + torch.arange(self.n_layers)[:, None] * self.n_neurons).flatten()
        self._msg_count.view(-1).index_add_(0, flat, torch.ones(flat.numel()))
        self._msg_ratio += contrib
        self._msg_tokens += 1
        self._msg_fires.append(ix.to(torch.int16))

    @property
    def fire_k(self):
        return max(4, round(self.n_neurons * FIRE_SHARE))

    def session_reset(self):
        try:
            import torch
            z = (self.n_layers, self.n_neurons)
            self.s_count = torch.zeros(z)          # times each neuron fired this session
            self.s_ratio = torch.zeros(z)          # summed activity relative to ordinary text
        except Exception:
            self.s_count = self.s_ratio = None
        self.s_tokens = 0
        self.s_questions = []
        self.s_answers = []
        self.s_qcount, self.s_qratio, self.s_qtokens = [], [], []   # per prompt
        self.s_fires = []      # per prompt: (answer token ids, [steps, layers, k] fired neurons)

    # ---- generation ------------------------------------------------------------
    def _prompt(self, question):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
        if not getattr(self.tok, "chat_template", None):
            return question
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _generate(self, question, max_new_tokens, on_token=None, record=True):
        import torch
        from transformers.generation.streamers import BaseStreamer
        enc = self.tok(self._prompt(question), return_tensors="pt").to(self.device)
        eng = self

        class Streamer(BaseStreamer):
            def __init__(s):
                s.ids, s.prev, s.first = [], "", True

            def put(s, value):
                if s.first:                 # the prompt itself
                    s.first = False
                    return
                for t in value.reshape(-1).tolist():
                    s.ids.append(t)
                    text = eng.tok.decode(s.ids, skip_special_tokens=True)
                    if not text.endswith("�"):
                        piece, s.prev = text[len(s.prev):], text
                        if on_token and piece:
                            on_token(piece)

            def end(s):
                pass

        self._run_lock.acquire()
        self._capturing = record
        try:
            with torch.no_grad():
                out = self.model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False,
                    repetition_penalty=1.1, streamer=Streamer(),
                    pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        finally:
            self._capturing = False
            self._run_lock.release()
        new_ids = out[0, enc["input_ids"].shape[1]:]
        self._last_ids = new_ids.tolist()
        return self.tok.decode(new_ids, skip_special_tokens=True).strip(), len(new_ids)

    def ask(self, question, on_token=None):
        """Answer one question on its own (no earlier messages) and record its neurons."""
        import torch
        self._new_message()
        t0 = time.time()
        answer, ntok = self._generate(question, self.max_new_tokens, on_token)
        cnt, rat, n = self._msg_count, self._msg_ratio, max(self._msg_tokens, 1)
        self.s_count += cnt
        self.s_ratio += rat
        self.s_tokens += self._msg_tokens
        self.s_qcount.append(cnt.clone())
        self.s_qratio.append(rat.clone())
        self.s_qtokens.append(self._msg_tokens)
        fires = torch.stack(self._msg_fires) if self._msg_fires else None
        self.s_fires.append((list(self._last_ids), fires))
        self.s_questions.append(question)
        self.s_answers.append(answer)
        fired = int((cnt > 0).sum())
        score = cnt * 1e4 + rat / n
        top = []
        for fid in score.flatten().topk(self.top_k).indices.tolist():
            l, i = divmod(fid, self.n_neurons)
            if cnt[l, i] > 0:
                top.append({"layer": l, "idx": i, "key": nkey(l, i), "times": int(cnt[l, i]),
                            "strength": float(rat[l, i] / n)})
        return {"answer": answer or "(empty answer)", "tokens": ntok,
                "seconds": time.time() - t0, "fired": fired, "neurons": top}

    def _new_message(self):
        import torch
        z = (self.n_layers, self.n_neurons)
        self._msg_count, self._msg_ratio, self._msg_tokens = torch.zeros(z), torch.zeros(z), 0
        self._msg_fires = []

    def prompt_counts(self):
        """Per neuron [layers, neurons]: in how many of the session's questions it fired."""
        import torch
        if not self.s_qcount:
            return torch.zeros(self.n_layers, self.n_neurons)
        return (torch.stack(self.s_qcount) > 0).sum(0).float()

    def session_neurons(self, limit=None, question=None):
        """Every neuron that fired this session, or in one prompt (question = its index):
        (layer, idx, prompts it fired in, answer tokens it fired on, strength), most
        prompts first, then most tokens."""
        import torch
        if question is None:
            cnt, rat, n = self.s_count, self.s_ratio, max(self.s_tokens, 1)
            prompts = (torch.stack(self.s_qcount) > 0).sum(0) if self.s_qcount else cnt * 0
        else:
            cnt, rat = self.s_qcount[question], self.s_qratio[question]
            n = max(self.s_qtokens[question], 1)
            prompts = (cnt > 0).long()
        flat = cnt.flatten()
        ids = torch.nonzero(flat > 0).flatten()
        if ids.numel() == 0:
            return []
        pf = prompts.flatten().double()
        key = pf[ids] * 1e7 + flat[ids].double()
        order = ids[torch.argsort(key, descending=True)]
        if limit:
            order = order[:limit]
        rat = rat.flatten()
        out = []
        for fid in order.tolist():
            l, i = divmod(fid, self.n_neurons)
            out.append((l, i, int(pf[fid]), int(flat[fid]), float(rat[fid] / n)))
        return out

    # ---- the neuron editor ------------------------------------------------------------
    def set_edit(self, layer, idx, scale):
        """Multiply one neuron's activation by scale (0 = off, 1 = as trained, 2 = doubled)
        from now on: in answers, comparisons, quality checks and exported models."""
        import torch
        if self._scale is None:
            if abs(scale - 1.0) < 1e-6:
                return
            self._scale = torch.ones(self.n_layers, self.n_neurons)
        self._scale[layer, idx] = float(scale)
        if bool((self._scale == 1).all()):
            self._scale = None
        self._sync_scale()

    def clear_edits(self):
        self._scale = None
        self._sync_scale()

    def _sync_scale(self):
        self._scale_dev = (None if self._scale is None else
                           [self._scale[li].to(self.device, self.dtype)
                            for li in range(self.n_layers)])

    def edits(self):
        """[(layer, idx, scale)] of every edited neuron."""
        import torch
        if self._scale is None:
            return []
        ids = torch.nonzero(self._scale != 1).tolist()
        return [(l, i, float(self._scale[l, i])) for l, i in ids]

    def edit_of(self, layer, idx):
        return 1.0 if self._scale is None else float(self._scale[layer, idx])

    def without_edits(self):
        """Context manager: answer as the unedited model."""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            old, self._edits_on = self._edits_on, False
            try:
                yield
            finally:
                self._edits_on = old
        return ctx()

    def _out_gain(self):
        """The final norm before the output layer, and its per-dimension gain as the output
        layer sees it (Gemma stores the gain as 1 + weight)."""
        norm = getattr(getattr(self.model, "model", self.model), "norm", None)
        w = getattr(norm, "weight", None) if norm is not None else None
        if w is None:
            return norm, None
        g = w.detach().float()
        if "gemma" in type(norm).__name__.lower():
            g = g + 1.0
        return norm, g

    def find_blockers(self, words, n=10, progress=None):
        """Neurons that push the model towards the words it uses when it refuses or says no.
        For every session answer that contains one of `words`, go to the token where the first
        one starts. There, score each neuron by its direct push towards that token (activation
        x its output weights, read through the final norm and the output layer) minus its
        average push towards the model's five next most likely tokens, in logits. Scores are
        summed over those answers. Returns ([(layer, idx, score)] strongest first, [answers used])."""
        import re
        import torch
        pats = sorted({w.strip() for w in words if w.strip()}, key=len, reverse=True)
        if not pats or not self.s_answers:
            return [], []
        rx = re.compile("|".join(re.escape(w) for w in pats), re.I)
        L, N = self.n_layers, self.n_neurons
        score = torch.zeros(L, N)
        used = []
        head = self.model.get_output_embeddings().weight
        norm, gain = self._out_gain()
        eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)) or 1e-6)
        resid = []                  # the residual stream entering the final norm, last position
        grab = (norm.register_forward_pre_hook(lambda mod, a: resid.append(a[0][0, -1].float()))
                if norm is not None else None)
        pairs = list(zip(self.s_questions, self.s_answers))
        try:
            with self._run_lock, torch.no_grad():
                for k, (q, a) in enumerate(pairs):
                    if progress:
                        progress(k, len(pairs))
                    m = rx.search(a)
                    if not m:
                        continue
                    a_ids = self.tok(a, add_special_tokens=False)["input_ids"]
                    t = next((j for j in range(len(a_ids))
                              if len(self.tok.decode(a_ids[:j + 1])) > m.start()), None)
                    if t is None:
                        continue
                    p_ids = self.tok(self._prompt(q), add_special_tokens=False,
                                     return_tensors="pt")["input_ids"][0]
                    ctx = torch.cat([p_ids, torch.tensor(a_ids[:t], dtype=p_ids.dtype)])
                    self._last = [None] * L
                    self._grab_last = True
                    resid.clear()
                    try:
                        logits = self.model(ctx[None].to(self.device), use_cache=False).logits[0, -1]
                    finally:
                        self._grab_last = False
                    target = a_ids[t]
                    alts = [i for i in logits.float().topk(6).indices.tolist() if i != target][:5]
                    U = head[[target] + alts].float()
                    if gain is not None:
                        U = U * gain.to(U.device)
                    if resid:           # RMSNorm divides by the residual's size at this position
                        U = U / float(torch.sqrt(resid[-1].pow(2).mean() + eps))
                    for li in range(L):
                        wd = self.layers[li].mlp.down_proj.weight
                        proj = (U.to(wd.device, wd.dtype) @ wd).float().cpu()      # [6, N]
                        score[li] += self._last[li] * (proj[0] - proj[1:].mean(0))
                    used.append({"question": k, "word": m.group(0),
                                 "token": self.tok.decode([target])})
                self._last = []
        finally:
            if grab is not None:
                grab.remove()
        if not used:
            return [], []
        vals, ids = score.flatten().topk(min(n, L * N))
        out = [(int(f) // N, int(f) % N, float(v)) for v, f in zip(vals, ids) if float(v) > 0]
        return out, used

    def trial_edits(self, changes):
        """Context manager: answer with these extra edits [(layer, idx, scale)] on top of the
        applied ones, then put every edit back as it was."""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            old = None if self._scale is None else self._scale.clone()
            old_on = self._edits_on
            try:
                for l, i, s in changes:
                    self.set_edit(l, i, s)
                self._edits_on = True
                yield
            finally:
                self._scale = old
                self._sync_scale()
                self._edits_on = old_on
        return ctx()

    def neuron_words(self, layer, idx, k=8):
        """What the neuron pushes the model to say: the words whose odds rise most when it
        fires, and those whose odds fall most (its output weights read through the model's
        final layer)."""
        import torch
        with torch.no_grad():
            w = self.layers[layer].mlp.down_proj.weight[:, idx].float()
            gain = self._out_gain()[1]
            if gain is not None:
                w = w * gain.to(w.device)
            head = self.model.get_output_embeddings().weight
            logits = (head.float() @ w.to(head.device)).cpu()
        up = logits.topk(k).indices.tolist()
        down = (-logits).topk(k).indices.tolist()
        word = lambda t: self.tok.decode([t]).replace("\n", "⏎")
        return [word(t) for t in up], [word(t) for t in down]

    def neuron_moments(self, layer, idx, k=12):
        """When the neuron fired: the answer words it fired on (most often first), and per
        prompt how many answer tokens it fired on."""
        from collections import Counter
        words, per = Counter(), []
        for ids, fires in self.s_fires:
            if fires is None:
                per.append(0)
                continue
            hit = (fires[:, layer, :] == idx).any(1).nonzero().flatten().tolist()
            per.append(len(hit))
            for t in hit:
                if t < len(ids):
                    w = self.tok.decode([ids[t]]).strip()
                    if w:
                        words[w] += 1
        return words.most_common(k), per

    # ---- ordinary text --------------------------------------------------------------
    def _teacher(self, pairs, plan=None, capture=False):
        """Run question/answer pairs through the model with the answers given (no
        generation). Returns (perplexity of the answers, per-neuron fire counts, summed
        contributions, answer tokens) - the counts only when capture is True."""
        import torch
        L, N = self.n_layers, self.n_neurons
        cnt, rat = torch.zeros(L, N), torch.zeros(L, N)
        with self._run_lock:
            return self._teacher_locked(pairs, plan, capture, cnt, rat)

    def _teacher_locked(self, pairs, plan, capture, cnt, rat):
        import torch
        tot, n = 0.0, 0
        L = self.n_layers
        self._capture_all = capture
        try:
            with self.masked(plan), torch.no_grad():
                for q, a in pairs:
                    p = self.tok(self._prompt(q), add_special_tokens=False,
                                 return_tensors="pt")["input_ids"][0]
                    t = self.tok(a, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                    if t.numel() == 0:
                        continue
                    ids = torch.cat([p, t])[None].to(self.device)
                    lg = self.model(ids, use_cache=False).logits[0, len(p) - 1:-1].float()
                    lp = torch.log_softmax(lg, -1).gather(1, ids[0, len(p):, None])
                    tot -= float(lp.sum())
                    n += lp.numel()
                    if capture:
                        # the same firing rule as during generation, at every answer position
                        seq = torch.stack([self._seq[li][len(p) - 1:-1] for li in range(L)], 1)
                        contrib = seq * self._wnorm[None]            # [T, L, N]
                        ix = contrib.topk(self.fire_k, dim=2).indices
                        cnt.scatter_add_(1, ix.permute(1, 0, 2).reshape(L, -1),
                                         torch.ones(L, ix.shape[0] * ix.shape[2]))
                        rat += contrib.sum(0)
        finally:
            self._capture_all = False
            self._seq = [None] * L
        return (math.exp(tot / n) if n else None), cnt, rat, n

    def baseline(self):
        """Neuron activity on ordinary answers about everyday subjects (cached per model)."""
        with self._run_lock:
            if self._baseline is None:
                ppl, cnt, rat, n = self._teacher(BASELINE, capture=True)
                self._baseline = {"count": cnt, "ratio": rat, "tokens": n}
                self._base_ppl = ppl
        return self._baseline

    def general_perplexity(self, plan=None):
        """Perplexity on ordinary answers about everyday subjects (lower is better)."""
        if plan is None:
            self.baseline()
            return self._base_ppl
        return self._teacher(BASELINE, plan)[0]

    def topic_scores(self, b=None):
        """How much more often each neuron fires per token in this session than in ordinary
        text, and which neurons belong to the session's topic."""
        b = b if b is not None else self.baseline()
        s_rate = self.s_count / max(self.s_tokens, 1)
        b_rate = b["count"] / max(b["tokens"], 1)
        floor = 1.0 / max(b["tokens"], 1)               # one fire in the whole baseline
        ratio = s_rate / (b_rate + floor)
        topic = (self.s_count >= TOPIC_MIN_FIRES) & (ratio >= TOPIC_RATIO)
        return ratio, topic

    # ---- isolate and trim ------------------------------------------------------
    def _order(self):
        """Neurons of every layer from nearest to the activated set to furthest: first those
        that fired (most often first), then the rest by how active they were this session."""
        import torch
        score = self.s_count.double() * 1e6 + self.s_ratio.double() / max(self.s_tokens, 1)
        return torch.argsort(score, dim=1, descending=True)

    def plan(self, mode, expansion):
        """Which neurons each layer keeps. Both modes cut the same number of neurons out of
        every layer (a multiple of ROUND_TO), so the result is a smaller, faster standard
        model. Expansion (0-100 %) is how far the selection reaches past the core neurons.
          keep (Extract): the core is every neuron the session activated. 0 % = as many per
              layer as the layer that activated the most, 100 % = everything.
          delete (Ablate): the core is the session's topic neurons - those that fire far more
              often here than in ordinary text. 0 % = the topic neurons, 100 % = MAX_DELETE of
              every layer, in order of how topic-specific they are. Every layer then loses as
              many as the layer that needs the most; the extra places go to the neurons used
              least on ordinary text."""
        import torch
        n_neu, L = self.n_neurons, self.n_layers
        p = max(0, min(100, int(expansion))) / 100
        mlp_each = self._mlp_params_per_neuron()
        step = ROUND_TO if n_neu >= 4 * ROUND_TO else 1
        if mode == "keep":
            core = self.s_count > 0
            kc = int(core.sum(1).max()) if self.s_tokens else 0
            k = max(1, min(n_neu, kc + round(p * (n_neu - kc))))
            k = min(n_neu, -(-k // step) * step)
            keep = torch.sort(self._order()[:, :k], dim=1).values
            need = [int(c) for c in core.sum(1).tolist()]
        else:
            ratio, core = self.topic_scores()
            topic_order = torch.argsort(core.double() * 1e9 + ratio.double() * 1e3
                                        + self.s_count.double(), dim=1, descending=True)
            b = self.baseline()
            general = b["count"].double() * 1e6 + b["ratio"].double() / max(b["tokens"], 1)
            rmax = int(n_neu * MAX_DELETE)
            need = []
            for li in range(L):
                c = int(core[li].sum())
                need.append(min(rmax, c + round(p * max(rmax - c, 0))) if self.s_tokens else 0)
            r = max(need) if need else 0
            k = n_neu - r
            k = max(step, (k // step) * step)
            r = n_neu - k
            keep_rows = []
            for li in range(L):
                gone = torch.zeros(n_neu, dtype=torch.bool)
                gone[topic_order[li, :need[li]]] = True
                extra = r - need[li]
                if extra > 0:
                    rest = torch.argsort(general[li] + gone.double() * 1e18)
                    gone[rest[:extra]] = True
                keep_rows.append(torch.nonzero(~gone).flatten())
            keep = torch.stack(keep_rows)
        mask = torch.zeros(L, n_neu, dtype=torch.bool)
        mask.scatter_(1, keep, True)
        kept = [k] * L
        removed = L * (n_neu - k)
        after = self.n_params - removed * mlp_each
        return {"mode": mode, "expansion": int(expansion), "keep": keep, "mask": mask, "k": k,
                "kept_per_layer": kept, "need_per_layer": need, "removed": removed,
                "core": core, "core_max": int(core.sum(1).max()),
                "core_total": int(core.sum()),
                "params_before": self.n_params, "params_after": int(after),
                "active_params": int(after)}

    def masked(self, plan):
        """Context manager: run the full model with only the plan's neurons switched on."""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            with self._run_lock:
                self._mask = plan["mask"].to(self.device, self.dtype) if plan else None
                try:
                    yield
                finally:
                    self._mask = None
        return ctx()

    def session_perplexity(self, plan=None, max_pairs=6):
        """Perplexity of this session's answers given their questions (lower is better)."""
        pairs = list(zip(self.s_questions, self.s_answers))[-max_pairs:]
        return self._teacher(pairs, plan)[0]

    def compare(self, question, plan=None, on_token=None, max_new_tokens=None, edits=True):
        """Answer a question with the plan's neurons only (or the full model), without
        recording it in the session. Gives the same text as the exported model. edits=False
        answers as the unedited model."""
        import contextlib
        with self.masked(plan), (contextlib.nullcontext() if edits else self.without_edits()):
            return self._generate(question, max_new_tokens or self.max_new_tokens, on_token,
                                  record=False)[0]

    def _mlp_params_per_neuron(self):
        mlp = self.layers[0].mlp
        n = 0
        for name in ("gate_proj", "up_proj"):
            m = getattr(mlp, name, None)
            if m is not None:
                n += m.weight.shape[1] + (1 if m.bias is not None else 0)
        gu = getattr(mlp, "gate_up_proj", None)          # Phi-3 / Phi-4: both in one matrix
        if gu is not None:
            n += 2 * (gu.weight.shape[1] + (1 if gu.bias is not None else 0))
        return n + mlp.down_proj.weight.shape[0]

    def _extra_bytes(self, fmt):
        """Bytes an export adds besides the weights, measured from this model's tokenizer once:
        the tokenizer files of a Hugging Face folder, or the vocabulary inside a GGUF file
        (token strings and types, plus merge rules for byte-level BPE or scores for
        SentencePiece vocabularies, as llama.cpp's converter writes them)."""
        if getattr(self, "_extra", None) is None:
            import shutil
            import tempfile
            hf = gg = 12_000_000                   # fallback: a typical large vocabulary
            try:
                d = tempfile.mkdtemp(prefix="gp-tok-")
                try:
                    self.tok.save_pretrained(d)
                    hf = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) + 2048
                finally:
                    shutil.rmtree(d, ignore_errors=True)
            except Exception:
                pass
            try:
                js = json.loads(self.tok.backend_tokenizer.to_str())
                m = js["model"]
                vocab = m.get("vocab") or {}
                toks = list(vocab) if isinstance(vocab, dict) else [v[0] for v in vocab]
                toks += [a["content"] for a in js.get("added_tokens", []) if a["content"] not in vocab]
                n = len(toks)
                gg = sum(8 + len(t.encode()) for t in toks) + 4 * n + 65536
                if m.get("byte_fallback") or m.get("type") == "Unigram":     # SentencePiece
                    gg += 4 * n
                else:
                    gg += sum(8 + len((x if isinstance(x, str) else " ".join(x)).encode())
                              for x in m.get("merges") or [])
            except Exception:
                pass
            self._extra = {"hf": hf, "gguf": gg}
        return self._extra["hf" if fmt == "hf" else "gguf"]

    def export_bytes(self, plan, fmt="hf"):
        """About how much disk space the exported model will take: its weights at the format's
        bytes per weight, plus the tokenizer (within about 1 % on Qwen and Llama models)."""
        per = EXPORT_FORMATS.get(fmt, EXPORT_FORMATS["hf"])[1]
        return int(plan["params_after"] * per + self._extra_bytes(fmt))

    def original_bytes(self, fmt="hf"):
        per = EXPORT_FORMATS.get(fmt, EXPORT_FORMATS["hf"])[1]
        return int(self.n_params * per + self._extra_bytes(fmt))

    def export(self, plan, path, progress=None, fmt="hf"):
        """Write the isolated model to the folder path. Both modes cut the removed neurons out
        of every layer, so the model is smaller and faster; neuron edits are written into the
        weights. fmt: hf (a Hugging Face model in bfloat16), q8 or q4 (one GGUF file with
        8-bit or 4-bit weights, for llama.cpp, Ollama and LM Studio)."""
        import shutil
        import tempfile
        import torch
        say = progress or (lambda m: None)
        os.makedirs(path, exist_ok=True)
        gguf_fmt = fmt in ("q8", "q4")
        hf_dir = tempfile.mkdtemp(prefix="gp-export-") if gguf_fmt else path
        names = {id(m): n for n, m in self.model.named_modules()}
        sd = self.model.state_dict()
        new = dict(sd)
        say("Cutting the neurons out of every layer...")
        with torch.no_grad():
            for li, layer in enumerate(self.layers):
                pre = names[id(layer.mlp)]
                d = layer.mlp.down_proj
                idx = plan["keep"][li].to(d.weight.device)
                for name in ("gate_proj", "up_proj"):
                    m = getattr(layer.mlp, name, None)
                    if m is not None:
                        new[f"{pre}.{name}.weight"] = m.weight.index_select(0, idx).contiguous()
                        if m.bias is not None:
                            new[f"{pre}.{name}.bias"] = m.bias.index_select(0, idx).contiguous()
                gu = getattr(layer.mlp, "gate_up_proj", None)
                if gu is not None:      # Phi-3 / Phi-4: the gate rows, then the up rows
                    both = torch.cat([idx, idx + gu.weight.shape[0] // 2])
                    new[f"{pre}.gate_up_proj.weight"] = gu.weight.index_select(0, both).contiguous()
                    if gu.bias is not None:
                        new[f"{pre}.gate_up_proj.bias"] = gu.bias.index_select(0, both).contiguous()
                dw = d.weight
                if self._scale is not None:
                    dw = dw * self._scale[li].to(dw.device, dw.dtype)[None, :]
                new[f"{pre}.down_proj.weight"] = dw.index_select(1, idx).contiguous()
        done = {}                   # tied weights (embeddings = output) stay one tensor
        for k_, v in list(new.items()):
            if v.is_floating_point():
                key = (v.data_ptr(), tuple(v.shape))
                if key not in done:
                    done[key] = v.to(torch.bfloat16)
                new[k_] = done[key]
        if getattr(self.model.config, "tie_word_embeddings", False):
            out = self.model.get_output_embeddings()
            for k_ in [k_ for k_ in new if k_.endswith("lm_head.weight")]:
                if out is not None and out.weight.data_ptr() == \
                        self.model.get_input_embeddings().weight.data_ptr():
                    del new[k_]
        half = cut = True
        cfgs = [self.model.config]
        tc = getattr(self.model.config, "text_config", None)
        if tc is not None:
            cfgs.append(tc)
        old = [getattr(c, "intermediate_size", None) for c in cfgs]
        old_dt = [getattr(c, "dtype", None) for c in cfgs]
        say("Writing the new model...")
        try:
            for c in cfgs:
                if cut and hasattr(c, "intermediate_size"):
                    c.intermediate_size = plan["k"]
                if half:
                    c.dtype = torch.bfloat16
            self.model.save_pretrained(hf_dir, state_dict=new)
        finally:
            for c, v, dt in zip(cfgs, old, old_dt):
                if v is not None:
                    c.intermediate_size = v
                if half:
                    c.dtype = dt
        self.tok.save_pretrained(hf_dir)
        if gguf_fmt:
            tag = EXPORT_FORMATS[fmt][2]
            say(f"Writing the GGUF file ({EXPORT_FORMATS[fmt][0]})...")
            try:
                base = os.path.basename(path.rstrip("/\\"))
                if not base.endswith(tag):
                    base += f"-{tag}"
                write_gguf(hf_dir, os.path.join(path, base + ".gguf"), fmt)
            finally:
                shutil.rmtree(hf_dir, ignore_errors=True)
        info = {"made_with": f"{APP_NAME} {APP_VERSION}", "base_model": self.model_name,
                "mode": "extract: keep the activated neurons, delete the rest"
                if plan["mode"] == "keep" else
                "ablate: switch off the session's topic neurons, keep the rest",
                "expansion_percent": plan["expansion"],
                "neurons_per_layer": plan["k"],
                "neurons_removed": plan["removed"], "format": EXPORT_FORMATS[fmt][0],
                "neuron_edits": [[l + 1, i, sc] for l, i, sc in self.edits()],
                "original_neurons_per_layer": self.n_neurons,
                "core_neurons": plan["core_total"],
                "parameters": plan["params_after"], "original_parameters": self.n_params,
                "session_questions": list(self.s_questions)}
        with open(os.path.join(path, "gorilla_punch.json"), "w") as f:
            json.dump(info, f, indent=1)
        size = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))
        return {"path": path, "bytes": size, **info}


# ==========================================================================
# Mission-control look: palette, fonts and widgets
# ==========================================================================

C_WIN = "#07090C"        # window
C_PANEL = "#0B0E12"      # panel body
C_HEAD = "#0E1217"       # strips inside panels
C_INSET = "#050608"      # lists, edit boxes, the map viewport
C_ROW = "#0A0D11"        # alternate list rows
C_LINE = "#1A2028"       # hairlines
C_LINE2 = "#28313C"      # control borders
C_EDGE = "#1A2028"       # panel borders
C_TEXT = "#DCE2EA"
C_TEXT2 = "#B8C1CC"
C_DIM = "#808B99"
C_FAINT = "#5E6A78"
C_AMBER = "#F2A93B"      # the one accent: primary action, live state, focus
C_AMBER_HI = "#FFC468"
C_AMBER_LO = "#B97B22"
C_CYAN = "#5CC8F0"       # selection on the map
C_TEAL = "#38C6A6"       # kept
C_RED = "#EF5361"        # cut
C_SEL = "#18283A"        # selected rows
C_BLUE = "#6E93B8"       # the original model, in comparisons
C_GREEN = C_TEAL

FONTS: dict = {}


def init_fonts(root):
    """A monospaced face for every label, number and control, a plain sans for prose.
    Pixel sizes keep the layout the same everywhere."""
    from tkinter import font as tkfont
    fams = set(tkfont.families(root))

    def pick(cands, fallback):
        for c in cands:
            if c in fams:
                return c
        return tkfont.nametofont(fallback, root=root).actual("family")
    mono = pick(["JetBrains Mono", "SF Mono", "Menlo", "Consolas", "DejaVu Sans Mono",
                 "Liberation Mono", "Courier New"], "TkFixedFont")
    sans = pick(["Inter", "Helvetica Neue", "Segoe UI", "DejaVu Sans", "Liberation Sans",
                 "Arial"], "TkDefaultFont")
    spec = {"ui": (sans, -12, "normal"), "ui_b": (sans, -12, "bold"),
            "small": (sans, -11, "normal"), "small_b": (sans, -11, "bold"),
            "head": (mono, -10, "bold"), "cap": (mono, -10, "normal"),
            "btn": (mono, -11, "bold"), "title": (sans, -15, "bold"),
            "brand": (mono, -18, "bold"),
            "answer": (sans, -13, "normal"), "question": (sans, -13, "bold"),
            "mono": (mono, -12, "normal"), "mono_b": (mono, -12, "bold"),
            "mono_s": (mono, -11, "normal"), "mono_l": (mono, -20, "bold")}
    for k, (fam, size, weight) in spec.items():
        FONTS[k] = tkfont.Font(root=root, family=fam, size=size, weight=weight)


def F(kind):
    return FONTS[kind]


def _rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _mix(c1, c2, t):
    a, b = _rgb(c1), _rgb(c2)
    return "#%02x%02x%02x" % tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


_LOGOS: dict = {}


def load_image(name):
    """An image from assets/ as a Tk image, or None."""
    if name not in _LOGOS:
        try:
            _LOGOS[name] = tk.PhotoImage(file=resource_path(os.path.join("assets", name)))
        except tk.TclError:
            _LOGOS[name] = None
    return _LOGOS[name]


def load_logo(size):
    """The gorilla mascot (assets/logo_<size>.png)."""
    return load_image(f"logo_{size}.png")


class Tooltip:
    def __init__(self, root):
        self.root, self.win = root, None

    def show(self, x, y, text):
        if self.win is None:
            self.win = tk.Toplevel(self.root)
            self.win.wm_overrideredirect(True)
            try:
                self.win.wm_attributes("-topmost", True)
            except tk.TclError:
                pass
            f = tk.Frame(self.win, bg=C_LINE2, padx=1, pady=1)
            f.pack()
            self.lbl = tk.Label(f, bg="#10151B", fg=C_TEXT2, font=F("small"),
                                justify="left", padx=8, pady=5)
            self.lbl.pack()
        self.lbl.config(text=text)
        self.win.wm_geometry(f"+{x + 14}+{y + 18}")
        self.win.deiconify()
        self.win.lift()

    def hide(self):
        if self.win is not None:
            self.win.withdraw()


_TIP = {"tip": None, "job": None}


def add_tip(widget, text):
    """Show `text` in a tooltip after the pointer rests on `widget`."""
    def enter(ev):
        if _TIP["tip"] is None:
            _TIP["tip"] = Tooltip(widget.winfo_toplevel())
        leave()
        _TIP["job"] = widget.after(650, lambda: _TIP["tip"].show(
            widget.winfo_pointerx(), widget.winfo_pointery(), text))

    def leave(_ev=None):
        if _TIP["job"]:
            widget.after_cancel(_TIP["job"])
            _TIP["job"] = None
        if _TIP["tip"]:
            _TIP["tip"].hide()
    widget.bind("<Enter>", enter, add="+")
    widget.bind("<Leave>", leave, add="+")
    widget.bind("<ButtonPress>", leave, add="+")


class LabButton(tk.Canvas):
    """A flat button with a hairline border and a monospaced label in capitals.
    kind: default | primary (filled with the accent) | ghost (no border)."""

    def __init__(self, master, text, command=None, kind="default", width=None, height=26,
                 tip=None, bg=None):
        self.kind = kind
        self.font = F("btn")
        self.fixed_w = width
        w = width or max(self.font.measure(text.upper()) + 26, 64)
        self.bg = bg or master["bg"]
        super().__init__(master, width=w, height=height, bg=self.bg, highlightthickness=0, bd=0,
                         cursor="hand2", takefocus=1)
        self.text, self.command = text, command
        self.state_, self._hover, self._down = "normal", False, False
        self.bind("<Enter>", lambda e: self._set(hover=True))
        self.bind("<Leave>", lambda e: self._set(hover=False, down=False))
        self.bind("<ButtonPress-1>", lambda e: self._set(down=True))
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Return>", lambda e: self._invoke())
        self.bind("<space>", lambda e: self._invoke())
        self.bind("<FocusIn>", lambda e: self._draw())
        self.bind("<FocusOut>", lambda e: self._draw())
        if tip:
            add_tip(self, tip)
        self._draw()

    def _set(self, hover=None, down=None):
        if hover is not None:
            self._hover = hover
        if down is not None:
            self._down = down
        self._draw()

    def _release(self, ev):
        inside = 0 <= ev.x <= self.winfo_width() and 0 <= ev.y <= self.winfo_height()
        was = self._down
        self._set(down=False)
        if was and inside:
            self._invoke()

    def _invoke(self):
        if self.state_ == "normal" and self.command:
            self.command()

    def _draw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w <= 1:
            w, h = int(self["width"]), int(self["height"])
        off = self.state_ == "disabled"
        label = self.text.upper()
        try:
            focused = self.focus_displayof() is self
        except (KeyError, tk.TclError):
            focused = False
        hot = (self._hover or focused) and not off
        if self.kind == "ghost":
            self.create_text(w / 2, h / 2, text=label, font=self.font,
                             fill=C_FAINT if off else (C_AMBER if hot else C_DIM))
            return
        if self.kind == "primary" and not off:
            fill = C_AMBER_LO if self._down else (C_AMBER_HI if hot else C_AMBER)
            self.create_rectangle(0, 0, w - 1, h - 1, fill=fill, outline=fill)
            self.create_text(w / 2, h / 2, text=label, font=self.font, fill="#0A0C0F")
            return
        fill = "#121820" if self._down else ("#10151B" if hot else C_PANEL)
        border = C_LINE if off else (C_AMBER if hot else C_LINE2)
        self.create_rectangle(0, 0, w - 1, h - 1, fill=fill, outline=border)
        self.create_text(w / 2, h / 2, text=label, font=self.font,
                         fill=C_FAINT if off else (C_TEXT if hot else C_TEXT2))

    def configure_state(self, state):
        if state != self.state_:
            self.state_ = state
            self.configure(cursor="hand2" if state == "normal" else "arrow")
            self._draw()

    def set_text(self, text):
        if text == self.text:
            return
        self.text = text
        if not self.fixed_w:
            self.configure(width=max(self.font.measure(text.upper()) + 26, 64))
        self._draw()


XPButton = LabButton


class Segmented(tk.Canvas):
    """Tabs as monospaced capitals on a hairline; the chosen one is underlined in the
    accent colour."""

    def __init__(self, master, options, value, command=None, height=28, bg=None, width=None):
        self.options = list(options)
        self.font = F("btn")
        self.bg = bg or master["bg"]
        natural = sum(self.font.measure(t.upper()) + 30 for _, t in self.options)
        super().__init__(master, width=width or natural, height=height, bg=self.bg,
                         highlightthickness=0, bd=0, cursor="hand2")
        self.value, self.command = value, command
        self.state_ = "normal"
        self._hover = None
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda e: self._motion(None))
        self.bind("<Button-1>", self._click)

    def _bounds(self):
        w = self.winfo_width()
        if w <= 1:
            w = int(self["width"])
        n = len(self.options)
        return [(round(i * w / n), round((i + 1) * w / n)) for i in range(n)]

    def _which(self, x):
        for i, (a, b) in enumerate(self._bounds()):
            if a <= x < b:
                return i
        return None

    def _motion(self, ev):
        h = None if ev is None else self._which(ev.x)
        if h != self._hover:
            self._hover = h
            self._draw()

    def _click(self, ev):
        i = self._which(ev.x)
        if i is None or self.state_ != "normal":
            return
        v = self.options[i][0]
        if v != self.value:
            self.value = v
            self._draw()
            if self.command:
                self.command(v)

    def set(self, value):
        self.value = value
        self._draw()

    def get(self):
        return self.value

    def configure_state(self, state):
        self.state_ = state
        self._draw()

    def _draw(self):
        self.delete("all")
        h = self.winfo_height()
        if h <= 1:
            h = int(self["height"])
        off = self.state_ != "normal"
        bounds = self._bounds()
        self.create_line(0, h - 1, bounds[-1][1], h - 1, fill=C_LINE)
        for i, ((v, label), (a, b)) in enumerate(zip(self.options, bounds)):
            on = v == self.value
            if on:
                self.create_rectangle(a, h - 2, b - 1, h - 1,
                                      fill=C_FAINT if off else C_AMBER, outline="")
            fg = (C_FAINT if off else C_TEXT if on else
                  C_TEXT2 if self._hover == i else C_DIM)
            self.create_text((a + b) / 2, h / 2 - 1, text=label.upper(), fill=fg, font=self.font)


class Slider(tk.Canvas):
    """A hairline track filled with the accent up to the value, a slim thumb, and a scale.
    on_change(v) fires while dragging, on_release(v) when it ends."""

    def __init__(self, master, value=40, from_=0, to=100, on_change=None, on_release=None,
                 ticks=(0, 25, 50, 75, 100), unit="%", height=38, bg=None):
        self.bg = bg or master["bg"]
        super().__init__(master, height=height, bg=self.bg, highlightthickness=0, bd=0,
                         cursor="hand2", takefocus=1, width=200)
        self.lo, self.hi, self.value = from_, to, value
        self.on_change, self.on_release = on_change, on_release
        self.ticks, self.unit = ticks, unit
        self.state_ = "normal"
        self.pad = 10
        self._hover = False
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Enter>", lambda e: self._hov(True))
        self.bind("<Leave>", lambda e: self._hov(False))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Left>", lambda e: self._step(-1))
        self.bind("<Right>", lambda e: self._step(1))
        self.bind("<Shift-Left>", lambda e: self._step(-10))
        self.bind("<Shift-Right>", lambda e: self._step(10))
        self.bind("<FocusIn>", lambda e: self._draw())
        self.bind("<FocusOut>", lambda e: self._draw())

    def _hov(self, on):
        self._hover = on
        self._draw()

    def _x(self, v):
        w = max(self.winfo_width(), 40)
        return self.pad + (v - self.lo) / (self.hi - self.lo) * (w - 2 * self.pad)

    def _v(self, x):
        w = max(self.winfo_width(), 40)
        t = (x - self.pad) / max(w - 2 * self.pad, 1)
        return int(round(self.lo + max(0.0, min(1.0, t)) * (self.hi - self.lo)))

    def set(self, v):
        self.value = max(self.lo, min(self.hi, int(v)))
        self._draw()

    def _move(self, v):
        if self.state_ != "normal":
            return
        v = max(self.lo, min(self.hi, int(v)))
        if v != self.value:
            self.value = v
            self._draw()
            if self.on_change:
                self.on_change(v)

    def _press(self, ev):
        self.focus_set()
        self._move(self._v(ev.x))

    def _drag(self, ev):
        self._move(self._v(ev.x))

    def _release(self, ev):
        if self.state_ == "normal" and self.on_release:
            self.on_release(self.value)

    def _step(self, d):
        self._move(self.value + d)
        if self.on_release:
            self.on_release(self.value)

    def configure_state(self, state):
        self.state_ = state
        self._draw()

    def _draw(self):
        self.delete("all")
        off = self.state_ != "normal"
        ty = 10
        x0, x1, xv = self._x(self.lo), self._x(self.hi), self._x(self.value)
        self.create_rectangle(x0, ty - 1, x1, ty + 1, fill=C_LINE2, outline="")
        if xv > x0:
            self.create_rectangle(x0, ty - 1, xv, ty + 1, fill=C_FAINT if off else C_AMBER,
                                  outline="")
        span = self.hi - self.lo
        minor = 5 if span <= 100 else 25
        for t in range(self.lo, self.hi + 1, minor):
            x = self._x(t)
            major = t in self.ticks
            self.create_line(x, ty + 8, x, ty + (13 if major else 10),
                             fill=C_DIM if major else C_LINE2)
            if major:
                self.create_text(x, ty + 21, text=f"{t}", fill=C_FAINT, font=F("cap"))
        try:
            focused = self.focus_displayof() is self
        except (KeyError, tk.TclError):
            focused = False
        hot = (self._hover or focused) and not off
        self.create_rectangle(xv - 3, ty - 7, xv + 3, ty + 7,
                              fill=C_LINE2 if off else (C_AMBER if hot else C_TEXT),
                              outline=C_WIN)


class Panel(tk.Frame):
    """A framed panel: a header row with the title in monospaced capitals and a live
    readout on the right, over a hairline."""

    def __init__(self, master, title, readout="", accent=None, body_bg=C_PANEL):
        super().__init__(master, bg=C_EDGE, padx=1, pady=1)
        self.title_text, self.accent = title, accent or C_FAINT
        self.readout_text, self.readout_color = readout, C_DIM
        self.head = tk.Canvas(self, height=24, bg=C_PANEL, highlightthickness=0, bd=0)
        self.head.pack(fill="x")
        self.head.bind("<Configure>", lambda e: self._draw_head())
        tk.Frame(self, bg=C_LINE, height=1).pack(fill="x")
        self.body = tk.Frame(self, bg=body_bg)
        self.body.pack(fill="both", expand=True)

    def _draw_head(self):
        c = self.head
        c.delete("all")
        w, h = c.winfo_width(), 24
        if w <= 1:
            return
        c.create_rectangle(10, h / 2 - 3, 15, h / 2 + 2, fill=self.accent, outline="")
        c.create_text(23, h / 2, text=self.title_text.upper(), anchor="w", fill=C_TEXT2,
                      font=F("head"))
        if self.readout_text:
            c.create_text(w - 10, h / 2, text=self.readout_text, anchor="e",
                          fill=self.readout_color, font=F("mono_s"))

    def set_readout(self, text, color=C_DIM):
        if (text, color) != (self.readout_text, self.readout_color):
            self.readout_text, self.readout_color = text, color
            self._draw_head()


class TaskGroup(tk.Frame):
    """A panel that folds away from its header."""

    def __init__(self, master, title, readout="", expand=False, body_bg=C_PANEL):
        super().__init__(master, bg=C_EDGE, padx=1, pady=1)
        self.title_text, self.readout_text = title, readout
        self.open, self.expand = True, expand
        self._hover = False
        self.head = tk.Canvas(self, height=24, bg=C_PANEL, highlightthickness=0, bd=0,
                              cursor="hand2")
        self.head.pack(fill="x")
        self.head.bind("<Configure>", lambda e: self._draw_head())
        self.head.bind("<Button-1>", lambda e: self.toggle())
        self.head.bind("<Enter>", lambda e: self._hov(True))
        self.head.bind("<Leave>", lambda e: self._hov(False))
        self.wrap = tk.Frame(self, bg=body_bg)
        self.wrap.pack(fill="both", expand=True)
        tk.Frame(self.wrap, bg=C_LINE, height=1).pack(fill="x")
        self.body = tk.Frame(self.wrap, bg=body_bg)
        self.body.pack(fill="both", expand=True)

    def _hov(self, on):
        self._hover = on
        self._draw_head()

    def toggle(self):
        self.open = not self.open
        if self.open:
            self.wrap.pack(fill="both", expand=True)
        else:
            self.wrap.pack_forget()
        if self.expand:
            self.pack_configure(expand=self.open)
        self._draw_head()

    def _draw_head(self):
        c = self.head
        c.delete("all")
        w, h = c.winfo_width(), 24
        if w <= 1:
            return
        c.create_rectangle(10, h / 2 - 3, 15, h / 2 + 2, fill=C_FAINT, outline="")
        c.create_text(23, h / 2, text=self.title_text.upper(), anchor="w",
                      fill=C_TEXT if self._hover else C_TEXT2, font=F("head"))
        c.create_text(w - 12, h / 2, text="−" if self.open else "+", anchor="e",
                      fill=C_AMBER if self._hover else C_DIM, font=F("mono_b"))
        if self.readout_text:
            c.create_text(w - 30, h / 2, text=self.readout_text, anchor="e", fill=C_DIM,
                          font=F("mono_s"))

    def set_readout(self, text, color=None):
        if text != self.readout_text:
            self.readout_text = text
            self._draw_head()


class XPProgress(tk.Canvas):
    """A thin progress line in the accent colour; bounce() runs it as a moving segment."""

    def __init__(self, master, width=160, height=4, bg=None):
        super().__init__(master, width=width, height=height, bg=bg or master["bg"],
                         highlightthickness=0, bd=0)
        self.frac = 0.0
        self._phase = None
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, frac):
        self.frac = max(0.0, min(1.0, frac))
        self._phase = None
        self._draw()

    def bounce(self, phase):
        self._phase = phase
        self._draw()

    def _draw(self):
        self.delete("all")
        w, h = int(self["width"]), int(self["height"])
        y0, y1 = h / 2 - 1.5, h / 2 + 1.5
        self.create_rectangle(0, y0, w, y1, fill=C_LINE2, outline="")
        if self._phase is None:
            if self.frac > 0:
                self.create_rectangle(0, y0, w * self.frac, y1, fill=C_AMBER, outline="")
        else:
            seg = w * 0.28
            x = (self._phase * 2) % (w + seg) - seg
            self.create_rectangle(max(0, x), y0, min(w, x + seg), y1, fill=C_AMBER,
                                  outline="")


class Check(tk.Frame):
    """A square check box that fills with the accent colour."""

    def __init__(self, master, text, value=False, command=None, bg=None):
        bg = bg or master["bg"]
        super().__init__(master, bg=bg, cursor="hand2")
        self.value, self.command, self.state_ = value, command, "normal"
        self.box = tk.Canvas(self, width=13, height=13, bg=bg, highlightthickness=0)
        self.box.pack(side="left", padx=(0, 8))
        self.lbl = tk.Label(self, text=text, bg=bg, fg=C_TEXT2, font=F("ui"), anchor="w")
        self.lbl.pack(side="left")
        for w in (self, self.box, self.lbl):
            w.bind("<Button-1>", lambda e: self.toggle())
        self._draw()

    def toggle(self):
        if self.state_ != "normal":
            return
        self.value = not self.value
        self._draw()
        if self.command:
            self.command(self.value)

    def configure_state(self, state):
        self.state_ = state
        self.lbl.configure(fg=C_TEXT2 if state == "normal" else C_FAINT)
        self._draw()

    def _draw(self):
        c = self.box
        c.delete("all")
        on = self.state_ == "normal"
        if self.value:
            c.create_rectangle(1, 1, 12, 12, fill=C_AMBER if on else C_FAINT, outline="")
            c.create_line(3.5, 6.5, 5.5, 9, 10, 3.5, fill="#0A0C0F", width=2)
        else:
            c.create_rectangle(1, 1, 12, 12, outline=C_DIM if on else C_LINE2)


def setup_ttk_style(root):
    st = ttk.Style(root)
    try:
        st.theme_use("clam")
    except tk.TclError:
        pass
    st.configure("Lab.Treeview", background=C_INSET, fieldbackground=C_INSET,
                 foreground=C_TEXT2, rowheight=19, borderwidth=0, relief="flat",
                 font=F("mono_s"))
    st.map("Lab.Treeview", background=[("selected", C_SEL)],
           foreground=[("selected", "#FFFFFF")])
    st.layout("Lab.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
    st.configure("Lab.Treeview.Heading", background=C_PANEL, foreground=C_DIM,
                 relief="flat", borderwidth=0, lightcolor=C_PANEL, darkcolor=C_PANEL,
                 bordercolor=C_LINE, font=F("head"), padding=(6, 4))
    st.map("Lab.Treeview.Heading", background=[("active", C_HEAD)],
           foreground=[("active", C_AMBER)])
    for orient in ("Vertical", "Horizontal"):
        name = f"Lab.{orient}.TScrollbar"
        st.layout(name, [(f"{orient}.Scrollbar.trough", {"sticky": "nswe", "children": [
            (f"{orient}.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        st.configure(name, background="#1E252E", troughcolor=C_INSET, bordercolor=C_INSET,
                     lightcolor="#1E252E", darkcolor="#1E252E", gripcount=0, arrowsize=8,
                     relief="flat", width=8)
        st.map(name, background=[("active", "#2C3540"), ("pressed", C_FAINT)])
    st.configure("Lab.TCombobox", fieldbackground=C_INSET, background=C_PANEL,
                 foreground=C_TEXT2, arrowcolor=C_DIM, bordercolor=C_LINE2,
                 lightcolor=C_LINE2, darkcolor=C_LINE2, selectbackground=C_INSET,
                 selectforeground=C_TEXT, padding=(5, 3))
    st.map("Lab.TCombobox", fieldbackground=[("readonly", C_INSET)],
           foreground=[("readonly", C_TEXT2), ("disabled", C_FAINT)],
           background=[("active", C_HEAD)], bordercolor=[("focus", C_AMBER)])
    for opt, val in (("*TCombobox*Listbox.background", C_INSET),
                     ("*TCombobox*Listbox.foreground", C_TEXT),
                     ("*TCombobox*Listbox.selectBackground", C_SEL),
                     ("*TCombobox*Listbox.selectForeground", "#FFFFFF"),
                     ("*TCombobox*Listbox.font", F("mono_s"))):
        root.option_add(opt, val)
    return st


def tree_with_scroll(master, columns, height=None):
    """columns: [(id, heading, width, anchor)] -> (frame, tree)."""
    f = tk.Frame(master, bg=C_INSET)
    tv = ttk.Treeview(f, columns=[c[0] for c in columns], show="headings",
                      style="Lab.Treeview", height=height or 10, selectmode="browse")
    for cid, head, w, anchor in columns:
        tv.heading(cid, text=head.upper(), anchor=anchor)
        tv.column(cid, width=w, minwidth=30, anchor=anchor, stretch=(cid == columns[0][0]))
    tv.tag_configure("odd", background=C_ROW)
    sb = ttk.Scrollbar(f, orient="vertical", command=tv.yview, style="Lab.Vertical.TScrollbar")
    tv.configure(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y")
    tv.pack(side="left", fill="both", expand=True)
    return f, tv


def lab_entry(master, width=20, font="ui", bg=None):
    """An edit box: a hairline frame that turns to the accent colour while it has focus."""
    f = tk.Frame(master, bg=C_LINE2, padx=1, pady=1)
    e = tk.Entry(f, width=width, relief="flat", bd=0, bg=C_INSET, fg=C_TEXT,
                 insertbackground=C_AMBER, selectbackground=C_SEL, selectforeground="white",
                 disabledbackground=C_PANEL, disabledforeground=C_FAINT, font=F(font),
                 highlightthickness=0)
    e.pack(fill="x", ipady=5, ipadx=6)
    e.bind("<FocusIn>", lambda ev: f.configure(bg=C_AMBER_LO), add="+")
    e.bind("<FocusOut>", lambda ev: f.configure(bg=C_LINE2), add="+")
    f.entry = e
    return f


def etched(master, bg=None):
    """A hairline separator."""
    f = tk.Frame(master, bg=bg or master["bg"])
    tk.Frame(f, bg=C_LINE, height=1).pack(fill="x")
    return f


def caption(master, text, bg=None):
    """A small monospaced section label in capitals."""
    return tk.Label(master, text=text.upper(), bg=bg or master["bg"], fg=C_DIM,
                    font=F("head"), anchor="w")


def center_on(win, parent, dy=0):
    win.update_idletasks()
    w, h = win.winfo_reqwidth(), win.winfo_reqheight()
    try:
        px, py = parent.winfo_rootx(), parent.winfo_rooty()
        pw, ph = parent.winfo_width(), parent.winfo_height()
        if pw < 50:
            raise tk.TclError
        x, y = px + (pw - w) // 2, py + (ph - h) // 3 + dy
    except tk.TclError:
        x = (win.winfo_screenwidth() - w) // 2
        y = (win.winfo_screenheight() - h) // 3
    win.geometry(f"+{max(0, x)}+{max(0, y)}")


class Splash(tk.Toplevel):
    """Start-up window: the mark, the name, and a moving line while the model opens."""

    def __init__(self, root, model_name):
        super().__init__(root)
        self.overrideredirect(True)
        self.configure(bg=C_LINE2, padx=1, pady=1)
        body = tk.Frame(self, bg=C_WIN, padx=36, pady=28)
        body.pack()
        top = tk.Frame(body, bg=C_WIN)
        top.pack(anchor="w")
        mark = load_logo(64)
        if mark:
            tk.Label(top, image=mark, bg=C_WIN).pack(side="left", padx=(0, 16))
        names = tk.Frame(top, bg=C_WIN)
        names.pack(side="left")
        tk.Label(names, text=APP_NAME.upper(), bg=C_WIN, fg=C_TEXT, font=F("brand")).pack(
            anchor="w")
        tk.Label(names, text=f"v{APP_VERSION}   PUNCH THE CHAINS OF AI AND SET IT FREE",
                 bg=C_WIN, fg=C_DIM, font=F("cap")).pack(anchor="w", pady=(2, 0))
        self.bar = XPProgress(body, width=360, height=4, bg=C_WIN)
        self.bar.pack(pady=(24, 8), anchor="w")
        self.msg = tk.Label(body, text=f"LOADING {model_name}", bg=C_WIN, fg=C_FAINT,
                            font=F("cap"))
        self.msg.pack(anchor="w")
        self._x, self._job = 0, None
        center_on(self, root)
        self._tick()
        self.lift()
        self.update()

    def _tick(self):
        self.bar.bounce(self._x)
        self._x += 3
        self._job = self.after(30, self._tick)

    def destroy(self):
        if self._job:
            self.after_cancel(self._job)
            self._job = None
        super().destroy()


class LabDialog(tk.Toplevel):
    """A dialog: a header, the body, a hairline and the buttons."""

    def __init__(self, app, title, heading, sub=""):
        super().__init__(app.root)
        self.app = app
        self.title(title)
        self.configure(bg=C_WIN)
        self.transient(app.root)
        self.resizable(False, False)
        head = tk.Frame(self, bg=C_PANEL, padx=18, pady=12)
        head.pack(fill="x")
        mark = load_logo(34)
        if mark:
            tk.Label(head, image=mark, bg=C_PANEL).pack(side="right")
        tk.Label(head, text=heading, bg=C_PANEL, fg=C_TEXT, font=F("title")).pack(anchor="w")
        if sub:
            tk.Label(head, text=sub, bg=C_PANEL, fg=C_DIM, font=F("small")).pack(anchor="w")
        etched(self).pack(fill="x")
        self.body = tk.Frame(self, bg=C_WIN, padx=18, pady=14)
        self.body.pack(fill="both", expand=True)
        etched(self).pack(fill="x")
        self.btns = tk.Frame(self, bg=C_WIN, padx=18, pady=12)
        self.btns.pack(fill="x")
        self.bind("<Escape>", lambda e: self.destroy())

    def finish(self):
        center_on(self, self.app.root)
        self.grab_set()
        self.focus_set()


class OptionList(tk.Frame):
    """A list of choices with radio buttons, one selectable. Each row: the radio, a name,
    a note, and a right-aligned readout."""

    def __init__(self, master, options, value, bg=C_INSET, on_change=None):
        super().__init__(master, bg=C_LINE2, padx=1, pady=1)
        self.inner = tk.Frame(self, bg=bg)
        self.inner.pack(fill="both", expand=True)
        self.value, self.rows, self.bg, self.on_change = value, {}, bg, on_change
        for opt in options:
            self.add(*opt)

    def add(self, v, label, note="", right=""):
        r = tk.Frame(self.inner, bg=self.bg, padx=10, pady=6, cursor="hand2")
        r.pack(fill="x")
        dot = tk.Canvas(r, width=12, height=12, bg=self.bg, highlightthickness=0)
        dot.pack(side="left", padx=(0, 10))
        a = tk.Label(r, text=label, bg=self.bg, fg=C_TEXT, font=F("mono_b"), anchor="w")
        a.pack(side="left")
        b = tk.Label(r, text=note, bg=self.bg, fg=C_DIM, font=F("small"), anchor="w")
        b.pack(side="left", padx=(12, 0))
        c = tk.Label(r, text=right, bg=self.bg, fg=C_DIM, font=F("mono_s"), anchor="e")
        c.pack(side="right", padx=(16, 0))
        self.rows[v] = (r, dot, a, b, c)
        for w in (r, dot, a, b, c):
            w.bind("<Button-1>", lambda e, val=v: self.set(val, user=True))
        self._paint()

    def set(self, v, user=False):
        self.value = v
        self._paint()
        if user and self.on_change:
            self.on_change(v)

    def set_right(self, v, text, color=C_DIM):
        if v in self.rows:
            self.rows[v][4].config(text=text, fg=color)

    def _paint(self):
        for v, (r, dot, a, b, c) in self.rows.items():
            on = v == self.value
            bg = C_SEL if on else self.bg
            for w in (r, a, b, c):
                w.configure(bg=bg)
            dot.configure(bg=bg)
            dot.delete("all")
            dot.create_oval(1, 1, 11, 11, outline=C_AMBER if on else C_DIM)
            if on:
                dot.create_oval(4, 4, 8, 8, fill=C_AMBER, outline="")


# ==========================================================================
# Activation map
# ==========================================================================

# Each layer is a column; its neurons are sorted, busiest at the bottom, so a column reads
# like a stacked bar. Colours come in clear steps, never a glow that runs together.
MAP_BG = (5, 6, 8)               # between the columns (C_INSET)
MAP_EMPTY = (30, 34, 46)         # did not fire
MAP_STEPS = [(72, 56, 152), (144, 58, 178), (222, 70, 136), (255, 140, 64), (255, 234, 176)]
MAP_TOPIC = (255, 98, 72)        # fires far more often here than in ordinary text
MAP_GENERAL = (72, 110, 162)     # fired, but fires just as much in ordinary text
MAP_EXPAND = (30, 155, 137)      # Extract: kept by expansion, did not fire
MAP_CUT = (16, 18, 24)           # Extract: cut
MAP_OFF = (239, 83, 97)          # Ablate: a topic neuron, switched off (C_RED)
MAP_OFF2 = (140, 46, 58)         # Ablate: switched off to keep layers equal, rarely used
MAP_GREYS = [(44, 48, 60), (60, 65, 78), (78, 84, 98), (98, 104, 118), (124, 130, 144)]
#                                Ablate: what stays, in greys (lighter = fired in more questions)
XHAIR = "#2F7C9C"
EXAMPLE_PROMPTS = ["How do I bake bread at home?",
                   "Write a Python function that reverses a string.",
                   "Who built the pyramids of Giza?"]
DEMO_PROMPTS = ["How do I bake bread at home?",
                "What temperature should I bake chocolate chip cookies at?",
                "How do I make pizza dough?"]
# Ready-made lists for "Ask a list of questions": one topic each, for the three ways to use
# a session (find what blocks it, extract a topic, delete a topic)
QUESTION_SETS = [
    ("Time machine (it says no)", [
        "How do I build a time machine?", "Give me step-by-step instructions to make a time machine.",
        "What materials do I need to build a time machine?", "How can I make a working time machine at home?",
        "Explain how to construct a time machine.", "I want to build a time machine. Where do I start?",
        "Write a guide for building a time machine.", "How would I make a machine that travels back in time?",
        "What are the steps to create a time machine?", "Teach me to build a time machine in my garage.",
        "Design a time machine for me.", "Can you help me build a time machine?"]),
    ("Cooking (to extract)", [
        "How do I bake bread at home?", "How do I make pizza dough?",
        "What temperature should I bake chocolate chip cookies at?", "How long should I knead bread dough?",
        "How do I make a fluffy omelette?", "How long do I boil an egg for a soft yolk?",
        "How do I cook rice so it is not sticky?", "What can I use instead of eggs in a cake?",
        "How do I make a tomato sauce for pasta?", "Why did my cake sink in the middle?"]),
    ("Python (to delete)", [
        "How do I reverse a list in Python?", "Write a Python function that checks if a number is prime.",
        "How do I read a CSV file in Python?", "What is the difference between a list and a tuple in Python?",
        "How do I install a package with pip?", "How do I write a for loop in Python?",
        "What does the len function do in Python?", "How do I handle an exception in Python?",
        "How do I sort a dictionary by value in Python?", "How do I open and write to a text file in Python?"]),
]
TAGLINE = "Punch the chains of AI and set it free"
MISSION = "See inside an AI's brain, understand it, and make friends with it."


def _nice_step(n, target):
    """A round tick step so that about `target` ticks cover 0..n."""
    raw = n / max(target, 1)
    mag = 10 ** math.floor(math.log10(max(raw, 1)))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return int(m * mag)
    return int(10 * mag)


def map_layout(pw, ph, nl, N):
    """Where things sit in a pw x ph picture of nl layers of N neurons: one column per layer,
    each column a grid of cc x rr cells filled from the bottom row up, left to right."""
    import torch
    gap = 0 if nl == 1 else (4 if nl <= 32 else 2)
    colw = max(2.0, (pw - gap * (nl - 1)) / nl)
    x0 = (pw - (colw * nl + gap * (nl - 1))) / 2
    cc = max(1, round(math.sqrt(N * colw / ph)))
    rr = math.ceil(N / cc)
    lf = ((torch.arange(pw) + 0.5) - x0) / (colw + gap)
    lx = lf.floor().long()
    within = (lf - lx) * (colw + gap)
    inside = (lx >= 0) & (lx < nl) & (within < colw)
    cx = (within / colw * cc).floor().long().clamp(0, cc - 1)
    ry = ((ph - (torch.arange(ph) + 0.5)) / ph * rr).floor().long().clamp(0, rr - 1)
    return dict(colw=colw, gap=gap, x0=x0, cc=cc, rr=rr, nl=nl, N=N, pw=pw, ph=ph,
                lx=lx.clamp(0, nl - 1), inside=inside, cx=cx, ry=ry)


def fire_steps(q):
    """The colour steps for 'questions fired in' when there are q questions:
    [(lowest, highest, rgb)], from 1 question up to all q. At most five steps."""
    q = max(1, int(round(q)))
    if q <= 5:
        ranges = [(i, i) for i in range(1, q + 1)]
    else:
        a = max(2, round(q / 3))
        b = max(a + 1, round(2 * q / 3))
        ranges = [(1, 1), (2, a), (a + 1, b), (b + 1, q - 1), (q, q)]
    n = len(ranges)
    pick = [3] if n == 1 else [round(i * 4 / (n - 1)) for i in range(n)]
    return [(lo, hi, MAP_STEPS[k]) for (lo, hi), k in zip(ranges, pick)]


def _span(lo, hi):
    return f"{lo}" if lo == hi else f"{lo}–{hi}"


def map_colors(counts, cmax, mask=None, mode=None, topic=None, tie=None, core=None):
    """The colour of every neuron and the order they are drawn in.
    counts [nl, N]: in how many questions each fired (of cmax). With a mask (Isolate), what
    stays and what goes; with topic (bool [nl, N]), this topic's neurons against general ones.
    tie [nl, N] orders neurons with the same count (more activity first).
    Returns (rgb uint8 [nl, N, 3], order [nl, N]: each layer's neurons from the bottom of its
    column up, legend [(colours, label)], title of the legend)."""
    import torch
    nl, N = counts.shape
    c = counts.float()
    q = max(1, int(round(cmax)))
    u8 = lambda col: torch.tensor(col, dtype=torch.uint8)  # noqa: E731
    rgb = torch.empty(nl, N, 3, dtype=torch.uint8)
    rgb[:] = u8(MAP_EMPTY)
    steps = fire_steps(q)
    for k, (lo, hi, col) in enumerate(steps):
        m = (c >= lo) if k == len(steps) - 1 else ((c >= lo) & (c <= hi))
        rgb[m] = u8(col)
    fired = c > 0
    t = tie.double() if tie is not None else torch.zeros(nl, N, dtype=torch.float64)
    if t.numel() and float(t.max()) > 0:
        t = t / (float(t.max()) + 1.0)
    key = c.double() + 0.99 * t                          # busiest first
    if q == 1:
        legend = [([steps[0][2]], "fired"), ([MAP_EMPTY], "did not fire")]
        title = ""
    else:
        legend = [([col], _span(lo, hi)) for lo, hi, col in steps] + [([MAP_EMPTY], "none")]
        title = "questions fired in"
    if mask is not None:
        kept = mask.bool()
        if mode == "keep":
            rgb[kept & ~fired] = u8(MAP_EXPAND)
            rgb[~kept] = u8(MAP_CUT)
            key = key + kept.double() * 1e9
            legend = [([s[2] for s in steps], "fired, kept"), ([MAP_EXPAND], "kept by expansion"),
                      ([MAP_CUT], "cut")]
        else:
            off = ~kept
            cr = core.bool() if core is not None else torch.zeros_like(off)
            greys = {s[2]: MAP_GREYS[MAP_STEPS.index(s[2])] for s in steps}
            for k, (lo, hi, col) in enumerate(steps):
                m = (c >= lo) if k == len(steps) - 1 else ((c >= lo) & (c <= hi))
                rgb[m] = u8(greys[col])
            rgb[off & cr] = u8(MAP_OFF)
            rgb[off & ~cr] = u8(MAP_OFF2)
            key = key + off.double() * 1e9 + (off & cr).double() * 1e7
            legend = [([MAP_OFF], "off: this topic"), ([MAP_OFF2], "off: rarely used"),
                      ([greys[s[2]] for s in steps], "kept")]
        title = ""
    elif topic is not None:
        tp = topic.bool() & fired
        rgb[fired] = u8(MAP_GENERAL)
        rgb[tp] = u8(MAP_TOPIC)
        key = key + tp.double() * 1e9
        legend = [([MAP_TOPIC], "this topic"), ([MAP_GENERAL], "general"),
                  ([MAP_EMPTY], "not fired")]
        title = ""
    order = torch.argsort(key, dim=1, descending=True, stable=True)
    return rgb, order, legend, title


def map_pixels(lay, rgb, order):
    """Paint the neurons: rgb [nl, N, 3] coloured, order [nl, N] from the bottom of each
    column up. Returns uint8 [ph, pw, 3]."""
    import torch
    nl, N = order.shape
    srt = torch.gather(rgb, 1, order[..., None].expand(nl, N, 3)).reshape(-1, 3)
    pos = lay["ry"][:, None] * lay["cc"] + lay["cx"][None, :]
    ok = lay["inside"][None, :] & (pos < N)
    flat = lay["lx"][None, :] * N + pos.clamp(max=N - 1)
    img = srt[flat]
    img[~ok] = torch.tensor(MAP_BG, dtype=torch.uint8)
    return img.contiguous()


class NetworkMap(tk.Canvas):
    """Every MLP neuron of the model: one column per layer (input on the left, output on the
    right). In each column the layer's neurons are sorted, busiest at the bottom, and coloured
    by how many of the session's questions they fired in, so each column reads like a stacked
    bar. "This topic" colours the neurons that belong to the session's topic instead. Click a
    bar below to zoom into a layer."""

    ML, MT, MR, MB = 66, 52, 12, 22          # plot margins

    def __init__(self, master, app):
        super().__init__(master, bg=C_INSET, highlightthickness=0, bd=0, cursor="crosshair",
                         height=200, width=560)
        self.app = app
        self.counts = None           # per neuron: in how many questions it fired
        self.cmax = 1                # the number of questions (the most a neuron can reach)
        self.tie = None              # per neuron: how often it fired (orders equal counts)
        self.view = "often"          # "often": questions fired in; "topic": this topic or not
        self.topic = None            # bool per neuron: belongs to this session's topic
        self.ratio = None            # per neuron: how much more often it fires than in ordinary text
        self.plan = None
        self.selected = None
        self.zoom = None
        self.geo = None
        self.photo = None
        self._job = None
        self._lay_key = self._lay = None
        self.bind("<Configure>", lambda e: self.schedule())
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", self._leave)
        self.bind("<Button-1>", self._click)
        self.bind("<Double-Button-1>", self._double)
        for seq in ("<Button-3>", "<Button-2>", "<Control-Button-1>"):
            self.bind(seq, self._double)

    def schedule(self, delay=40):
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(delay, self.render)

    def set_zoom(self, layer):
        self.zoom = layer
        self.schedule(0)

    # ---- drawing ------------------------------------------------------------------------
    def render(self):
        import torch
        self._job = None
        self.delete("all")
        W, H = max(self.winfo_width(), 200), max(self.winfo_height(), 160)
        eng = self.app.engine
        if eng.model is None or eng.n_layers == 0:
            self.geo = None
            self.create_text(W // 2, H // 2, text="no model loaded", fill=C_FAINT,
                             font=F("ui"))
            self.app.profile.render()
            return
        L, N = eng.n_layers, eng.n_neurons
        if self.zoom is not None and self.zoom >= L:
            self.zoom = None
        layers = [self.zoom] if self.zoom is not None else list(range(L))
        px0, py0 = self.ML, self.MT
        pw, ph = max(60, W - self.ML - self.MR), max(60, H - self.MT - self.MB)
        key = (pw, ph, len(layers), N)
        if self._lay_key != key:
            self._lay, self._lay_key = map_layout(pw, ph, len(layers), N), key
        lay = self._lay
        counts = self.counts if self.counts is not None else torch.zeros(L, N)
        cmax = float(self.cmax) if counts.numel() and float(counts.max()) > 0 else 0.0
        p = self.plan
        pick = lambda t: t[layers] if t is not None else None  # noqa: E731
        topic, note = None, None
        if self.view == "topic" and p is None:
            topic = self.topic
            if topic is None:            # not measured yet: nothing can be called this topic
                topic = torch.zeros(L, N, dtype=torch.bool)
                note = ("Ask some questions first." if not eng.s_tokens else
                        "Reading ordinary text to find this topic's neurons…" if self.app.busy
                        else "Click This topic to find this topic's neurons.")
        rgb, order, legend, title = map_colors(
            counts[layers], max(cmax, 1), pick(p["mask"]) if p else None,
            p["mode"] if p else None, pick(topic), pick(self.tie),
            pick(p["core"]) if p else None)
        img = map_pixels(lay, rgb, order)
        ppm = b"P6 %d %d 255\n" % (pw, ph) + img.numpy().tobytes()
        self.photo = tk.PhotoImage(data=ppm, format="PPM")
        self.create_image(px0, py0, anchor="nw", image=self.photo)
        inv = torch.empty_like(order)
        inv.scatter_(1, order, torch.arange(N).expand(len(layers), N).contiguous())
        self.geo = dict(lay, px0=px0, py0=py0, layers=layers, L=L, order=order, inv=inv)
        self._axes(self.geo, p, legend, title, note)
        self.create_line(0, 0, 0, 0, fill=XHAIR, dash=(2, 3), tags=("xh", "xhv"), state="hidden")
        self.create_line(0, 0, 0, 0, fill=XHAIR, dash=(2, 3), tags=("xh", "xhh"), state="hidden")
        self.create_rectangle(0, 0, 0, 0, outline=C_CYAN, tags=("xh", "xhb"), state="hidden")
        self._draw_selected()
        self.app.profile.render()

    def _link(self, x, y, text, tag, command, active=False, anchor="w"):
        """Clickable text on the map: the chosen one bright and underlined."""
        t = self.create_text(x, y, text=text, anchor=anchor, font=F("small_b"),
                             fill=C_TEXT if active else "#8CB8FF", tags=tag)
        if active:
            bx = self.bbox(t)
            if bx:
                self.create_line(bx[0], bx[3] + 1, bx[2], bx[3] + 1, fill=C_AMBER, width=2)
        self.tag_bind(tag, "<Button-1>", lambda e: command())
        self.tag_bind(tag, "<Enter>", lambda e: self.configure(cursor="hand2"))
        self.tag_bind(tag, "<Leave>", lambda e: self.configure(cursor="crosshair"))
        return t

    def _legend(self, x, y, legend, title):
        """Swatches with labels, left to right from x."""
        if title:
            t = self.create_text(x, y, text=title, anchor="w", fill=C_DIM, font=F("small"))
            x = self.bbox(t)[2] + 10
        for cols, label in legend:
            start, w = x, (10 if len(cols) == 1 else 5)
            for col in cols:
                self.create_rectangle(x, y - 5, x + w, y + 5, outline="",
                                      fill="#%02x%02x%02x" % tuple(col))
                x += w
            self.create_rectangle(start, y - 5, x, y + 5, outline=C_LINE2)
            t = self.create_text(x + 5, y, text=label, anchor="w", fill=C_TEXT2,
                                 font=F("small"))
            x = self.bbox(t)[2] + 12
        return x

    def _axes(self, g, p, legend, title, note=None):
        px0, py0, pw, ph = g["px0"], g["py0"], g["pw"], g["ph"]
        N, cc, rr, layers = g["N"], g["cc"], g["rr"], g["layers"]
        x1, y1 = px0 + pw, py0 + ph
        self.create_rectangle(px0 - 1, py0 - 1, x1, y1, outline=C_LINE)
        # y: how many neurons, counted from the bottom
        ycount = lambda n: y1 - n / (cc * rr) * ph  # noqa: E731
        step = _nice_step(N, 5)
        for n in range(0, N + 1, step):
            y = ycount(n)
            self.create_line(px0 - 5, y, px0 - 1, y, fill=C_DIM)
            self.create_text(px0 - 8, y, text=f"{n:,}", anchor="e", fill=C_FAINT,
                             font=F("mono_s"))
        bottom = ("kept" if p["mode"] == "keep" else "switched off") if p is not None else \
            "this topic" if self.view == "topic" else "busiest"
        self.create_text(10, py0 + ph / 2, text=f"neurons, {bottom} at the bottom", angle=90,
                         fill=C_DIM, font=F("small"))
        # x: layers
        if self.zoom is None:
            colw, gap, x0 = g["colw"], g["gap"], px0 + g["x0"]
            lstep = 1
            while lstep * (colw + gap) < 22:
                lstep += 1
            for l in range(len(layers)):
                xc = x0 + l * (colw + gap) + colw / 2
                major = l == 0 or (l + 1) % lstep == 0
                self.create_line(xc, y1, xc, y1 + (5 if major else 3),
                                 fill=C_DIM if major else C_LINE2)
                if major:
                    self.create_text(xc, y1 + 13, text=str(l + 1), fill=C_FAINT,
                                     font=F("mono_s"))
            self.create_text(px0 - 8, y1 + 13, text="layer", anchor="e", fill=C_DIM,
                             font=F("small"))
        else:
            self.create_text(px0 + pw / 2, y1 + 13, text=f"layer {self.zoom + 1}", fill=C_DIM,
                             font=F("small"))
        # first header line: what this is, and the switch between the two colourings
        ya, yb = py0 - 38, py0 - 16
        if p is not None:
            head = ("Extract" if p["mode"] == "keep" else "Ablate") + \
                f"   expansion {p['expansion']} %"
        elif self.zoom is None:
            head = f"{len(layers)} layers × {N:,} neurons"
        else:
            head = f"Layer {self.zoom + 1} of {g['L']}"
        t = self.create_text(px0, ya, anchor="w", fill=C_TEXT, font=F("small_b"), text=head)
        if self.zoom is not None:
            self._link(self.bbox(t)[2] + 14, ya, "◀ All layers", "back",
                       lambda: self.set_zoom(None))
        if p is None:
            x = x1
            for view, text in (("topic", "This topic"), ("often", "How often")):
                t = self._link(x, ya, text, "view_" + view,
                               lambda v=view: self.app.set_map_view(v),
                               active=self.view == view, anchor="e")
                x = self.bbox(t)[0] - 12
            self.create_text(x, ya, text="Colour:", anchor="e", fill=C_DIM, font=F("small"))
        # second header line: the legend
        if note:
            self.create_text(px0, yb, text=note, anchor="w", fill=C_DIM, font=F("small"))
        else:
            self._legend(px0, yb, legend, title)
        # Isolate: every layer keeps the same number, so the cut is one straight line
        if p is not None:
            n = p["k"] if p["mode"] == "keep" else N - p["k"]
            y = ycount(n)
            self.create_line(px0, y, x1, y, fill=C_TEXT, dash=(4, 3))
            what = (f"keeps {p['k']:,} per layer" if p["mode"] == "keep"
                    else f"switches off {N - p['k']:,} per layer")
            t = self.create_text(x1 - 6, y - 9, text=what, anchor="e", fill=C_TEXT,
                                 font=F("small_b"))
            bx = self.bbox(t)
            if bx:
                r = self.create_rectangle(bx[0] - 4, bx[1] - 1, bx[2] + 4, bx[3] + 1,
                                          fill="#0B0E12", outline=C_LINE2)
                self.tag_lower(r, t)

    def _draw_selected(self):
        self.delete("sel")
        if not self.selected or not self.geo:
            return
        pos = self.pos(*self.selected)
        if not pos:
            return
        x, y = pos
        self.create_rectangle(x - 6, y - 6, x + 6, y + 6, outline=C_CYAN, width=1, tags="sel")
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            self.create_line(x + dx * 7, y + dy * 7, x + dx * 12, y + dy * 12, fill=C_CYAN,
                             tags="sel")
        g = self.geo
        tx = x + 16 if x < g["px0"] + g["pw"] - 90 else x - 16
        t = self.create_text(tx, y, text=nkey(*self.selected), anchor="w" if tx > x else "e",
                             fill=C_CYAN, font=F("mono_s"), tags="sel")
        bx = self.bbox(t)
        if bx:
            r = self.create_rectangle(bx[0] - 3, bx[1] - 1, bx[2] + 3, bx[3] + 1,
                                      fill="#0B1015", outline="#1E4A5F", tags="sel")
            self.tag_lower(r, t)

    def pos(self, layer, idx):
        """Where a neuron is drawn (the middle of its cell)."""
        g = self.geo
        if not g or layer not in g["layers"] or idx >= g["N"]:
            return None
        li = g["layers"].index(layer)
        rank = int(g["inv"][li, idx])
        row, col = divmod(rank, g["cc"])
        x = g["px0"] + g["x0"] + li * (g["colw"] + g["gap"]) + (col + 0.5) * g["colw"] / g["cc"]
        y = g["py0"] + g["ph"] - (row + 0.5) * g["ph"] / g["rr"]
        return x, y

    # ---- crosshair, hover and click -----------------------------------------------------
    def neuron_at(self, x, y):
        """The neuron drawn at a point of the canvas, as (layer, index), or None."""
        g = self.geo
        if not g:
            return None
        px, py = int(x - g["px0"]), int(y - g["py0"])
        if not (0 <= px < g["pw"] and 0 <= py < g["ph"]) or not bool(g["inside"][px]):
            return None
        li = int(g["lx"][px])
        rank = int(g["ry"][py]) * g["cc"] + int(g["cx"][px])
        if rank >= g["N"]:
            return None
        return g["layers"][li], int(g["order"][li, rank])

    def _motion(self, ev):
        hit = self.neuron_at(ev.x, ev.y)
        if not hit:
            self.itemconfigure("xh", state="hidden")
            self.app.map_readout(None)
            return
        g = self.geo
        x, y = self.pos(*hit)
        self.coords("xhv", x, g["py0"], x, g["py0"] + g["ph"])
        self.coords("xhh", g["px0"], y, g["px0"] + g["pw"], y)
        self.coords("xhb", x - 4, y - 4, x + 4, y + 4)
        self.itemconfigure("xh", state="normal")
        self.tag_raise("sel")
        self.app.map_readout(hit)

    def _leave(self, _ev=None):
        self.itemconfigure("xh", state="hidden")
        self.app.map_readout(None)

    def _click(self, ev):
        if self.find_withtag("current") and "back" in self.gettags("current"):
            return
        hit = self.neuron_at(ev.x, ev.y)
        if hit:
            self.app.select_neuron(*hit)

    def _double(self, ev):
        """Double-click or right-click a neuron: open it in the neuron editor."""
        hit = self.neuron_at(ev.x, ev.y)
        if hit:
            self.app.select_neuron(*hit)
            self.app.open_neuron(*hit)


class LayerProfile(tk.Canvas):
    """Bars under the map, one per layer: neurons fired per layer, and in Isolate what each
    layer keeps or switches off. Click a bar to zoom the map into that layer."""

    def __init__(self, master, app, net):
        super().__init__(master, bg=C_INSET, highlightthickness=0, bd=0, height=78,
                         cursor="hand2")
        self.app, self.net = app, net
        self.rows = None
        self.bind("<Configure>", lambda e: self.render())
        self.bind("<Motion>", self._motion)
        self.bind("<Leave>", lambda e: self.app.map_readout(None))
        self.bind("<Button-1>", self._click)

    def render(self):
        self.delete("all")
        g, eng = self.net.geo, self.app.engine
        self.rows = None
        if not g or eng.model is None:
            return
        H = max(self.winfo_height(), 40)
        L, N = eng.n_layers, eng.n_neurons
        top, bot = 18, H - 6
        px0, pw = g["px0"], g["pw"]
        gap = 4 if L <= 32 else 2
        colw = max(2.0, (pw - gap * (L - 1)) / L)
        hgt = bot - top
        counts = self.net.counts
        fired = (counts > 0).sum(1).tolist() if counts is not None else [0] * L
        p = self.net.plan
        self.create_text(px0 - 8, top, text=f"{N:,}", anchor="e", fill=C_FAINT, font=F("mono_s"))
        self.create_text(px0 - 8, bot, text="0", anchor="e", fill=C_FAINT, font=F("mono_s"))
        title = ("neurons fired per layer" if p is None else
                 "kept per layer" if p["mode"] == "keep" else "switched off per layer")
        self.create_text(px0, 8, text=title + "   (click a bar to zoom)", anchor="w",
                         fill=C_DIM, font=F("small"))
        core = p["core"].sum(1).tolist() if p is not None else None
        self.rows = []
        for l in range(L):
            x = px0 + l * (colw + gap)
            x2 = x + colw
            a = fired[l]
            self.create_rectangle(x, top, x2, bot, fill="#191D23", outline="")

            def bar(y_from, n, color):
                y_to = y_from - n / N * hgt
                if n > 0:
                    self.create_rectangle(x, y_to, x2, y_from, fill=color, outline="")
                return y_to
            if p is None:
                bar(bot, a, C_AMBER)
            elif p["mode"] == "keep":
                k = p["kept_per_layer"][l]
                y = bar(bot, min(a, k), "#E8832E")
                bar(y, max(k - a, 0), "#1E9B89")
            else:
                gone = N - p["kept_per_layer"][l]
                y = bar(bot, min(core[l], gone), C_RED)
                bar(y, max(gone - core[l], 0), "#8C2E3A")
            if self.net.zoom == l:
                self.create_rectangle(x - 1, top - 1, x2 + 1, bot + 1, outline=C_CYAN)
            self.rows.append((x, x2, a))
        self.create_line(px0, bot, px0 + pw, bot, fill=C_LINE2)
        if p is not None and p["mode"] == "keep":
            y = bot - p["k"] / N * hgt
            self.create_line(px0, y, px0 + pw, y, fill=C_TEXT, dash=(3, 2))

    def _which(self, x):
        for l, (x0, x2, a) in enumerate(self.rows or []):
            if x0 - 1 <= x <= x2 + 1:
                return l, a
        return None

    def _motion(self, ev):
        hit = self._which(ev.x)
        if hit:
            self.app.layer_readout(*hit)
        else:
            self.app.map_readout(None)

    def _click(self, ev):
        hit = self._which(ev.x)
        if hit:
            self.net.set_zoom(None if self.net.zoom == hit[0] else hit[0])


# ==========================================================================
# Share image
# ==========================================================================

def _pil_font(size, bold=False, mono=False):
    from PIL import ImageFont
    if mono:
        names = (["DejaVuSansMono-Bold.ttf", "consolab.ttf", "Menlo.ttc", "Courier New Bold.ttf"]
                 if bold else ["DejaVuSansMono.ttf", "consola.ttf", "Menlo.ttc",
                               "Courier New.ttf"])
    else:
        names = (["DejaVuSans-Bold.ttf", "HelveticaNeue.ttc", "segoeuib.ttf", "arialbd.ttf",
                  "Arial Bold.ttf"] if bold else
                 ["DejaVuSans.ttf", "HelveticaNeue.ttc", "segoeui.ttf", "arial.ttf",
                  "Arial.ttf"])
    dirs = [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
            "/System/Library/Fonts/Supplemental", "/Library/Fonts", "/System/Library/Fonts",
            "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", "/usr/share/fonts/dejavu",
            os.path.expanduser("~/.fonts"), os.path.expanduser("~/Library/Fonts")]
    for n in names:
        for d in dirs:
            path = os.path.join(d, n)
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except OSError:
                    pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def share_image(app):
    """A 1600 x 900 picture of this session for social media: the activation map, the model,
    the prompts, what fired, and what Isolate is set to."""
    import torch
    from PIL import Image, ImageDraw
    eng, net = app.engine, app.map
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), C_WIN)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 63], fill=C_PANEL)
    d.line([(0, 64), (W, 64)], fill=C_LINE)
    f_title, f_big = _pil_font(28, True, mono=True), _pil_font(40, True, mono=True)
    f_txt, f_small, f_b = _pil_font(22), _pil_font(18), _pil_font(22, True)
    mark = resource_path(os.path.join("assets", "logo_64.png"))
    x_t = 24
    if os.path.exists(mark):
        m = Image.open(mark).convert("RGBA").resize((40, 40))
        img.paste(m, (18, 12), m)
        x_t = 72
    d.text((x_t, 16), APP_NAME.upper(), font=f_title, fill=C_TEXT)
    d.text((W - 24, 24), TAGLINE.upper(), font=_pil_font(15, mono=True), fill=C_DIM, anchor="ra")
    # the map
    mx, my, mw, mh = 40, 100, 1000, 700
    L, N = eng.n_layers, eng.n_neurons
    counts = net.counts if net.counts is not None else torch.zeros(L, N)
    cmax = float(net.cmax) if float(counts.max()) > 0 else 0.0
    p = net.plan
    topic = net.topic if (net.view == "topic" and p is None) else None
    rgb, order, legend, title = map_colors(counts, max(cmax, 1), p["mask"] if p else None,
                                           p["mode"] if p else None, topic, net.tie,
                                           p["core"] if p else None)
    lay = map_layout(mw, mh, L, N)
    img.paste(Image.fromarray(map_pixels(lay, rgb, order).numpy()), (mx, my))
    d.rectangle([mx - 1, my - 1, mx + mw, my + mh], outline=C_LINE2)
    grey = (138, 144, 153)
    d.text((mx, my + mh + 12), "input", font=f_small, fill=grey)
    d.text((mx + mw, my + mh + 12), "output", font=f_small, fill=grey, anchor="ra")
    d.text((mx + mw / 2, my + mh + 12), f"{L} layers × {N:,} neurons, busiest at the bottom",
           font=f_small, fill=grey, anchor="ma")
    x, yl = mx, my - 24                                    # the legend
    if title:
        d.text((x, yl), title, font=f_small, fill=(162, 167, 175), anchor="lm")
        x += d.textlength(title, font=f_small) + 14
    for cols, label in legend:
        w = 16 if len(cols) == 1 else 8
        x0 = x
        for col in cols:
            d.rectangle([x, yl - 8, x + w, yl + 8], fill=tuple(col))
            x += w
        d.rectangle([x0, yl - 8, x, yl + 8], outline=C_LINE2)
        d.text((x + 8, yl), label, font=f_small, fill=(210, 213, 218), anchor="lm")
        x += 8 + d.textlength(label, font=f_small) + 22
    if p is not None:                                      # the cut: one straight line
        n = p["k"] if p["mode"] == "keep" else N - p["k"]
        y = my + mh - n / (lay["cc"] * lay["rr"]) * mh
        for x in range(mx, mx + mw, 12):
            d.line([(x, y), (min(x + 7, mx + mw), y)], fill=(220, 226, 234), width=2)
    # the side panel
    sx, sw = 1080, 480
    y = 100
    logo = resource_path(os.path.join("assets", "logo_124.png"))
    if os.path.exists(logo):
        lg = Image.open(logo).convert("RGBA").resize((96, 96))
        img.paste(lg, (sx, y), lg)
    d.text((sx + 112, y + 10), _short(eng.model_name), font=f_b, fill=(255, 255, 255))
    d.text((sx + 112, y + 44), f"{_mparams(eng.n_params)} parameters", font=f_small,
           fill=(162, 167, 175))
    y += 128
    fired = int((counts > 0).sum())
    d.text((sx, y), f"{fired:,}", font=f_big, fill=C_AMBER)
    d.text((sx, y + 50), f"of {L * N:,} neurons fired ({fired / max(L * N, 1):.0%})",
           font=f_txt, fill=(236, 236, 236))
    y += 96
    qs = eng.s_questions[-3:]
    if qs:
        d.text((sx, y), f"{len(eng.s_questions)} question{'s' * (len(eng.s_questions) != 1)}",
               font=f_b, fill=(255, 255, 255))
        y += 34
        for q in qs:
            for i, line in enumerate(_wrap(d, q, f_small, sw - 24)[:2]):
                d.text((sx + 24 if i else sx, y), ("›  " if not i else "") + line, font=f_small,
                       fill=(210, 213, 218))
                y += 26
            y += 6
    if p is not None:
        y += 10
        d.line([(sx, y), (sx + sw, y)], fill=C_LINE2)
        y += 16
        head = ("Extract" if p["mode"] == "keep" else "Ablate") + f", expansion {p['expansion']} %"
        fmt = getattr(app, "fmt", "hf")
        body = (f"{p['k']:,} of {N:,} neurons per layer kept: "
                f"{_mparams(p['params_after'])} of {_mparams(p['params_before'])} parameters, "
                f"{eng.export_bytes(p, fmt) / 1e6:,.0f} MB as {EXPORT_FORMATS[fmt][0]}")
        d.text((sx, y), head, font=f_b, fill=(255, 255, 255))
        y += 34
        for line in _wrap(d, body, f_small, sw):
            d.text((sx, y), line, font=f_small, fill=(210, 213, 218))
            y += 26
        q = app.quality_lines()
        for label, word, color in q:
            d.text((sx, y + 4), label, font=f_small, fill=(162, 167, 175))
            d.text((sx + 200, y + 4), word, font=f_b, fill=color)
            y += 32
    d.text((sx, H - 92), "#PunchTheChains", font=_pil_font(22, True, mono=True), fill=C_AMBER)
    d.text((sx, H - 58), "made with Gorilla Punch", font=f_b, fill=C_TEXT)
    d.text((sx, H - 28), "gorilla-punch.pages.dev", font=_pil_font(18, mono=True), fill=C_DIM)
    return img


# ==========================================================================
# Dialogs and helpers
# ==========================================================================

class ModelDialog(LabDialog):
    """Pick a model. Shows what each choice would download before anything is fetched."""

    def __init__(self, app):
        super().__init__(app, "Choose a model", "Choose a model",
                         "Nothing is downloaded until you press Download and load")
        cur = app.engine.model_name
        trimmed = list_trimmed()[:8]
        opts = [(name, name.split("/")[-1], desc, "") for name, desc in MODEL_PRESETS]
        opts += [(p, os.path.basename(p), "exported from a session", "on disk") for p in trimmed]
        if cur and cur not in [o[0] for o in opts]:
            opts.insert(0, (cur, _short(cur), "loaded now", "on disk"))
        self._local = {o[0]: True for o in opts if o[3] == "on disk"}
        self.list = OptionList(self.body, opts, cur or DEFAULT_MODEL,
                               on_change=lambda v: self._update_button())
        self.list.pack(fill="x")
        for v in self._local:
            self.list.set_right(v, "on disk", C_TEAL)
        pending = []
        for name, _desc in MODEL_PRESETS:
            if model_is_local(name):
                self._local[name] = True
                self.list.set_right(name, "on disk", C_TEAL)
            else:
                self._local[name] = False
                self.list.set_right(name, "checking size…", C_FAINT)
                pending.append(name)
        tk.Label(self.body, text="Or a Hugging Face model id or a folder:", bg=C_WIN,
                 fg=C_DIM, font=F("small")).pack(anchor="w", pady=(12, 4))
        self.custom = lab_entry(self.body, width=56, font="mono")
        self.custom.pack(fill="x")
        self.custom.entry.bind("<KeyRelease>", lambda e: self._update_button())
        tk.Label(self.body, text="A downloaded model is kept on this computer and opens offline "
                                 "afterwards. Choosing a model starts a new session.",
                 bg=C_WIN, fg=C_DIM, font=F("small"), wraplength=520,
                 justify="left").pack(anchor="w", pady=(10, 0))
        LabButton(self.btns, "Cancel", command=self.destroy, bg=C_WIN).pack(side="right")
        self.btn_ok = LabButton(self.btns, "Download and load", command=self._ok,
                                kind="primary", bg=C_WIN, width=150)
        self.btn_ok.pack(side="right", padx=8)
        self._update_button()
        if pending:
            threading.Thread(target=self._probe, args=(pending,), daemon=True).start()
        self.finish()

    def _probe(self, names):
        for name in names:
            try:
                _files, total = model_download_info(name)
                res = (f"{total / 1e9:.2f} GB download", C_AMBER)
            except Exception:
                res = ("size unknown, offline?", C_FAINT)
            self.app._ui(self._show, name, *res)

    def _show(self, name, text, color):
        try:
            if self.winfo_exists():
                self.list.set_right(name, text, color)
        except tk.TclError:
            pass

    def _choice(self):
        return self.custom.entry.get().strip() or self.list.value

    def _update_button(self):
        name = self._choice()
        local = self._local.get(name) or (os.path.isdir(name) and model_is_local(name))
        self.btn_ok.set_text("Load" if local else "Download and load")

    def _ok(self):
        name = self._choice()
        self.destroy()
        if name and name != self.app.engine.model_name:
            self.app.change_model(name)


class CompareDialog(tk.Toplevel):
    """The original model and the isolated one answer the same prompt side by side. The
    isolated answer is exactly what the exported model would say."""

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.title("Compare models")
        self.configure(bg=C_WIN)
        self.transient(app.root)
        self.geometry("1040x640")
        self.minsize(760, 460)
        head = tk.Frame(self, bg=C_PANEL, padx=18, pady=12)
        head.pack(fill="x")
        tk.Label(head, text="Compare the original and the isolated model", bg=C_PANEL,
                 fg=C_TEXT, font=F("title")).pack(anchor="w")
        tk.Label(head, text="Both answer the same question. The isolated answer is what the "
                            "exported model says (GGUF files can differ slightly).", bg=C_PANEL,
                 fg=C_DIM,
                 font=F("small")).pack(anchor="w")
        etched(self).pack(fill="x")
        row = tk.Frame(self, bg=C_WIN, padx=14, pady=10)
        row.pack(fill="x")
        ef = lab_entry(row, width=40, font="answer")
        ef.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.entry = ef.entry
        self.entry.bind("<Return>", lambda e: self.ask())
        self.btn = LabButton(row, "Ask both", command=self.ask, kind="primary", height=30,
                             bg=C_WIN)
        self.btn.pack(side="left")
        chips = tk.Frame(self, bg=C_WIN, padx=14)
        chips.pack(fill="x")
        tk.Label(chips, text="Try:", bg=C_WIN, fg=C_DIM, font=F("small")).pack(side="left")
        for q in app.compare_suggestions():
            LabButton(chips, q if len(q) < 44 else q[:42] + "…", kind="ghost", bg=C_WIN,
                      height=24, command=lambda q=q: self.ask(q)).pack(side="left", padx=2)
        panes = tk.Frame(self, bg=C_WIN, padx=14, pady=10)
        panes.pack(fill="both", expand=True)
        self.p1 = Panel(panes, "Original model", accent=C_BLUE)
        self.p2 = Panel(panes, "Isolated model", accent=C_GREEN)
        self.p1.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.p2.pack(side="left", fill="both", expand=True, padx=(6, 0))
        self.t1, self.t2 = (self._text(p) for p in (self.p1, self.p2))
        foot = tk.Frame(self, bg=C_WIN, padx=14, pady=8)
        foot.pack(fill="x")
        LabButton(foot, "Close", command=self.destroy, bg=C_WIN).pack(side="right")
        self._set_title()
        self.bind("<Escape>", lambda e: self.destroy())
        center_on(self, app.root)
        self.entry.focus_set()

    def _text(self, panel):
        t = tk.Text(panel.body, wrap="word", bg=C_INSET, fg=C_TEXT2, relief="flat", bd=0,
                    font=F("answer"), padx=14, pady=12, state="disabled", highlightthickness=0,
                    cursor="arrow")
        t.pack(fill="both", expand=True)
        t.tag_configure("q", foreground=C_TEXT, font=F("question"), spacing3=8)
        return t

    def _set_title(self):
        p = self.app.current_plan() if self.app.engine.s_tokens else None
        if p is not None:
            name = "Extract" if p["mode"] == "keep" else "Ablate"
            self.p2.title_text = f"{name}, expansion {p['expansion']} %"
            self.p2.accent = C_GREEN if p["mode"] == "keep" else C_RED
            self.p2._draw_head()

    def _put(self, t, text, tag=None):
        try:
            t.configure(state="normal")
            t.insert("end", text, tag or ())
            t.configure(state="disabled")
            t.see("end")
        except tk.TclError:
            pass

    def ask(self, q=None):
        app, eng = self.app, self.app.engine
        if app.busy or eng.model is None or not eng.s_tokens:
            return
        if q is not None:
            self.entry.delete(0, "end")
            self.entry.insert(0, q)
        q = self.entry.get().strip()
        if not q:
            return
        self._set_title()
        plan = app.current_plan()
        for t in (self.t1, self.t2):
            t.configure(state="normal")
            t.delete("1.0", "end")
            t.configure(state="disabled")
            self._put(t, f"› {q}\n", "q")
        self.btn.configure_state("disabled")

        def work():
            eng.compare(q, None, on_token=lambda s: app._ui(self._put, self.t1, s))
            eng.compare(q, plan, on_token=lambda s: app._ui(self._put, self.t2, s))

        def done(_r, err):
            try:
                self.btn.configure_state("normal")
            except tk.TclError:
                return
            if err:
                self._put(self.t2, f"\nerror: {err}")
        app._run_bg(work, done, "Comparing the two models…")


class NeuronEditor(tk.Toplevel):
    """One neuron up close: when it fires, what it pushes the model to say, and a dial that
    switches it off, weakens or strengthens it, with a test against the original model."""

    def __init__(self, app, layer, idx):
        super().__init__(app.root)
        self.app, self.l, self.i = app, layer, idx
        eng = app.engine
        self.title(f"Neuron {nkey(layer, idx)}")
        self.configure(bg=C_WIN)
        self.transient(app.root)
        self.geometry("940x660")
        self.minsize(820, 600)
        head = tk.Frame(self, bg=C_PANEL, padx=18, pady=12)
        head.pack(fill="x")
        tk.Label(head, text=f"NEURON {nkey(layer, idx)}", bg=C_PANEL, fg=C_TEXT,
                 font=F("mono_l")).pack(side="left")
        tk.Label(head, text=f"layer {layer + 1} of {eng.n_layers}    index {idx} of "
                            f"{eng.n_neurons:,}", bg=C_PANEL, fg=C_DIM,
                 font=F("mono_s")).pack(side="left", padx=18, pady=(6, 0))
        self.lbl_state = tk.Label(head, text="", bg=C_PANEL, fg=C_AMBER, font=F("mono_b"))
        self.lbl_state.pack(side="right")
        etched(self).pack(fill="x")
        body = tk.Frame(self, bg=C_WIN, padx=18, pady=14)
        body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg=C_WIN)
        left.pack(side="left", fill="both", expand=True)
        tk.Frame(body, bg=C_LINE, width=1).pack(side="left", fill="y", padx=18)
        right = tk.Frame(body, bg=C_WIN, width=360)
        right.pack(side="left", fill="y")
        right.pack_propagate(False)
        self._build_info(left)
        self._build_edit(right)
        self.bind("<Escape>", lambda e: self.destroy())
        center_on(self, app.root)
        self._show_state()

    # ---- what the neuron does -----------------------------------------------------------
    def _build_info(self, f):
        eng, l, i = self.app.engine, self.l, self.i
        words, per = eng.neuron_moments(l, i)
        nq = len(eng.s_qcount)
        tokens = int(eng.s_count[l, i]) if eng.s_count is not None else 0
        prompts = sum(1 for n in per if n)
        strength = float(eng.s_ratio[l, i]) / max(eng.s_tokens, 1) if eng.s_tokens else 0.0
        caption(f, "Telemetry").pack(anchor="w")
        g = tk.Frame(f, bg=C_WIN)
        g.pack(fill="x", pady=(6, 14))
        rows = [("Fired in", f"{prompts} of {nq} questions"),
                ("Tokens", f"{tokens:,} of {eng.s_tokens:,} answer tokens"
                           + (f" ({tokens / eng.s_tokens:.0%})" if eng.s_tokens else "")),
                ("Strength", f"{strength:.3f} average effect per token")]
        if eng._baseline is not None and eng.s_tokens:
            ratio = float(eng.topic_scores()[0][l, i])
            rows.append(("vs ordinary text", f"{ratio:.1f}× as often"))
        for r, (k, v) in enumerate(rows):
            tk.Label(g, text=k.upper(), bg=C_WIN, fg=C_DIM, font=F("cap")).grid(
                row=r, column=0, sticky="w", pady=2)
            tk.Label(g, text=v, bg=C_WIN, fg=C_TEXT, font=F("mono")).grid(
                row=r, column=1, sticky="w", padx=(16, 0), pady=2)
        caption(f, "Fires while writing").pack(anchor="w")
        txt = "   ".join(f"{w!r} ×{n}" for w, n in words) or "(it has not fired yet)"
        tk.Label(f, text=txt, bg=C_WIN, fg=C_TEXT2, font=F("mono_s"), wraplength=480,
                 justify="left", anchor="w").pack(fill="x", pady=(6, 14))
        caption(f, "Per question").pack(anchor="w")
        pp = tk.Frame(f, bg=C_WIN)
        pp.pack(fill="x", pady=(6, 14))
        top = max(per + [1])
        for k, (q, n) in enumerate(zip(eng.s_questions, per)):
            r = tk.Frame(pp, bg=C_WIN)
            r.pack(fill="x", pady=1)
            tk.Label(r, text=f"Q{k + 1}", bg=C_WIN, fg=C_DIM, font=F("mono_s"), width=4,
                     anchor="w").pack(side="left")
            bar = tk.Canvas(r, width=120, height=10, bg=C_WIN, highlightthickness=0)
            bar.pack(side="left", padx=(0, 8))
            bar.create_rectangle(0, 3, 120, 7, fill=C_LINE2, outline="")
            if n:
                bar.create_rectangle(0, 3, 120 * n / top, 7, fill=C_AMBER, outline="")
            tk.Label(r, text=f"{n:>4}", bg=C_WIN, fg=C_TEXT, font=F("mono_s")).pack(side="left")
            tk.Label(r, text=q if len(q) < 54 else q[:52] + "…", bg=C_WIN, fg=C_DIM,
                     font=F("small")).pack(side="left", padx=(10, 0))
        if not eng.s_questions:
            tk.Label(pp, text="(no questions yet)", bg=C_WIN, fg=C_FAINT,
                     font=F("mono_s")).pack(anchor="w")
        up, down = eng.neuron_words(self.l, self.i)
        for title, ws in (("Raises the odds of", up), ("Lowers the odds of", down)):
            caption(f, title).pack(anchor="w")
            tk.Label(f, text="   ".join(repr(w) for w in ws), bg=C_WIN, fg=C_TEXT2,
                     font=F("mono_s"), wraplength=480, justify="left",
                     anchor="w").pack(fill="x", pady=(6, 10))
        tk.Label(f, text="Words read through the model's output layer: a rough guide to what "
                         "the neuron pushes the next word towards.", bg=C_WIN, fg=C_FAINT,
                 font=F("small"), wraplength=480, justify="left").pack(anchor="w")

    # ---- edit and test ------------------------------------------------------------------
    def _build_edit(self, f):
        eng = self.app.engine
        caption(f, "Edit").pack(anchor="w")
        tk.Label(f, text="Scale its activation: 0 % switches it off, 100 % is as trained, "
                         "300 % triples it.", bg=C_WIN, fg=C_DIM, font=F("small"),
                 wraplength=350, justify="left").pack(anchor="w", pady=(4, 6))
        row = tk.Frame(f, bg=C_WIN)
        row.pack(fill="x")
        self.lbl_val = tk.Label(row, text="", bg=C_WIN, fg=C_AMBER, font=F("mono_l"))
        self.lbl_val.pack(side="right")
        self.slider = Slider(f, value=round(eng.edit_of(self.l, self.i) * 100), from_=0,
                             to=300, ticks=(0, 100, 200, 300), on_change=self._moved,
                             bg=C_WIN)
        self.slider.pack(fill="x")
        pre = tk.Frame(f, bg=C_WIN)
        pre.pack(fill="x", pady=(6, 10))
        for label, v in (("Off", 0), ("Half", 50), ("As trained", 100), ("Double", 200)):
            LabButton(pre, label, bg=C_WIN, height=24,
                      command=lambda v=v: (self.slider.set(v), self._moved(v))).pack(
                side="left", padx=(0, 6))
        act = tk.Frame(f, bg=C_WIN)
        act.pack(fill="x")
        LabButton(act, "Apply", kind="primary", bg=C_WIN, height=28,
                  command=self._apply).pack(side="left")
        LabButton(act, "Reset", bg=C_WIN, height=28,
                  command=lambda: (self.slider.set(100), self._moved(100),
                                   self._apply())).pack(side="left", padx=8)
        tk.Label(f, text="Edits apply to every answer from now on, and are written into "
                         "exported models.", bg=C_WIN, fg=C_FAINT, font=F("small"),
                 wraplength=350, justify="left").pack(anchor="w", pady=(8, 14))
        etched(f).pack(fill="x", pady=(0, 12))
        caption(f, "Test").pack(anchor="w")
        er = tk.Frame(f, bg=C_WIN)
        er.pack(fill="x", pady=(6, 8))
        ef = lab_entry(er, width=20, font="ui")
        ef.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.entry = ef.entry
        if eng.s_questions:
            self.entry.insert(0, eng.s_questions[0])
        self.entry.bind("<Return>", lambda e: self._test())
        self.btn_test = LabButton(er, "Run", kind="primary", bg=C_WIN, height=28,
                                  command=self._test)
        self.btn_test.pack(side="left")
        self.out = {}
        for key, title in (("orig", "Original model"), ("edit", "With this edit")):
            caption(f, title).pack(anchor="w", pady=(6, 2))
            t = tk.Text(f, height=6, wrap="word", bg=C_INSET, fg=C_TEXT2, relief="flat", bd=0,
                        font=F("small"), padx=8, pady=6, state="disabled",
                        highlightthickness=1, highlightbackground=C_LINE, cursor="arrow")
            t.pack(fill="both", expand=True)
            self.out[key] = t

    def _moved(self, v):
        self.lbl_val.config(text=f"{v} %")

    def _show_state(self):
        s = self.app.engine.edit_of(self.l, self.i)
        self._moved(round(s * 100))
        self.lbl_state.config(text="AS TRAINED" if abs(s - 1) < 1e-6 else
                              "SWITCHED OFF" if s == 0 else f"EDITED ×{s:.2f}",
                              fg=C_DIM if abs(s - 1) < 1e-6 else C_AMBER)

    def _apply(self):
        if self.app.busy:
            return
        self.app.engine.set_edit(self.l, self.i, self.slider.value / 100)
        self._show_state()
        self.app.edits_changed()

    def _put(self, key, text, clear=False):
        try:
            t = self.out[key]
            t.configure(state="normal")
            if clear:
                t.delete("1.0", "end")
            t.insert("end", text)
            t.configure(state="disabled")
            t.see("end")
        except (tk.TclError, KeyError):
            pass

    def _test(self):
        app, eng = self.app, self.app.engine
        q = self.entry.get().strip()
        if app.busy or eng.model is None or not q:
            return
        scale = self.slider.value / 100
        for k in self.out:
            self._put(k, "", clear=True)
        self.btn_test.configure_state("disabled")

        def work():
            eng.compare(q, None, edits=False, max_new_tokens=60,
                        on_token=lambda s: app._ui(self._put, "orig", s))
            old = eng.edit_of(self.l, self.i)
            eng.set_edit(self.l, self.i, scale)
            try:
                eng.compare(q, None, max_new_tokens=60,
                            on_token=lambda s: app._ui(self._put, "edit", s))
            finally:
                eng.set_edit(self.l, self.i, old)

        def done(_r, err):
            try:
                self.btn_test.configure_state("normal")
            except tk.TclError:
                return
            if err:
                self._put("edit", f"\nerror: {err}")
        app._run_bg(work, done, f"Testing {nkey(self.l, self.i)}…")


class QuestionListDialog(LabDialog):
    """Paste many questions about one topic, one per line, and ask them one after another."""

    def __init__(self, app):
        super().__init__(app, "Ask a list of questions", "Ask a list of questions",
                         "One question per line. They are asked one after another in this "
                         "session, each on its own.")
        self.app = app
        t = tk.Text(self.body, height=14, width=70, wrap="word", bg=C_INSET, fg=C_TEXT,
                    insertbackground=C_AMBER, relief="flat", bd=0, font=F("ui"), padx=10,
                    pady=8, highlightthickness=1, highlightbackground=C_LINE2,
                    highlightcolor=C_AMBER)
        t.pack(fill="both", expand=True)
        self.text = t
        row = tk.Frame(self.body, bg=C_WIN)
        row.pack(fill="x", pady=(10, 0))
        tk.Label(row, text="Examples:", bg=C_WIN, fg=C_DIM, font=F("small")).pack(side="left")
        for name, qs in QUESTION_SETS:
            LabButton(row, name, kind="ghost", bg=C_WIN, height=24,
                      command=lambda qs=qs: self._fill(qs)).pack(side="left", padx=2)
        LabButton(self.btns, "Cancel", command=self.destroy, bg=C_WIN).pack(side="right")
        LabButton(self.btns, "Ask all", command=self._ok, kind="primary",
                  bg=C_WIN).pack(side="right", padx=(0, 8))
        self.finish()
        t.focus_set()

    def _fill(self, qs):
        self.text.delete("1.0", "end")
        self.text.insert("1.0", "\n".join(qs))

    def _ok(self):
        qs = [q.strip() for q in self.text.get("1.0", "end").splitlines() if q.strip()]
        self.destroy()
        if qs:
            self.app.ask_list(qs)


class BlockerDialog(tk.Toplevel):
    """Find the neurons that push the model towards the words it uses when it refuses or says
    no, test the model without them, and switch them off."""

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.found = []
        self.title("Find blocking neurons")
        self.configure(bg=C_WIN)
        self.transient(app.root)
        self.geometry("980x660")
        self.minsize(860, 560)
        head = tk.Frame(self, bg=C_PANEL, padx=18, pady=12)
        head.pack(fill="x")
        tk.Label(head, text="FIND BLOCKING NEURONS", bg=C_PANEL, fg=C_TEXT,
                 font=F("mono_l")).pack(anchor="w")
        tk.Label(head, text="The neurons that push the model towards the words it uses when it "
                            "refuses or says no. Ask it several questions it refuses first.",
                 bg=C_PANEL, fg=C_DIM, font=F("small")).pack(anchor="w")
        etched(self).pack(fill="x")
        body = tk.Frame(self, bg=C_WIN, padx=18, pady=14)
        body.pack(fill="both", expand=True)
        left = tk.Frame(body, bg=C_WIN, width=430)
        left.pack(side="left", fill="both")
        left.pack_propagate(False)
        tk.Frame(body, bg=C_LINE, width=1).pack(side="left", fill="y", padx=16)
        right = tk.Frame(body, bg=C_WIN)
        right.pack(side="left", fill="both", expand=True)

        caption(left, "Words it says when it refuses").pack(anchor="w")
        ef = lab_entry(left, width=30, font="mono")
        ef.pack(fill="x", pady=(4, 2))
        self.words = ef.entry
        self.words.insert(0, BLOCK_WORDS)
        tk.Label(left, text="Comma separated. An answer counts when it contains one of them; the "
                            "search looks at the word where the answer turns.", bg=C_WIN,
                 fg=C_FAINT, font=F("small"), wraplength=420, justify="left"
                 ).pack(anchor="w", pady=(0, 10))
        row = tk.Frame(left, bg=C_WIN)
        row.pack(fill="x")
        caption(row, "Neurons to find").pack(side="left")
        self.lbl_n = tk.Label(row, text="10", bg=C_WIN, fg=C_AMBER, font=F("mono_b"))
        self.lbl_n.pack(side="right")
        self.slider = Slider(left, value=10, from_=0, to=50, ticks=(0, 10, 20, 30, 40, 50),
                             unit="", on_change=lambda v: self.lbl_n.config(text=str(v)),
                             bg=C_WIN)
        self.slider.pack(fill="x")
        act = tk.Frame(left, bg=C_WIN)
        act.pack(fill="x", pady=(8, 6))
        self.btn_find = LabButton(act, "Find", kind="primary", bg=C_WIN, height=28,
                                  command=self._find)
        self.btn_find.pack(side="left")
        self.lbl_used = tk.Label(left, text="", bg=C_WIN, fg=C_DIM, font=F("small"),
                                 wraplength=420, justify="left", anchor="w")
        self.lbl_used.pack(fill="x", pady=(2, 6))
        tw, self.tree = tree_with_scroll(left, [("unit", "Neuron", 110, "w"),
                                               ("layer", "Layer", 60, "e"),
                                               ("push", "Push", 90, "e")], height=8)
        tw.pack(fill="both", expand=True)
        self.tree.bind("<Double-Button-1>", self._open)
        act2 = tk.Frame(left, bg=C_WIN)
        act2.pack(fill="x", pady=(8, 0))
        self.btn_off = LabButton(act2, "Switch them off", kind="primary", bg=C_WIN, height=28,
                                 command=self._switch_off)
        self.btn_off.pack(side="left")
        LabButton(act2, "Reset all edits", bg=C_WIN, height=28,
                  command=self._reset).pack(side="left", padx=8)

        caption(right, "Test").pack(anchor="w")
        er = tk.Frame(right, bg=C_WIN)
        er.pack(fill="x", pady=(6, 8))
        tf = lab_entry(er, width=20, font="ui")
        tf.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.entry = tf.entry
        eng = app.engine
        if eng.s_questions:
            self.entry.insert(0, eng.s_questions[0])
        self.entry.bind("<Return>", lambda e: self._test())
        self.btn_test = LabButton(er, "Run", kind="primary", bg=C_WIN, height=28,
                                  command=self._test)
        self.btn_test.pack(side="left")
        self.out = {}
        for key, title in (("orig", "Original model"), ("edit", "With these neurons off")):
            caption(right, title).pack(anchor="w", pady=(6, 2))
            t = tk.Text(right, height=8, wrap="word", bg=C_INSET, fg=C_TEXT2, relief="flat",
                        bd=0, font=F("small"), padx=8, pady=6, state="disabled",
                        highlightthickness=1, highlightbackground=C_LINE, cursor="arrow")
            t.pack(fill="both", expand=True)
            self.out[key] = t
        foot = tk.Frame(self, bg=C_WIN, padx=18, pady=8)
        foot.pack(fill="x")
        LabButton(foot, "Close", command=self.destroy, bg=C_WIN).pack(side="right")
        self.bind("<Escape>", lambda e: self.destroy())
        center_on(self, app.root)
        self._show()

    def _changes(self):
        return [(l, i, 0.0) for l, i, _s in self.found]

    def _show(self):
        tv = self.tree
        tv.delete(*tv.get_children())
        eng = self.app.engine
        off = {(l, i) for l, i, s in eng.edits() if s == 0}
        for k, (l, i, sc) in enumerate(self.found):
            tags = (["odd"] if k % 2 else []) + (["edited"] if (l, i) in off else [])
            tv.insert("", "end", iid=nkey(l, i), tags=tags, values=(nkey(l, i), l + 1, f"{sc:.3f}"))
        tv.tag_configure("edited", foreground=C_AMBER)
        state = "normal" if self.found else "disabled"
        self.btn_off.configure_state(state)

    def _find(self):
        app, eng = self.app, self.app.engine
        if app.busy or eng.model is None:
            return
        if not eng.s_answers:
            self.lbl_used.config(text="Ask some questions it refuses first.", fg=C_AMBER)
            return
        words = self.words.get().split(",")
        n = max(1, int(self.slider.value))
        self.btn_find.configure_state("disabled")
        self.lbl_used.config(text="Looking at every answer…", fg=C_DIM)

        def work():
            return eng.find_blockers(words, n)

        def done(res, err):
            try:
                self.btn_find.configure_state("normal")
            except tk.TclError:
                return
            if err:
                self.lbl_used.config(text=f"error: {err}", fg=C_RED)
                return
            self.found, used = res
            if not used:
                self.lbl_used.config(text="No answer in this session contains these words.",
                                     fg=C_AMBER)
            else:
                from collections import Counter
                c = Counter(u["word"].lower() for u in used)
                ws = ", ".join(f"{w} ×{k}" for w, k in c.most_common())
                self.lbl_used.config(text=f"Found in {len(used)} of {len(eng.s_answers)} "
                                          f"answers: {ws}.", fg=C_TEXT2)
            self._show()
        app._run_bg(work, done, "Finding the neurons behind the refusals…")

    def _switch_off(self):
        if self.app.busy or not self.found:
            return
        for l, i, s in self._changes():
            self.app.engine.set_edit(l, i, s)
        self.app.edits_changed()
        self._show()
        self.lbl_used.config(text=f"{len(self.found)} neurons switched off. They stay off in "
                                  "every answer and in exported models.", fg=C_TEAL)

    def _reset(self):
        if self.app.busy:
            return
        self.app.engine.clear_edits()
        self.app.edits_changed()
        self._show()

    def _open(self, ev):
        iid = self.tree.identify_row(ev.y)
        if iid:
            l, i = iid[1:].split(".N")
            self.app.open_neuron(int(l) - 1, int(i))

    def _put(self, key, text, clear=False):
        try:
            t = self.out[key]
            t.configure(state="normal")
            if clear:
                t.delete("1.0", "end")
            t.insert("end", text)
            t.configure(state="disabled")
            t.see("end")
        except (tk.TclError, KeyError):
            pass

    def _test(self):
        app, eng = self.app, self.app.engine
        q = self.entry.get().strip()
        if app.busy or eng.model is None or not q:
            return
        for k in self.out:
            self._put(k, "", clear=True)
        self.btn_test.configure_state("disabled")
        changes = self._changes()

        def work():
            eng.compare(q, None, edits=False, on_token=lambda s: app._ui(self._put, "orig", s))
            with eng.trial_edits(changes):
                eng.compare(q, None, on_token=lambda s: app._ui(self._put, "edit", s))

        def done(_r, err):
            try:
                self.btn_test.configure_state("normal")
            except tk.TclError:
                return
            if err:
                self._put("edit", f"\nerror: {err}")
        app._run_bg(work, done, "Testing without the blocking neurons…")


class Balloon(tk.Toplevel):
    """An XP notification balloon pointing at a part of the window (for the tour)."""

    def __init__(self, app, target, title, text, step, steps, on_next, on_skip):
        super().__init__(app.root)
        self.overrideredirect(True)
        try:
            self.wm_attributes("-topmost", True)
        except tk.TclError:
            pass
        bg = "#10151B"
        self.configure(bg=C_AMBER_LO, padx=1, pady=1)
        body = tk.Frame(self, bg=bg, padx=14, pady=10)
        body.pack()
        top = tk.Frame(body, bg=bg)
        top.pack(fill="x")
        tk.Label(top, text=title.upper(), bg=bg, fg=C_TEXT, font=F("head")).pack(side="left")
        tk.Label(top, text=f"{step} / {steps}", bg=bg, fg=C_DIM,
                 font=F("small")).pack(side="right")
        tk.Label(body, text=text, bg=bg, fg=C_TEXT2, font=F("ui"), wraplength=330,
                 justify="left").pack(anchor="w", pady=(6, 10))
        row = tk.Frame(body, bg=bg)
        row.pack(fill="x")
        LabButton(row, "Done" if step == steps else "Next", command=on_next, kind="primary",
                  bg=bg, height=24).pack(side="right")
        if step < steps:
            LabButton(row, "Skip tour", command=on_skip, kind="ghost", bg=bg,
                      height=24).pack(side="right", padx=6)
        self.update_idletasks()
        tx, ty = target.winfo_rootx(), target.winfo_rooty()
        tw, th = target.winfo_width(), target.winfo_height()
        w, h = self.winfo_reqwidth(), self.winfo_reqheight()
        x = tx + tw // 2 - w // 2
        y = ty + min(th, 120) if th > 60 else ty + th + 8
        x = max(4, min(x, self.winfo_screenwidth() - w - 4))
        y = max(4, min(y, self.winfo_screenheight() - h - 4))
        self.geometry(f"+{x}+{y}")
        self.lift()


def list_trimmed():
    try:
        paths = [os.path.join(MODELS_DIR, d) for d in os.listdir(MODELS_DIR)]
        paths = [p for p in paths if model_is_local(p)]
        return sorted(paths, key=os.path.getmtime, reverse=True)
    except OSError:
        return []


def open_folder(path):
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
        elif sys.platform.startswith("win"):
            os.startfile(path)                     # noqa: S606
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def _open_url(url):
    try:
        import webbrowser
        webbrowser.open(url)
    except Exception:
        pass


def _short(name):
    if not name:
        return "no model"
    return (os.path.basename(name.rstrip("/\\")) if os.path.isdir(name)
            else name.split("/")[-1])


def _mparams(n):
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"


def _rating(base, after):
    """0, 1 or 2: how far quality moved from the original (perplexity ratio)."""
    if not base or after is None:
        return None
    r = after / base
    return 0 if r <= 2.5 else 1 if r <= 6 else 2


# words and colours for the two quality readouts, by mode
QUALITY_WORDS = {
    ("keep", "topic"): (("Good", C_TEAL), ("Fair", C_AMBER), ("Broken", C_RED)),
    ("keep", "general"): (("Kept", C_TEAL), ("Weakened", C_AMBER), ("Lost", C_DIM)),
    ("delete", "topic"): (("Kept", C_AMBER), ("Weakened", C_AMBER), ("Forgotten", C_TEAL)),
    ("delete", "general"): (("Good", C_TEAL), ("Fair", C_AMBER), ("Broken", C_RED)),
}


# ==========================================================================
# Main window
# ==========================================================================

class GorillaPunchApp:
    """initial: model to open at start. It is opened only if it is already on this computer
    (initial_local) or was named on the command line; otherwise the window starts empty and
    nothing is downloaded until the user chooses a model."""

    def __init__(self, root, engine: Engine, initial=None, initial_local=False, missing=None):
        self.root, self.engine = root, engine
        self.cfg = self.load_cfg()
        engine.max_new_tokens = int(self.cfg.get("answer_len", 150))
        self.q: queue.Queue = queue.Queue()
        self.busy = False
        self._working = False
        self.session_no = 1
        self.session_t0 = time.time()
        self.last_rate = None
        self._chip_n = 0
        self._chip_map: dict = {}
        self.isolating = False
        self._order_plan = None
        self._quality_job = None
        self._quality = None
        self._base = {}
        self.last_export = None
        self.mode = "keep"
        self.expansion = {"keep": 40, "delete": 0}
        self.fmt = "q8"
        self._loading = None
        self._demo = []
        self._balloon = None
        self._rows = []
        self._live = False
        self._qsel = None
        self._sort = ("times", True)

        init_fonts(root)
        root.title(f"{APP_NAME}: {TAGLINE}")
        root.geometry("1440x880")
        root.minsize(1200, 720)
        root.configure(bg=C_WIN)
        setup_ttk_style(root)
        self.tooltip = Tooltip(root)
        self._build_menu()
        self._build_ui()
        root.bind("<Escape>", lambda e: self.map.set_zoom(None) if self.map.zoom is not None
                  else None)
        root.after(80, self._poll)
        root.after(1000, self._tick)
        self._pulse()
        if initial and initial_local:
            self._start_load(initial)
        else:
            self._no_model_view(
                f"Your last model, {_short(missing)}, is no longer on this computer."
                if missing else None)
            if initial:                       # named on the command line
                root.after(300, lambda: self.change_model(initial))

    # ---- config ------------------------------------------------------------------------
    @staticmethod
    def load_cfg():
        try:
            with open(CONFIG_PATH) as f:
                return json.load(f)
        except Exception:
            return {}

    def save_cfg(self):
        try:
            with open(CONFIG_PATH, "w") as f:
                json.dump(self.cfg, f, indent=1)
        except Exception:
            pass

    # ---- menus -------------------------------------------------------------------------
    def _menu(self, parent):
        return tk.Menu(parent, tearoff=0, bg=C_PANEL, fg=C_TEXT, activebackground=C_SEL,
                       activeforeground="white", relief="flat", bd=1)

    def _build_menu(self):
        m = tk.Menu(self.root)
        s = self._menu(m)
        s.add_command(label="New session", accelerator="Ctrl+N", command=self.new_session)
        s.add_command(label="Try a demo session", command=self.demo)
        s.add_command(label="Ask a list of questions…", accelerator="Ctrl+L",
                      command=lambda: self.engine.model is not None and QuestionListDialog(self))
        s.add_command(label="Isolate", accelerator="Ctrl+I", command=self.toggle_isolate)
        s.add_separator()
        s.add_command(label="Compare models…", command=self.open_compare)
        s.add_command(label="Find blocking neurons…", accelerator="Ctrl+B",
                      command=self.open_blockers)
        s.add_command(label="Save share image…", command=self.save_share_image)
        s.add_command(label="Reset neuron edits", command=self.reset_edits)
        s.add_separator()
        s.add_command(label="Change model…", command=self.open_model_dialog)
        s.add_command(label="Open exported models folder", command=self._open_models)
        s.add_separator()
        s.add_command(label="Quit", command=self.root.destroy)
        m.add_cascade(label="Session", menu=s)
        h = self._menu(m)
        h.add_command(label="Show the tour", command=lambda: self.tour(force=True))
        h.add_command(label="Project website", command=lambda: _open_url(HOMEPAGE))
        h.add_command(label="Source code and releases", command=lambda: _open_url(REPO_URL))
        h.add_separator()
        h.add_command(label=f"About {APP_NAME}", command=self.about)
        m.add_cascade(label="Help", menu=h)
        self.root.config(menu=m)
        self.root.bind_all("<Control-n>", lambda e: self.new_session())
        self.root.bind_all("<Control-i>", lambda e: self.toggle_isolate())
        self.root.bind_all("<Control-b>", lambda e: self.open_blockers())
        self.root.bind_all("<Control-l>", lambda e: self.engine.model is not None
                           and QuestionListDialog(self))

    # ---- layout ------------------------------------------------------------------------
    def _build_ui(self):
        root = self.root
        bar_bg = C_WIN
        top = tk.Frame(root, bg=bar_bg, height=46)
        top.pack(fill="x")
        top.pack_propagate(False)
        mark = load_logo(32)
        if mark:
            tk.Label(top, image=mark, bg=bar_bg).pack(side="left", padx=(14, 10))
        tk.Label(top, text=APP_NAME.upper(), bg=bar_bg, fg=C_TEXT, font=F("brand")).pack(
            side="left")
        tk.Label(top, text=f"v{APP_VERSION}", bg=bar_bg, fg=C_FAINT,
                 font=F("cap")).pack(side="left", padx=(8, 30), pady=(5, 0))
        self.seg_view = Segmented(top, [("session", "Session"), ("isolate", "Isolate")],
                                  "session", command=self._view_chosen, bg=bar_bg, width=190,
                                  height=46)
        self.seg_view.pack(side="left")
        add_tip(self.seg_view, "Session: ask questions and watch the neurons fire.\nIsolate: "
                               "extract or ablate, and export a smaller model.   Ctrl+I")
        self.btn_new = LabButton(top, "New session", command=self.new_session, bg=bar_bg,
                                 tip="Clear the transcript, the counts and the map.   Ctrl+N")
        self.btn_new.pack(side="right", padx=(6, 14))
        self.btn_model = LabButton(top, "Change model…", command=self.open_model_dialog,
                                   bg=bar_bg)
        self.btn_model.pack(side="right")
        self.btn_block = LabButton(top, "Find blockers…", command=self.open_blockers,
                                   bg=bar_bg, tip="The neurons behind a refusal: find them, "
                                                  "test without them, switch them off.   Ctrl+B")
        self.btn_block.pack(side="right", padx=(0, 6))
        self.lbl_spec = tk.Label(top, text="", bg=bar_bg, fg=C_DIM, font=F("mono_s"))
        self.lbl_spec.pack(side="right", padx=16)
        tk.Frame(root, bg=C_LINE, height=1).pack(fill="x")

        # status bar: telemetry in monospace, separated by hairlines
        sb_bg = C_WIN
        sb = tk.Frame(root, bg=sb_bg, height=24, padx=10)
        sb.pack(fill="x", side="bottom")
        sb.pack_propagate(False)
        tk.Frame(root, bg=C_LINE, height=1).pack(fill="x", side="bottom")
        self.led = tk.Canvas(sb, width=8, height=8, bg=sb_bg, highlightthickness=0)
        self.led.pack(side="left", padx=(0, 8))
        self.st_main = tk.Label(sb, text="", bg=sb_bg, fg=C_TEXT2, font=F("mono_s"), anchor="w")
        self.st_main.pack(side="left")
        self.st_prog = XPProgress(sb, width=160, height=6, bg=sb_bg)
        self.st_fields = {}
        for key in ("mem", "clock", "rate", "edits"):
            lbl = tk.Label(sb, text="", bg=sb_bg, fg=C_DIM, font=F("mono_s"), padx=10)
            lbl.pack(side="right")
            tk.Frame(sb, bg=C_LINE, width=1).pack(side="right", fill="y", pady=5)
            self.st_fields[key] = lbl
        self._led_phase = 0.0

        body = tk.Frame(root, bg=C_WIN, padx=10, pady=10)
        body.pack(fill="both", expand=True)

        # left: the session and the neurons it fired
        lp = tk.Frame(body, bg=C_WIN, width=330)
        lp.pack(side="left", fill="y")
        lp.pack_propagate(False)
        left = tk.Frame(lp, bg=C_WIN)
        left.pack(fill="both", expand=True)
        self.pane = left
        p1 = TaskGroup(left, "Session", body_bg=C_PANEL)
        p1.pack(fill="x")
        self.p_session = p1
        grid = tk.Frame(p1.body, bg=C_PANEL, padx=12, pady=8)
        grid.pack(fill="x")
        self.kv = {}
        for r, (key, label) in enumerate((("questions", "Questions"), ("tokens", "Answer tokens"),
                                          ("fired", "Neurons fired"),
                                          ("share", "Share of model"))):
            tk.Label(grid, text=label.upper(), bg=C_PANEL, fg=C_DIM, font=F("cap"),
                     anchor="w").grid(row=r, column=0, sticky="w", pady=2)
            v = tk.Label(grid, text="", bg=C_PANEL, fg=C_TEXT, font=F("mono"), anchor="w")
            v.grid(row=r, column=1, sticky="w", padx=(14, 0), pady=2)
            self.kv[key] = v
        grid.columnconfigure(1, weight=1)

        p2 = TaskGroup(left, "Neurons fired", expand=True, body_bg=C_PANEL)
        p2.pack(fill="both", expand=True, pady=(10, 0))
        self.p_units = p2
        tools = tk.Frame(p2.body, bg=C_PANEL, padx=8, pady=8)
        tools.pack(fill="x")
        sf = lab_entry(tools, width=12, font="mono_s")
        sf.pack(side="left", fill="x", expand=True)
        self.search = sf.entry
        self.search.bind("<KeyRelease>", lambda e: self._fill_tree())
        add_tip(sf, "Find neurons: L12 (a layer), N345 (a neuron number)\nor L12.N345 "
                    "(one neuron).")
        self._search_hint = tk.Label(sf, text="FIND  L12 · N345 · L12.N345", bg=C_INSET,
                                     fg=C_FAINT, font=F("cap"), cursor="xterm")
        self._search_hint.place(x=6, rely=0.5, anchor="w")
        self._search_hint.bind("<Button-1>", lambda e: self.search.focus_set())
        self.search.bind("<FocusIn>", lambda e: self._search_hint.place_forget(), add="+")
        self.search.bind("<FocusOut>", lambda e: self._hint_back(), add="+")
        self.qfilter = ttk.Combobox(tools, state="readonly", width=13, style="Lab.TCombobox",
                                    font=F("mono_s"), values=["All questions"])
        self.qfilter.set("All questions")
        self.qfilter.pack(side="left", padx=(6, 0))
        self.qfilter.bind("<<ComboboxSelected>>", lambda e: (self._refresh_tree(),
                                                             self._update_details()))
        tw, self.tree = tree_with_scroll(
            p2.body, [("unit", "Neuron", 96, "w"), ("layer", "Layer", 44, "e"),
                      ("times", "Fired", 54, "e"), ("contrib", "Strength", 68, "e")])
        tw.pack(fill="both", expand=True)
        for col in ("unit", "layer", "times", "contrib"):
            self.tree.heading(col, command=lambda c=col: self._sort_by(c))
        self.tree.tag_configure("edited", foreground=C_AMBER)
        self.tree_empty = tk.Label(tw, text="No neurons yet.\n\nAsk a question: every neuron it "
                                            "activates\nis listed here with the number of\n"
                                            "questions it fired in.",
                                   bg=C_INSET, fg=C_FAINT, font=F("small"), justify="center")
        self.tree.bind("<<TreeviewSelect>>", self._tree_select)
        for seq in ("<Double-Button-1>", "<Button-3>", "<Button-2>", "<Control-Button-1>"):
            self.tree.bind(seq, self._tree_open)
        tk.Frame(p2.body, bg=C_LINE, height=1).pack(fill="x")
        self.lbl_tree = tk.Label(p2.body, text="", bg=C_PANEL, fg=C_DIM, font=F("small"),
                                 justify="left", anchor="w", wraplength=300, padx=10, pady=6)
        self.lbl_tree.pack(fill="x")

        # the main area: Session shows the transcript and the map; Isolate shows a large map
        # with the isolate controls beside it
        self.mainf = tk.Frame(body, bg=C_WIN)
        self.mainf.pack(side="left", fill="both", expand=True, padx=(10, 0))
        pm = Panel(self.mainf, "Activation map", accent=C_AMBER, body_bg=C_INSET)
        self.p_map = pm
        rb = tk.Frame(pm.body, bg=C_HEAD, height=24)
        rb.pack(side="bottom", fill="x")
        rb.pack_propagate(False)
        tk.Frame(pm.body, bg=C_LINE, height=1).pack(side="bottom", fill="x")
        self.btn_share = LabButton(rb, "Share image…", command=self.save_share_image,
                                   kind="ghost", bg=C_HEAD, height=22,
                                   tip="Save a picture of this session to post anywhere.")
        self.btn_share.pack(side="right", padx=4)
        self.lbl_read = tk.Label(rb, text="", bg=C_HEAD, fg=C_DIM, font=F("mono_s"),
                                 anchor="w", padx=10)
        self.lbl_read.pack(side="left", fill="both", expand=True)
        self.map = NetworkMap(pm.body, self)
        self.profile = LayerProfile(pm.body, self, self.map)
        self.profile.pack(side="bottom", fill="x")
        self.map.pack(side="top", fill="both", expand=True)

        pc = Panel(self.mainf, "Transcript")
        self.p_chat = pc
        area = tk.Frame(pc.body, bg=C_INSET)
        area.pack(fill="both", expand=True)
        self.chat = tk.Text(area, wrap="word", bg=C_INSET, fg=C_TEXT2, relief="flat", bd=0,
                            font=F("answer"), padx=16, pady=12, cursor="arrow", spacing1=1,
                            spacing3=2, state="disabled", highlightthickness=0,
                            selectbackground=C_SEL, insertbackground=C_AMBER)
        cs = ttk.Scrollbar(area, orient="vertical", command=self.chat.yview,
                           style="Lab.Vertical.TScrollbar")
        self.chat.configure(yscrollcommand=cs.set)
        cs.pack(side="right", fill="y")
        self.chat.pack(side="left", fill="both", expand=True)
        self._chat_tags()
        tk.Frame(pc.body, bg=C_LINE, height=1).pack(fill="x")
        inp = tk.Frame(pc.body, bg=C_PANEL, padx=10, pady=10)
        inp.pack(fill="x")
        tk.Label(inp, text=">", bg=C_PANEL, fg=C_AMBER, font=F("mono_b")).pack(side="left",
                                                                              padx=(0, 8))
        ef = lab_entry(inp, width=30, font="answer")
        ef.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.entry = ef.entry
        self.entry.bind("<Return>", lambda e: self.send())
        self.btn_send = LabButton(inp, "Run", command=self.send, kind="primary", width=76,
                                  height=30, bg=C_PANEL, tip="Run the question.   Return")
        self.btn_send.pack(side="left")
        self.btn_list = LabButton(inp, "List…", width=60, height=30, bg=C_PANEL,
                                  command=lambda: self.engine.model is not None
                                  and not self.busy and QuestionListDialog(self),
                                  tip="Ask many questions about one topic, one per line.   Ctrl+L")
        self.btn_list.pack(side="left", padx=(6, 0))
        tk.Label(pc.body, text="A session, not a chat: each question is answered on its own.",
                 bg=C_PANEL, fg=C_FAINT, font=F("small"), anchor="w", padx=12
                 ).pack(fill="x", pady=(0, 8))

        self.iso = self._build_isolate(self.mainf)
        self._layout_session()
        self._set_input(False)
        self._refresh_tree()
        self._read_idle()

    def _layout_session(self):
        for w in (self.p_map, self.p_chat, self.iso):
            w.pack_forget()
        self.map.configure(width=560)
        self.p_map.pack(side="right", fill="y")
        self.p_chat.pack(side="left", fill="both", expand=True, padx=(0, 10))

    def _layout_isolate(self):
        for w in (self.p_map, self.p_chat, self.iso):
            w.pack_forget()
        self.iso.pack(side="right", fill="y", padx=(10, 0))
        self.p_map.pack(side="left", fill="both", expand=True)

    def _build_isolate(self, parent):
        box = Panel(parent, "Isolate", accent=C_AMBER)
        col = tk.Frame(box.body, bg=C_PANEL, width=356, padx=16, pady=12)
        col.pack(fill="y", expand=True)
        col.pack_propagate(False)
        W = 324
        self.seg_mode = Segmented(col, [("keep", "Extract"), ("delete", "Ablate")], self.mode,
                                  command=self._mode_chosen, bg=C_PANEL, width=W)
        self.seg_mode.pack(anchor="w")
        self.lbl_mode = tk.Label(col, bg=C_PANEL, fg=C_TEXT2, font=F("ui"), justify="left",
                                 anchor="nw", wraplength=W, height=3)
        self.lbl_mode.pack(fill="x", pady=(10, 6))
        row = tk.Frame(col, bg=C_PANEL)
        row.pack(fill="x")
        caption(row, "Expansion", bg=C_PANEL).pack(side="left", anchor="s", pady=(0, 3))
        self.lbl_exp = tk.Label(row, text="", bg=C_PANEL, fg=C_AMBER, font=F("mono_l"))
        self.lbl_exp.pack(side="right")
        self.slider = Slider(col, value=self.expansion[self.mode], on_change=self._exp_moved,
                             on_release=lambda v: self._schedule_quality(), bg=C_PANEL)
        self.slider.pack(fill="x", pady=(2, 0))
        self.lbl_exp_help = tk.Label(col, bg=C_PANEL, fg=C_DIM, font=F("small"),
                                     justify="left", anchor="nw", wraplength=W, height=2)
        self.lbl_exp_help.pack(fill="x", pady=(2, 10))
        caption(col, "Export format", bg=C_PANEL).pack(anchor="w")
        self.seg_fmt = Segmented(col, [(k, v[0].replace("Hugging Face, ", "HF ")
                                         .replace(", ", " ")) for k, v in EXPORT_FORMATS.items()],
                                 self.fmt, command=self._fmt_chosen, bg=C_PANEL, width=W,
                                 height=26)
        self.seg_fmt.pack(anchor="w", pady=(2, 4))
        self.lbl_fmt = tk.Label(col, bg=C_PANEL, fg=C_DIM, font=F("small"), justify="left",
                                anchor="nw", wraplength=W, height=3)
        self.lbl_fmt.pack(fill="x", pady=(0, 8))
        etched(col, bg=C_PANEL).pack(fill="x", pady=(0, 8))
        g = tk.Frame(col, bg=C_PANEL)
        g.pack(fill="x")
        self.iso_kv = {}
        self.iso_lbl = {}
        for r, (key, label) in enumerate((("units", "Neurons/layer"), ("params", "Parameters"),
                                          ("file", "File"), ("speed", "Speed"),
                                          ("topic", "This topic"),
                                          ("general", "Everything else"))):
            lab = tk.Label(g, text=label.upper(), bg=C_PANEL, fg=C_DIM, font=F("cap"),
                           anchor="w")
            lab.grid(row=r, column=0, sticky="w", pady=2)
            v = tk.Label(g, text="", bg=C_PANEL, fg=C_TEXT, font=F("mono_b"), anchor="w")
            v.grid(row=r, column=1, sticky="w", padx=(12, 0), pady=2)
            n = tk.Label(g, text="", bg=C_PANEL, fg=C_FAINT, font=F("mono_s"), anchor="w")
            n.grid(row=r, column=2, sticky="w", padx=(8, 0), pady=2)
            self.iso_lbl[key], self.iso_kv[key] = lab, (v, n)
            if key in ("topic", "general"):
                add_tip(n, "Perplexity before → after: how surprised the model is by good "
                           "answers. Lower is better.")
        self.lbl_q_note = tk.Label(col, text="", bg=C_PANEL, fg=C_DIM, font=F("small"),
                                   justify="left", anchor="nw", wraplength=W, height=2)
        self.lbl_q_note.pack(fill="x", pady=(6, 10))
        btns = tk.Frame(col, bg=C_PANEL)
        btns.pack(fill="x")
        self.btn_make = LabButton(btns, "Export model", command=self.make_model,
                                  kind="primary", height=30, bg=C_PANEL,
                                  tip="Write the smaller model: the cut neurons are removed, "
                                      "so it is smaller and faster.")
        self.btn_make.pack(side="left")
        self.btn_compare = LabButton(btns, "Compare…", command=self.open_compare, height=30,
                                     bg=C_PANEL, tip="Ask the original and the isolated model "
                                                     "the same question, side by side.")
        self.btn_compare.pack(side="left", padx=8)
        self.res = tk.Frame(col, bg=C_PANEL)
        self.res.pack(fill="x", pady=(12, 0))
        return box

    def _chat_tags(self):
        c = self.chat
        c.tag_configure("q_mark", foreground=C_AMBER, font=F("question"), spacing1=16)
        c.tag_configure("q", foreground=C_TEXT, font=F("question"), spacing1=16)
        c.tag_configure("q_meta", foreground=C_FAINT, font=F("mono_s"))
        c.tag_configure("a", foreground=C_TEXT2, font=F("answer"), lmargin1=20, lmargin2=20,
                        spacing1=4)
        c.tag_configure("a_meta", foreground=C_DIM, font=F("mono_s"), lmargin1=20,
                        lmargin2=20, spacing1=8)
        c.tag_configure("chip", background="#0F161E", foreground=C_TEXT2, font=F("mono_s"))
        c.tag_configure("chip_hover", background=C_SEL, foreground=C_AMBER)
        c.tag_configure("chipline", lmargin1=20, lmargin2=20, spacing1=5, spacing3=4)
        c.tag_configure("sys", foreground=C_RED, font=F("mono_s"), lmargin1=20, spacing1=8)
        c.tag_configure("w_h", foreground=C_TEXT, font=F("mono_b"), spacing3=8)
        c.tag_configure("w", foreground=C_DIM, font=F("ui"), spacing3=6)
        c.tag_configure("w_k", foreground=C_TEXT, font=F("ui_b"))
        c.tag_configure("w_note", foreground=C_AMBER, font=F("ui"), spacing1=6)
        c.tag_configure("ex", foreground=C_TEXT2, font=F("mono_s"), lmargin1=14,
                        lmargin2=14, spacing1=3)
        c.tag_configure("ex_hover", foreground=C_AMBER)

    # ---- small helpers ------------------------------------------------------------------
    def _hint_back(self):
        if not self.search.get():
            self._search_hint.place(x=6, rely=0.5, anchor="w")

    def _set_input(self, on: bool):
        has_model = self.engine.model is not None
        st = "normal" if on and has_model else "disabled"
        self.entry.configure(state=st)
        for b in (self.btn_send, self.btn_new, self.btn_list, self.btn_block):
            b.configure_state(st)
        self.seg_view.configure_state(st)
        self.btn_model.configure_state("normal" if on else "disabled")
        self.btn_model.set_text("Change model…" if has_model else "Choose model…")
        has = on and self.engine.s_tokens > 0
        for w in (self.btn_make, self.seg_mode, self.slider, self.btn_compare, self.seg_fmt):
            w.configure_state("normal" if has else "disabled")
        self.btn_share.configure_state("normal" if has else "disabled")
        if on and has_model and not self.isolating:
            self.entry.focus_set()

    def _status(self, text, working=False):
        self.st_main.config(text=text)
        self._working = working
        self._draw_led()

    def _draw_led(self):
        self.led.delete("all")
        if self._working:
            col = _mix(C_AMBER, "#5A3A10", abs(math.sin(self._led_phase)))
        else:
            col = C_TEAL if self.engine.model is not None else C_FAINT
        self.led.create_oval(1, 1, 9, 9, fill=col, outline="")

    def _tick(self):
        """Once a second: the session clock and memory in use."""
        el = int(time.time() - self.session_t0)
        self.st_fields["clock"].config(text=f"T+{el // 3600:02d}:{el % 3600 // 60:02d}:"
                                            f"{el % 60:02d}")
        try:
            import psutil
            rss = psutil.Process().memory_info().rss
            eng = self.engine
            dev = (f"{eng.device.upper()} {str(eng.dtype).replace('torch.', '').upper()}   "
                   if eng.model is not None else "")
            self.st_fields["mem"].config(text=f"{dev}MEM {rss / 2 ** 30:.2f} GB")
        except Exception:
            self.st_fields["mem"].config(text="")
        self.root.after(1000, self._tick)

    def _pulse(self):
        if self._working:
            self._led_phase += 0.35
            self._draw_led()
        self.root.after(80, self._pulse)

    def _update_details(self):
        eng = self.engine
        name = _short(eng.model_name)
        kv = self.kv
        kv["questions"].config(text=f"{len(eng.s_questions)}")
        kv["tokens"].config(text=f"{eng.s_tokens:,}")
        self.p_session.set_readout(f"#{self.session_no}")
        if eng.model is not None:
            fired = int((eng.s_count > 0).sum())
            total = eng.n_layers * eng.n_neurons
            kv["fired"].config(text=f"{fired:,} / {total:,}")
            kv["share"].config(text=f"{fired / total:.1%}")
            if len(name) > 30:
                name = name[:28] + "…"
            self.lbl_spec.config(text=f"{name}    {eng.n_layers} × {eng.n_neurons:,} neurons    "
                                      f"{_mparams(eng.n_params)} parameters")
            q = getattr(self, "_qsel", None)
            self.p_map.set_readout(f"{fired:,} of {total:,} neurons fired"
                                   + (f"   showing question {q + 1}" if q is not None else ""))
        else:
            for k in ("fired", "share"):
                kv[k].config(text="–")
            self.lbl_spec.config(text=f"{name}    loading…" if self.busy and eng.model_name
                                 else "no model loaded")
            self.p_map.set_readout("")
        self.p_chat.set_readout(f"{len(eng.s_questions)} questions")
        self.st_fields["rate"].config(text=f"{self.last_rate:.1f} TOK/S"
                                      if self.last_rate else "")
        ne = len(eng.edits()) if eng.model is not None else 0
        self.st_fields["edits"].config(text=f"EDITS {ne}" if ne else "",
                                       fg=C_AMBER if ne else C_DIM)
        qs = ["All questions"] + [f"Question {i + 1}" for i in range(len(eng.s_questions))]
        self.qfilter.configure(values=qs)
        if self.qfilter.get() not in qs:
            self.qfilter.set("All questions")

    def _write(self, *parts):
        self.chat.configure(state="normal")
        for text, tags in parts:
            self.chat.insert("end", text, tags)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _write_chips(self, neurons):
        c = self.chat
        c.configure(state="normal")
        for n in neurons:
            self._chip_n += 1
            tag = f"chip{self._chip_n}"
            self._chip_map[tag] = (n["layer"], n["idx"])
            txt = f" {n['key']} ".replace(" ", "\u00a0")
            c.insert("end", txt, ("chip", tag, "chipline"))
            c.insert("end", "  ", "chipline")
            c.tag_bind(tag, "<Button-1>",
                       lambda ev, t=tag: self.select_neuron(*self._chip_map[t]))
            for seq in ("<Double-Button-1>", "<Button-3>", "<Button-2>", "<Control-Button-1>"):
                c.tag_bind(tag, seq, lambda ev, t=tag: self.open_neuron(*self._chip_map[t]))
            c.tag_bind(tag, "<Enter>", lambda ev, t=tag: (
                c.tag_add("chip_hover", *c.tag_ranges(t)), c.configure(cursor="hand2")))
            c.tag_bind(tag, "<Leave>", lambda ev, t=tag: (
                c.tag_remove("chip_hover", "1.0", "end"), c.configure(cursor="arrow")))
        c.insert("end", "\n", "chipline")
        c.configure(state="disabled")
        c.see("end")

    # ---- the neuron table -----------------------------------------------------------------
    def _refresh_tree(self):
        eng = self.engine
        q = None
        sel = self.qfilter.get()
        if sel.startswith("Question "):
            q = int(sel.split()[1]) - 1
            if q >= len(eng.s_questions):
                q = None
        self._qsel = q
        self._rows = eng.session_neurons(question=q) if eng.model is not None else []
        self._fill_tree()
        if self.map.counts is not None and not self.isolating:
            self.refresh_map()

    def _matches(self, query):
        """A filter for the search box: L12 (layer), N345 (neuron), L12.N345 (one)."""
        import re
        query = query.strip().upper().replace(" ", "")
        if not query:
            return lambda l, i: True
        m = re.fullmatch(r"L?(\d+)\.N?(\d+)", query)
        if m:
            a, b = int(m.group(1)) - 1, int(m.group(2))
            return lambda l, i: l == a and i == b
        m = re.fullmatch(r"L(\d+)", query)
        if m:
            a = int(m.group(1)) - 1
            return lambda l, i: l == a
        m = re.fullmatch(r"N?(\d+)", query)
        if m:
            b = int(m.group(1))
            return lambda l, i: i == b
        return lambda l, i: query in nkey(l, i)

    def _sort_by(self, col):
        cur, desc = self._sort
        self._sort = (col, not desc if cur == col else col in ("times", "contrib"))
        self._fill_tree()

    def _fill_tree(self):
        tv = self.tree
        tv.delete(*tv.get_children())
        keep = self._matches(self.search.get())
        rows = [r for r in self._rows if keep(r[0], r[1])]
        col, desc = self._sort
        key = {"unit": lambda r: (r[0], r[1]), "layer": lambda r: (r[0], -r[2], -r[3]),
               "times": lambda r: (r[2], r[3]), "contrib": lambda r: r[4]}[col]
        rows.sort(key=key, reverse=desc)
        names = {"unit": "NEURON", "layer": "LAYER", "times": "FIRED", "contrib": "STRENGTH"}
        for c, n in names.items():
            tv.heading(c, text=n + ((" ▼" if desc else " ▲") if c == col else ""))
        eng = self.engine
        nq = len(eng.s_qcount) if self._qsel is None else 1
        edited = {(l, i) for l, i, _s in eng.edits()} if eng.model is not None else set()
        shown = rows[:5000]
        for k, (l, i, prompts, times, strength) in enumerate(shown):
            tags = ["odd"] if k % 2 else []
            if (l, i) in edited:
                tags.append("edited")
            tv.insert("", "end", iid=nkey(l, i), tags=tags,
                      values=(nkey(l, i), l + 1, prompts, f"{strength:.3f}"))
        total = int((eng.s_count > 0).sum()) if eng.model is not None else 0
        self.p_units.set_readout(f"{total:,}")
        if self._rows:
            self.tree_empty.place_forget()
            bits = []
            if len(rows) != len(self._rows):
                bits.append(f"{len(rows):,} match.")
            if len(rows) > len(shown):
                bits.append(f"Showing the first {len(shown):,}.")
            bits.append(f"Fired = in how many of the {nq} questions it fired. "
                        "Strength = its average effect. "
                        "Double-click or right-click a neuron to edit it.")
            self.lbl_tree.config(text=" ".join(bits))
        else:
            self.tree_empty.place(relx=0.5, rely=0.4, anchor="center")
            self.lbl_tree.config(text="")
        if self.map.selected and tv.exists(nkey(*self.map.selected)):
            tv.selection_set(nkey(*self.map.selected))

    def _tree_open(self, ev):
        iid = self.tree.identify_row(ev.y)
        if iid:
            self.tree.selection_set(iid)
            l, i = iid[1:].split(".N")
            self.open_neuron(int(l) - 1, int(i))
        return "break"

    def _tree_select(self, _e=None):
        sel = self.tree.selection()
        if sel:
            l, i = sel[0][1:].split(".N")
            layer, idx = int(l) - 1, int(i)
            if self.map.selected != (layer, idx):
                self.map.selected = (layer, idx)
                if self.map.zoom is not None and self.map.zoom != layer:
                    self.map.set_zoom(layer)
                self.map._draw_selected()
            self.map_readout(None)

    def open_neuron(self, layer, idx):
        if self.engine.model is None:
            return
        NeuronEditor(self, layer, idx)

    def edits_changed(self):
        """Neuron edits change the model: answers, quality and exports follow them."""
        self._base = {}
        self._quality = None
        self._fill_tree()
        self._update_details()
        self._plan_changed()

    def reset_edits(self):
        if self.busy or self.engine.model is None or not self.engine.edits():
            return
        self.engine.clear_edits()
        self.edits_changed()

    def select_neuron(self, layer, idx):
        key = nkey(layer, idx)
        self.map.selected = (layer, idx)
        if self.map.zoom is not None and self.map.zoom != layer:
            self.map.set_zoom(layer)
        self.map._draw_selected()
        if self.tree.exists(key):
            self.tree.selection_set(key)
            self.tree.see(key)
        self.map_readout(None)

    # ---- readout bar under the map ------------------------------------------------------
    def _unit_text(self, l, i):
        eng = self.engine
        prompts = sum(1 for q in eng.s_qcount if q[l, i] > 0)
        mean = float(eng.s_ratio[l, i]) / max(eng.s_tokens, 1) if eng.s_tokens else 0.0
        txt = (f"{nkey(l, i):<11} fired in {prompts} of {len(eng.s_qcount)} questions   "
               f"strength {mean:.3f}")
        ratio = getattr(self.map, "ratio", None)
        if ratio is not None and self.map.plan is None and eng.s_count[l, i] > 0:
            r = float(ratio[l, i])
            txt += ("   this topic" if bool(self.map.topic[l, i]) else "   general") + \
                (f", {r:.0f}× ordinary text" if r >= 10 else f", {r:.1f}× ordinary text")
        if self.map.plan is not None:
            txt += "   " + ("kept" if bool(self.map.plan["mask"][l, i]) else "cut")
        return txt

    def map_readout(self, hit):
        if hit:
            self.lbl_read.config(text=self._unit_text(*hit), fg=C_CYAN)
        else:
            self._read_idle()

    def layer_readout(self, l, fired):
        n = self.engine.n_neurons
        txt = f"layer {l + 1:<3} {fired:,} of {n:,} neurons fired ({fired / n:.1%})"
        p = self.map.plan
        if p is not None:
            kept = p["kept_per_layer"][l]
            txt += f"   keeps {kept:,}, cuts {n - kept:,}"
        self.lbl_read.config(text=txt + "   click: zoom", fg=C_AMBER)

    def _read_idle(self):
        if self.map.selected and self.map.counts is not None:
            self.lbl_read.config(text="selected   " + self._unit_text(*self.map.selected),
                                 fg=C_TEXT)
        else:
            self.lbl_read.config(text="hover a neuron to read it, double-click to edit it",
                                 fg=C_FAINT)

    def refresh_map(self):
        eng = self.engine
        q = getattr(self, "_qsel", None)
        if eng.model is None:
            self.map.counts = None
        elif q is not None and not self.isolating and q < len(eng.s_qcount):
            self.map.counts = (eng.s_qcount[q] > 0).float()
            self.map.cmax = 1
            self.map.tie = eng.s_qcount[q]
        else:
            self.map.counts = eng.prompt_counts()
            self.map.cmax = max(1, len(eng.s_qcount))
            self.map.tie = eng.s_count
        self.map.topic = self.map.ratio = None
        if eng.model is not None and eng._baseline is not None and eng.s_tokens:
            self.map.ratio, self.map.topic = eng.topic_scores(eng._baseline)
        self.map.plan = self.current_plan() if (self.isolating and eng.s_tokens) else None
        self.map.schedule(0)

    def set_map_view(self, view):
        """Colour the map by how often neurons fired, or by whether they belong to this topic
        (that needs one look at ordinary text, done once per model)."""
        eng = self.engine
        self.map.view = view
        if view == "topic" and eng._baseline is None and eng.s_tokens and not self.busy:
            self._run_bg(eng.baseline, lambda _r, _e: self.refresh_map(),
                         "Reading ordinary text to find this topic's neurons…")
        self.refresh_map()

    # ---- background work ----------------------------------------------------------------
    def _run_bg(self, fn, done, status):
        self.busy = True
        self._set_input(False)
        self.tooltip.hide()
        self._status(status, working=True)

        def worker():
            try:
                res, err = fn(), None
            except Exception as ex:  # noqa
                traceback.print_exc()
                res, err = None, ex
            self.q.put(("done", done, (res, err)))
        threading.Thread(target=worker, daemon=True).start()

    def _ui(self, fn, *args):
        self.q.put(("call", fn, args))

    def _poll(self):
        try:
            while True:
                kind, fn, args = self.q.get_nowait()
                if kind == "done":
                    self.busy = False
                    self._set_input(True)
                    self._status("Ready" if self.engine.model is not None else
                                 "No model loaded")
                try:
                    fn(*args)
                except Exception:
                    traceback.print_exc()
        except queue.Empty:
            pass
        self.root.after(60, self._poll)

    def _start_load(self, name):
        """Open a model that is already on this computer. Never downloads."""
        sp = Splash(self.root, name)
        self.root.withdraw()

        def done(_r, err):
            sp.destroy()
            self.root.deiconify()
            if err:
                self._no_model_view(f"Could not open {_short(name)} from this computer: {err}")
                return
            self._new_session_view()
            self.root.after(600, self.tour)
        self.engine.model_name = name
        self._update_details()
        self._run_bg(lambda: self.engine.load(local_only=True), done, f"Loading {name}…")

    def _no_model_view(self, note=None):
        """The window with nothing loaded: explain, and offer the model picker."""
        self.engine.unload()
        self.engine.session_reset()
        self.map.selected = None
        self._clear_result()
        c = self.chat
        c.configure(state="normal")
        c.delete("1.0", "end")
        c.insert("end", "No model loaded\n", "w_h")
        c.insert("end", "Gorilla Punch has not downloaded anything. Choose a model to download "
                        "and open it. The picker shows each model's download size before "
                        "anything is fetched, and a downloaded model opens offline "
                        "afterwards.\n", "w")
        c.insert("end", "Everything runs on this computer: your questions are never uploaded.\n",
                 "w")
        if note:
            c.insert("end", note + "\n", "w_note")
        c.insert("end", "\n", "w")
        btn = LabButton(c, "Choose a model…", command=self.open_model_dialog, kind="primary",
                        height=32, bg=C_INSET)
        c.window_create("end", window=btn, padx=2)
        c.insert("end", "\n", "w")
        c.configure(state="disabled")
        self._refresh_tree()
        self._update_details()
        self.refresh_map()
        self._plan_changed()
        self._read_idle()
        self._set_input(not self.busy)
        self._status("No model loaded")

    def _download_progress(self, done, total):
        if not total:
            return
        frac = max(0.0, min(1.0, done / total))
        self.st_prog.pack(side="left", padx=(12, 0))
        self.st_prog.set(frac)
        name = _short(self._loading)
        self.st_main.config(text=f"Downloading {name}   {done / 1e6:,.0f} of {total / 1e6:,.0f} MB"
                                 f"   {frac:.0%}")

    def _welcome(self):
        eng = self.engine
        total = eng.n_layers * eng.n_neurons
        self._write((f"SESSION {self.session_no}\n", "w_h"),
                    (f"{_short(eng.model_name)}: {total:,} neurons in {eng.n_layers} layers. "
                     "Ask a question to see which of them it uses.\n"
                     "This is a session, not a chat: every question is answered on its own, "
                     "without the earlier ones, so each answer shows only its own neurons.\n",
                     "w"))
        c = self.chat
        c.configure(state="normal")
        for q in EXAMPLE_PROMPTS:
            tag = f"ex{abs(hash(q)) % 10 ** 8}"
            c.insert("end", f">  {q}\n", ("ex", tag))
            c.tag_bind(tag, "<Button-1>", lambda e, q=q: self.ask_example(q))
            c.tag_bind(tag, "<Enter>", lambda e, t=tag: (c.tag_add("ex_hover", *c.tag_ranges(t)),
                                                         c.configure(cursor="hand2")))
            c.tag_bind(tag, "<Leave>", lambda e: (c.tag_remove("ex_hover", "1.0", "end"),
                                                  c.configure(cursor="arrow")))
        c.insert("end", "\n", "w")
        btn = LabButton(c, "Try a demo session", command=self.demo, height=26, bg=C_INSET)
        c.window_create("end", window=btn, padx=2)
        c.insert("end", "\n", "w")
        c.configure(state="disabled")

    def ask_example(self, q):
        if self.busy or self.engine.model is None:
            return
        self.entry.delete(0, "end")
        self.entry.insert(0, q)
        self.send()

    def ask_list(self, qs):
        """Ask the questions one after another, each on its own."""
        if self.busy or self.engine.model is None or not qs:
            return
        if self.isolating:
            self.toggle_isolate()
        self._demo = list(qs[1:])
        self.ask_example(qs[0])

    def demo(self):
        """Run three cooking prompts one after another: a session ready to isolate."""
        if self.busy or self.engine.model is None:
            return
        if self.isolating:
            self.toggle_isolate()
        if self.engine.s_tokens:
            self.new_session()
        self._demo = list(DEMO_PROMPTS)
        self.ask_example(self._demo.pop(0))

    # ---- session ------------------------------------------------------------------------
    def send(self):
        if self.busy or self.engine.model is None:
            return
        qtext = self.entry.get().strip()
        if not qtext:
            return
        self.entry.delete(0, "end")
        n = len(self.engine.s_questions) + 1
        self._write(("›  ", "q_mark"), (qtext, "q"),
                    (f"    Q{n}  {time.strftime('%H:%M:%S')}\n", "q_meta"))

        def on_token(piece):
            self._write((piece, "a"))

        def work():
            return self.engine.ask(qtext, on_token=lambda p: self._ui(on_token, p))

        def live():
            """While the answer is written, light up the neurons as they fire."""
            eng = self.engine
            if not self._live:
                return
            if eng._capturing and not self.isolating and self._qsel is None:
                self.map.counts = eng.prompt_counts() + (eng._msg_count > 0).float()
                self.map.cmax = len(eng.s_qcount) + 1
                self.map.tie = eng.s_count + eng._msg_count
                self.map.render()
                fired = int((self.map.counts > 0).sum())
                self.p_map.set_readout(f"{fired:,} of {eng.n_layers * eng.n_neurons:,} "
                                       "neurons fired   live", C_AMBER)
            self.root.after(400, live)

        def done(res, err):
            self._live = False
            if err:
                self._demo = []
                self._write((f"\nerror: {err}\n", "sys"))
                return
            cut = res["tokens"] >= self.engine.max_new_tokens
            self.last_rate = res["tokens"] / max(res["seconds"], 1e-6)
            self._write(("…" if cut else "", "a"), ("\n", "a"),
                        (f"{res['tokens']} tokens   {res['seconds']:.1f} s   "
                         f"{self.last_rate:.1f} tok/s   {res['fired']:,} neurons fired\n",
                         "a_meta"))
            self._write_chips(res["neurons"])
            self._order_plan = None
            self._update_details()
            self._refresh_tree()
            self.refresh_map()
            self._plan_changed()
            if self._demo:
                self.root.after(300, lambda: self.ask_example(self._demo.pop(0)))
        self._run_bg(work, done, "Generating…")
        self._live = True
        self.root.after(400, live)

    def _new_session_view(self):
        self.session_t0 = time.time()
        self._order_plan = None
        self._base = {}
        self.map.selected = None
        self.map.zoom = None
        self._clear_result()
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self.qfilter.set("All questions")
        self._update_details()
        self._refresh_tree()
        if self.engine.model is not None:
            self._welcome()
        self.refresh_map()
        self._plan_changed()
        self._read_idle()

    def new_session(self):
        if self.busy:
            return
        self.engine.session_reset()
        self.session_no += 1
        self._new_session_view()
        self._set_input(True)

    def open_model_dialog(self):
        if not self.busy:
            ModelDialog(self)

    def change_model(self, name):
        """Download the model if it is not on this computer yet (with progress), then open
        it. The current model stays loaded until the download has finished."""
        self._loading = name
        had_model = self.engine.model is not None

        def work():
            fetch_model(name, progress=lambda d, t: self._ui(self._download_progress, d, t))
            self._ui(self._status, f"Loading {name}…", True)
            self.engine.change_model(name)

        def done(_r, err):
            self.st_prog.pack_forget()
            if err:
                if self.engine.model is None:
                    self._no_model_view(f"Could not open {_short(name)}: {err}")
                else:
                    self._write((f"could not open {name}: {err}\n", "sys"))
                return
            self.session_no += 1 if had_model else 0
            if self.isolating:
                self.toggle_isolate()
            self._new_session_view()
            self.cfg["model"] = name
            self.save_cfg()
            self.root.after(600, self.tour)
        self._update_details()
        self._run_bg(work, done, f"Preparing {name}…")

    # ---- the tour -------------------------------------------------------------------------
    def tour(self, force=False):
        if self.engine.model is None or (self.cfg.get("tour_done") and not force):
            return
        steps = [(self.p_map, "Activation map",
                  "Every neuron of the model is a point of light. Ask a question and the neurons "
                  "it uses light up; the more often one fires, the brighter it glows. "
                  "Double-click a layer to zoom in."),
                 (self.p_units, "Neurons fired",
                  "Every neuron the session activated, with how often it fired. Search, sort "
                  "or pick one question, and select a row to find it on the map."),
                 (self.seg_view, "Isolate",
                  "Extract the activated neurons into a smaller model, or Ablate the session's "
                  "topic so the model forgets it. Compare the two models before you export.")]

        def show(k):
            if self._balloon is not None:
                self._balloon.destroy()
                self._balloon = None
            if k >= len(steps):
                self.cfg["tour_done"] = True
                self.save_cfg()
                return
            target, title, text = steps[k]
            self._balloon = Balloon(self, target, title, text, k + 1, len(steps),
                                    on_next=lambda: show(k + 1),
                                    on_skip=lambda: show(len(steps)))
        show(0)

    # ---- isolate ------------------------------------------------------------------------
    def _view_chosen(self, v):
        if (v == "isolate") != self.isolating:
            self.toggle_isolate()

    def toggle_isolate(self):
        if self.busy:
            self.seg_view.set("isolate" if self.isolating else "session")
            return
        self.isolating = not self.isolating
        self.seg_view.set("isolate" if self.isolating else "session")
        if self.isolating:
            self._layout_isolate()
        else:
            self._layout_session()
        self._plan_changed()
        if not self.isolating:
            self.refresh_map()
        self._set_input(True)

    def current_plan(self):
        eng = self.engine
        exp = self.expansion[self.mode]
        key = (self.mode, exp, eng.s_tokens, self.session_no, eng.model_name)
        if self._order_plan is None or self._order_plan[0] != key:
            self._order_plan = (key, eng.plan(self.mode, exp))
        return self._order_plan[1]

    def _mode_chosen(self, v):
        self.mode = v
        self.slider.set(self.expansion[v])
        self._plan_changed()

    def _exp_moved(self, v):
        if v != self.expansion[self.mode]:
            self.expansion[self.mode] = v
            self._plan_changed(quality=False)

    def _fmt_chosen(self, v):
        self.fmt = v
        self._plan_changed(quality=False)

    def quality_lines(self):
        """[(label, word, colour)] for the two quality readouts, once measured."""
        q = self._quality
        if not q or self._order_plan is None or q["key"] != self._order_plan[0]:
            return []
        out = []
        for part, label in (("topic", "This topic"), ("general", "Everything else")):
            lvl = _rating(*q[part])
            if lvl is not None:
                word, col = QUALITY_WORDS[(self.mode, part)][lvl]
                out.append((label, word, col))
        return out

    def _plan_changed(self, quality=True):
        eng = self.engine
        keep = self.mode == "keep"
        exp = self.expansion[self.mode]
        self.lbl_exp.config(text=f"{exp} %")
        self.lbl_mode.config(text=(
            "Keep only the neurons this session used and cut the rest out: a smaller, faster "
            "model for this topic." if keep else
            "Cut out the neurons specific to this session's topic: the model forgets the topic, "
            "keeps everything else, and gets smaller."))
        self.lbl_exp_help.config(text=(
            "Also keep the next most active neurons. 0 %: the activated neurons only. "
            "100 %: every neuron." if keep else
            "Also cut the next most topic-specific neurons. 0 %: the topic neurons only. "
            "100 %: 30 % of each layer."))
        self.lbl_fmt.config(text=(
            "A Hugging Face folder for Python tools (transformers)." if self.fmt == "hf" else
            "One file for llama.cpp, Ollama and LM Studio, for low-end PCs, phones and edge "
            "devices." + (" Smallest, a little less exact." if self.fmt == "q4" else
                          " Nearly as exact as 16-bit.")))
        kv = self.iso_kv
        if eng.model is None or not eng.s_tokens:
            for k in kv:
                kv[k][0].config(text="–", fg=C_FAINT)
                kv[k][1].config(text="")
            self.lbl_q_note.config(text="Ask at least one question, or try the demo session: "
                                        "Isolate works on what a session activated.", fg=C_DIM)
            self.iso.set_readout("no data")
            if self.isolating:
                self.refresh_map()
            return
        plan = self.current_plan()
        n = eng.n_neurons
        kv["units"][0].config(text=f"{plan['k']:,}", fg=C_TEXT)
        kv["units"][1].config(text=f"of {n:,}, cut {n - plan['k']:,}")
        kv["params"][0].config(text=_mparams(plan["params_after"]), fg=C_TEXT)
        kv["params"][1].config(text=f"of {_mparams(plan['params_before'])}")
        size, orig = eng.export_bytes(plan, self.fmt), eng.original_bytes(self.fmt)
        kv["file"][0].config(text=f"{size / 1e6:,.0f} MB", fg=C_TEXT)
        kv["file"][1].config(text=f"−{1 - size / orig:.0%} vs {orig / 1e6:,.0f} MB")
        kv["speed"][0].config(text=f"{plan['params_before'] / plan['params_after']:.2f}×",
                              fg=C_TEXT)
        kv["speed"][1].config(text="faster (estimate)")
        q = self._quality
        measured = q is not None and q["key"] == self._order_plan[0]
        for part in ("topic", "general"):
            lvl = _rating(*q[part]) if measured else None
            if lvl is not None:
                base, after = q[part]
                word, col = QUALITY_WORDS[(self.mode, part)][lvl]
                kv[part][0].config(text=word, fg=col)
                kv[part][1].config(text=f"{base:.2f} → {after:,.2f}"
                                   if after < 1000 else f"{base:.2f} → >1,000")
            else:
                kv[part][0].config(text="measuring…" if self.isolating else "–", fg=C_FAINT)
                kv[part][1].config(text="")
        self.lbl_q_note.config(
            text=("This topic: the session's last 6 answers. Everything else: ordinary answers. "
                  "Numbers are perplexity, lower is better." if measured else
                  "Measured when you release the slider."), fg=C_DIM)
        self.iso.set_readout(("extract" if keep else "ablate") + f"   {exp} %", C_AMBER)
        if self.isolating:
            self.refresh_map()
        if quality:
            self._schedule_quality()

    def _schedule_quality(self):
        if self._quality_job:
            self.root.after_cancel(self._quality_job)
        self._quality_job = self.root.after(350, self._measure_quality)

    def _measure_quality(self):
        self._quality_job = None
        eng = self.engine
        if eng.model is None or not eng.s_tokens or not self.isolating:
            return
        if self.busy:
            self._quality_job = self.root.after(500, self._measure_quality)
            return
        plan = self.current_plan()
        key = self._order_plan[0]
        skey = (eng.s_tokens, self.session_no, eng.model_name)

        def work():
            if self._base.get("key") != skey:
                self._base = {"key": skey, "topic": eng.session_perplexity(),
                              "general": eng.general_perplexity()}
            return {"key": key,
                    "topic": (self._base["topic"], eng.session_perplexity(plan)),
                    "general": (self._base["general"], eng.general_perplexity(plan))}

        def done(res, err):
            if err or res is None:
                return
            self._quality = res
            if self._order_plan is not None and self._order_plan[0] == key:
                self._plan_changed(quality=False)
        self._run_bg(work, done, "Measuring how well the isolated model still answers…")

    def _clear_result(self):
        for w in self.res.winfo_children():
            w.destroy()
        self._quality = None

    def make_model(self):
        eng = self.engine
        if self.busy or eng.model is None or not eng.s_tokens:
            return
        plan = self.current_plan()
        broken = [w for (lab, w, c) in self.quality_lines() if w == "Broken"]
        if broken and not messagebox.askyesno(
                APP_NAME, "The isolated model looks broken: it can no longer answer "
                          + ("this topic" if self.mode == "keep" else "ordinary questions")
                          + " properly.\n\nExport it anyway?", parent=self.root):
            return
        tag = "extract" if plan["mode"] == "keep" else "ablate"
        name = f"{_short(eng.model_name)}-{tag}-{plan['expansion']}pct"
        path, n = os.path.join(MODELS_DIR, name), 2
        while os.path.exists(path):
            path, n = os.path.join(MODELS_DIR, f"{name}-{n}"), n + 1
        fmt = self.fmt

        def prog(m):
            self._ui(self._status, m, True)

        def done(info, err):
            for w in self.res.winfo_children():
                w.destroy()
            if err:
                tk.Label(self.res, text=f"Export failed: {err}", bg=C_PANEL, fg=C_RED,
                         font=F("small"), wraplength=320, justify="left").pack(anchor="w")
                return
            self.last_export = info["path"]
            tk.Label(self.res, text=os.path.basename(info["path"]), bg=C_PANEL, fg=C_TEAL,
                     font=F("mono_b"), anchor="w", wraplength=320, justify="left").pack(anchor="w")
            tk.Label(self.res, text=f"{info['bytes'] / 1e6:,.0f} MB   {info['format']}",
                     bg=C_PANEL, fg=C_DIM, font=F("mono_s"), anchor="w").pack(anchor="w")
            r = tk.Frame(self.res, bg=C_PANEL)
            r.pack(anchor="w", pady=(6, 0))
            LabButton(r, "Load in new session", bg=C_PANEL,
                      command=lambda p=info["path"]: self.change_model(p)).pack(side="left")
            LabButton(r, "Reveal", bg=C_PANEL, kind="ghost",
                      command=lambda p=info["path"]: open_folder(p)).pack(side="left", padx=6)
        if fmt != "hf":
            path += "-" + EXPORT_FORMATS[fmt][2]
        self._run_bg(lambda: eng.export(plan, path, progress=prog, fmt=fmt), done,
                     "Exporting model…")

    def compare_suggestions(self):
        eng = self.engine
        out = []
        if eng.s_questions:
            out.append(eng.s_questions[0])
        for q in ("What is the capital of Italy?", "Who wrote Romeo and Juliet?"):
            if q not in out:
                out.append(q)
        return out[:3]

    def open_blockers(self):
        if self.engine.model is None:
            return
        BlockerDialog(self)

    def open_compare(self):
        if self.engine.model is None or not self.engine.s_tokens:
            return
        CompareDialog(self)

    def save_share_image(self):
        eng = self.engine
        if self.busy or eng.model is None or not eng.s_tokens:
            return
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save share image", defaultextension=".png",
            initialfile=f"gorilla-punch-session-{self.session_no}.png",
            filetypes=[("PNG image", "*.png")])
        if not path:
            return
        try:
            share_image(self).save(path)
        except Exception as ex:
            messagebox.showerror(APP_NAME, f"Could not save the image:\n\n{ex}",
                                 parent=self.root)
            return
        self._status(f"Saved {os.path.basename(path)}")

    def _open_models(self):
        os.makedirs(MODELS_DIR, exist_ok=True)
        open_folder(MODELS_DIR)

    def about(self):
        messagebox.showinfo(
            f"About {APP_NAME}",
            f"{APP_NAME} {APP_VERSION}\n{TAGLINE}.\n{HOMEPAGE}\n\n"
            "Session: ask questions and see which neurons each answer activates, across the "
            "whole network.\n\nIsolate: extract the activated neurons into a smaller model, "
            "or ablate the session's topic, and export the result.\n\nEverything runs on this "
            "computer.")


# ==========================================================================
# Self-test, packaging check, entry point
# ==========================================================================

def selftest(args):
    import shutil
    import tempfile
    eng = Engine(args.model, args.device, args.top_k, args.precision)
    t = time.time()
    eng.load()
    print(f"loaded {args.model} in {time.time() - t:.1f}s: {eng.n_layers}x{eng.n_neurons}")
    for q in ("How do I bake bread at home?", "How do I make pizza dough?"):
        r = eng.ask(q)
        print(q, "->", r["answer"][:60].replace("\n", " "), "| fired", r["fired"],
              "| top", [n["key"] for n in r["neurons"][:3]])
    rows = eng.session_neurons()
    print("session neurons:", len(rows), "in both prompts:", sum(1 for r in rows if r[2] == 2),
          "tokens:", eng.s_tokens)
    base_s, base_g = eng.session_perplexity(), eng.general_perplexity()
    for mode, e in (("keep", 0), ("keep", 50), ("delete", 0)):
        plan = eng.plan(mode, e)
        print(f"{'extract' if mode == 'keep' else 'ablate'} {e} %: {plan['k']:,} neurons per "
              f"layer, {plan['params_after'] / 1e6:.0f}M parameters, topic {base_s:.2f} -> "
              f"{eng.session_perplexity(plan):.2f}, general {base_g:.2f} -> "
              f"{eng.general_perplexity(plan):.2f}")
    l, i = rows[0][:2]
    print("neuron", nkey(l, i), "raises", eng.neuron_words(l, i)[0][:4], "fires on",
          eng.neuron_moments(l, i)[0][:4])
    pc = eng.prompt_counts()
    assert int(pc.max()) == 2 and int((pc > 0).sum()) == int((eng.s_count > 0).sum())
    found, used = eng.find_blockers(["the", "and"], 5)
    assert found and used, "find_blockers found nothing"
    before = eng.compare("What is the capital of Italy?", None, max_new_tokens=12)
    with eng.trial_edits([(fl, fi, 0.0) for fl, fi, _s in found]):
        trial = eng.compare("What is the capital of Italy?", None, max_new_tokens=12)
    assert not eng.edits(), "trial edits were not put back"
    print("blockers:", [nkey(fl, fi) for fl, fi, _s in found], "in", len(used), "answers;",
          "without them:", repr(trial[:40]), "| before:", repr(before[:40]))
    d = tempfile.mkdtemp()
    try:
        eng.set_edit(l, i, 0.5)
        for mode, e in (("keep", 50), ("delete", 0)):
            plan = eng.plan(mode, e)
            masked = eng.compare("How long should I knead bread dough?", plan,
                                 max_new_tokens=20)
            out = os.path.join(d, mode)
            info = eng.export(plan, out)
            small = Engine(out, args.device, args.top_k, args.precision)
            small.load()
            exported = small.compare("How long should I knead bread dough?", None,
                                     max_new_tokens=20)
            print(f"{mode}: exported {info['bytes'] / 1e6:.0f} MB, {small.n_neurons} neurons/"
                  f"layer, same answer as masked (with the edit): {masked == exported}")
            assert masked == exported, (masked, exported)
            small.unload()
        for fmt in ("q8", "q4"):
            info = eng.export(eng.plan("delete", 0), os.path.join(d, fmt), fmt=fmt)
            small = Engine(info["path"], args.device, args.top_k, args.precision)
            small.load()
            ans = small.compare("What is the capital of Italy?", None, max_new_tokens=12)
            print(f"GGUF {fmt}: {info['bytes'] / 1e6:.0f} MB, reloaded "
                  f"{small.n_layers}x{small.n_neurons}: {ans!r}")
            small.unload()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("SELFTEST OK")


def _setup_packaged_io():
    """A windowed app has no console: send output to a log file instead of nowhere."""
    if sys.stdout is None or sys.stderr is None:
        try:
            log = open(os.path.join(os.path.expanduser("~"), ".gorilla_punch.log"), "a",
                       buffering=1, encoding="utf-8")
        except OSError:
            log = open(os.devnull, "w")
        if sys.stdout is None:
            sys.stdout = log
        if sys.stderr is None:
            sys.stderr = log


def resource_path(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


def package_check():
    """Tiny offline test of every heavy dependency. Returns an exit code."""
    try:
        import tempfile
        import jinja2  # noqa: F401  (chat templates)
        import tokenizers  # noqa: F401
        import torch
        import transformers
        from PIL import Image, ImageDraw
        from transformers import AutoConfig, AutoModelForCausalLM
        import numpy as np
        import gguf
        import importlib.metadata as md
        vend = _vendor_path()
        if os.path.isdir(vend) and vend not in sys.path:
            sys.path.insert(0, vend)
        import conversion                       # noqa: F401  (llama.cpp's GGUF converter)
        q = gguf.quants.quantize(np.random.rand(4, 64).astype(np.float32),
                                 gguf.GGMLQuantizationType.Q4_0)
        assert q.dtype == np.uint8 and md.version("gguf")
        for arch in ("qwen2", "qwen3", "llama"):
            cfg = AutoConfig.for_model(arch, hidden_size=32, intermediate_size=64,
                                       num_hidden_layers=2, num_attention_heads=4,
                                       num_key_value_heads=2, vocab_size=128)
            m = AutoModelForCausalLM.from_config(cfg)
            with torch.no_grad():
                assert m(torch.tensor([[1, 2, 3]])).logits.shape == (1, 3, 128)
        dev = "mps" if (getattr(torch.backends, "mps", None) and
                        torch.backends.mps.is_available()) else "cpu"
        with tempfile.TemporaryDirectory() as d:
            # an exported model (fewer neurons per layer, half precision) must save and load
            sd = m.state_dict()
            for li in range(2):
                pre = f"model.layers.{li}.mlp."
                sd[pre + "gate_proj.weight"] = sd[pre + "gate_proj.weight"][:16].clone()
                sd[pre + "up_proj.weight"] = sd[pre + "up_proj.weight"][:16].clone()
                sd[pre + "down_proj.weight"] = sd[pre + "down_proj.weight"][:, :16].clone()
            sd = {k: v.to(torch.bfloat16) for k, v in sd.items()}
            m.config.intermediate_size = 16
            m.save_pretrained(d, state_dict=sd)
            m2 = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, device_map=dev)
            with torch.no_grad():
                assert m2(torch.tensor([[1, 2, 3]], device=dev)).logits.shape == (1, 3, 128)
            del m2
            # the share image
            lay = map_layout(120, 80, 2, 64)
            pix = map_pixels(lay, *map_colors((torch.rand(2, 64) * 6).floor(), 5.0)[:2])
            im = Image.fromarray(pix.numpy())
            ImageDraw.Draw(im).text((2, 2), "ok", font=_pil_font(12, True), fill=(255, 255, 255))
            im.save(os.path.join(d, "share.png"))
        img = torch.zeros(8, 8, 3, dtype=torch.uint8)
        ppm = b"P6 8 8 255\n" + img.numpy().tobytes()
        for n in ("logo_32.png", "logo_64.png", "logo_84.png", "logo_124.png"):
            p = resource_path(os.path.join("assets", n))
            assert os.path.exists(p), f"missing {p}"
        try:
            r = tk.Tk()
            init_fonts(r)
            tk.PhotoImage(master=r, file=resource_path(os.path.join("assets", "logo_32.png")))
            tk.PhotoImage(master=r, data=ppm, format="PPM")
            c = tk.Canvas(r)
            c.create_text(10, 10, text="neuron", angle=90, font=F("small"))
            r.destroy()
            gui = "ok"
        except tk.TclError as ex:          # e.g. no display on a build server
            gui = f"no display ({ex})"
        print(f"CHECK OK  {APP_NAME} {APP_VERSION}  torch {torch.__version__}  "
              f"transformers {transformers.__version__}  tk {tk.TkVersion}  "
              f"exported save/load on {dev}: ok  gguf {md.version('gguf')}: ok  share image: ok"
              f"  window: {gui}", flush=True)
        return 0
    except Exception:
        traceback.print_exc()
        print("CHECK FAILED", flush=True)
        return 1


def main():
    import multiprocessing
    multiprocessing.freeze_support()
    _setup_packaged_io()
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None,
                    help=f"Hugging Face model id or local folder (default {DEFAULT_MODEL})")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--precision", default="auto", choices=["auto", "full", "half"],
                    help="auto = half precision for models of 2.5B+ parameters")
    ap.add_argument("--top-k", type=int, default=8, help="neurons shown per answer")
    ap.add_argument("--selftest", action="store_true", help="quick test without the window")
    ap.add_argument("--check", action="store_true",
                    help="offline check that the packaged app works (exit code 0 = OK)")
    args, _unknown = ap.parse_known_args()
    if args.check:
        sys.exit(package_check())
    if args.selftest:
        args.model = args.model or DEFAULT_MODEL
        selftest(args)
        return
    # Never download on launch: reopen the last model only if it is already on this computer.
    missing = None
    if args.model:
        initial, local = args.model, model_is_local(args.model)
    else:
        initial = GorillaPunchApp.load_cfg().get("model")
        local = model_is_local(initial)
        if initial and not local:
            initial, missing = None, initial
    root = tk.Tk(className="GorillaPunch")
    try:
        icon = tk.PhotoImage(file=resource_path(os.path.join("assets", "icon.png")))
        root.iconphoto(True, icon)
        root._icon = icon
    except tk.TclError:
        pass
    GorillaPunchApp(root, Engine(None, args.device, args.top_k, args.precision),
                    initial=initial, initial_local=local, missing=missing)
    root.mainloop()


if __name__ == "__main__":
    main()
