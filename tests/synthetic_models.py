"""Small, deterministic synthetic checkpoints that run the real onboarding, evidence and composition code.

`build(root, ...)` writes a pinned candidate folder in the 6C/6D format (config, card, repo_info, tensor header
inventory, manifest) and collects its evidence with the real collector (tools/claim_sources.py), through a fake
network that serves those files, the Transformers repository listing and a synthetic modeling file. The modeling
file is source text in the shape of a Transformers decoder; like every downloaded implementation it is only ever
parsed, never imported or run. Nothing in the validation, ledger, trace or composition path is mocked.

Every name is under the reserved `synthetic-lab` namespace, so no fixture can collide with a real checkpoint.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

ORG = "synthetic-lab"
TRANSFORMERS_SHA = "7" * 40

BASE_CONFIG = {
    "architectures": ["ToyForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": 64,
    "initializer_range": 0.02,
    "intermediate_size": 160,
    "max_position_embeddings": 4096,
    "mlp_bias": False,
    "num_attention_heads": 4,
    "num_hidden_layers": 3,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.99.0",
    "use_cache": True,
    "vocab_size": 512,
}


def tensors(cfg: dict, *, qk_norm: bool = False) -> dict:
    """The header inventory a Llama-shaped decoder with this config stores (BF16)."""
    h, n, f, v = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["intermediate_size"], cfg["vocab_size"]
    q, kv = cfg["num_attention_heads"] * cfg["head_dim"], cfg["num_key_value_heads"] * cfg["head_dim"]
    layer = {
        "input_layernorm.weight": [h],
        "post_attention_layernorm.weight": [h],
        "self_attn.q_proj.weight": [q, h],
        "self_attn.k_proj.weight": [kv, h],
        "self_attn.v_proj.weight": [kv, h],
        "self_attn.o_proj.weight": [h, q],
        "mlp.gate_proj.weight": [f, h],
        "mlp.up_proj.weight": [f, h],
        "mlp.down_proj.weight": [h, f],
    }
    if qk_norm:
        layer |= {"self_attn.q_norm.weight": [cfg["head_dim"]], "self_attn.k_norm.weight": [cfg["head_dim"]]}
    out = {"model.embed_tokens.weight": [v, h], "model.norm.weight": [h]}
    if not cfg.get("tie_word_embeddings"):
        out["lm_head.weight"] = [v, h]
    for i in range(n):
        out |= {f"model.layers.{i}.{k}": s for k, s in layer.items()}
    return {k: {"dtype": "BF16", "shape": s} for k, s in out.items()}


def modeling(prefix: str = "Toy", *, qk_norm: bool = False, variant: str = "reference") -> str:
    """Source text of a Transformers-shaped decoder. `variant` breaks exactly one structural property."""
    q_norm_init = (
        f"        self.q_norm = {prefix}RMSNorm(self.head_dim, eps=config.rms_norm_eps)\n"
        f"        self.k_norm = {prefix}RMSNorm(self.head_dim, eps=config.rms_norm_eps)\n"
    )
    if variant == "extra_norm":  # a plain composition must refuse attention that builds extra modules
        q_norm_init = (
            f"        self.q_norm = {prefix}RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
            f"        self.k_norm = {prefix}RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
        )
    q = "self.q_norm(self.q_proj(hidden_states).view(shape))" if qk_norm else "self.q_proj(hidden_states).view(shape)"
    k = "self.k_norm(self.k_proj(hidden_states).view(shape))" if qk_norm else "self.k_proj(hidden_states).view(shape)"
    rope = "        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)\n"
    cache = (
        "        if cache is not None:\n"
        "            key_states, value_states = cache.update(key_states, value_states, self.layer_idx)\n"
    )
    attend = "        attn_output = eager_attention_forward(self, query_states, key_states, value_states, mask)\n"
    out = "        return self.o_proj(attn_output.reshape(*input_shape, -1))\n"
    attention_body = rope + cache + attend + out
    if variant == "no_cache":
        attention_body = rope + attend + out
    elif variant == "cache_before_rope":
        attention_body = cache + rope + attend + out
    elif variant == "output_before_cache":
        attention_body = (
            rope + attend + "        attn_output = self.o_proj(attn_output)\n" + cache + "        return attn_output\n"
        )
    q_line = f"        query_states = {q}.transpose(1, 2)\n"
    if variant == "projection_in_helper":  # q_proj is only called from a helper method, never from forward
        q_line = "        query_states = self.project_queries(hidden_states, shape)\n"
    decoder_forward = (
        "        residual = hidden_states\n"
        "        hidden_states = self.input_layernorm(hidden_states)\n"
        "        hidden_states = self.self_attn(hidden_states, position_embeddings, mask, cache)\n"
        "        hidden_states = residual + hidden_states\n"
        "        residual = hidden_states\n"
        "        hidden_states = self.post_attention_layernorm(hidden_states)\n"
        "        hidden_states = self.mlp(hidden_states)\n"
        "        hidden_states = residual + hidden_states\n"
        "        return hidden_states\n"
    )
    if variant == "post_norm":  # norms after each block instead of before
        decoder_forward = (
            "        residual = hidden_states\n"
            "        hidden_states = self.self_attn(hidden_states, position_embeddings, mask, cache)\n"
            "        hidden_states = self.input_layernorm(hidden_states)\n"
            "        hidden_states = residual + hidden_states\n"
            "        residual = hidden_states\n"
            "        hidden_states = self.mlp(hidden_states)\n"
            "        hidden_states = self.post_attention_layernorm(hidden_states)\n"
            "        hidden_states = residual + hidden_states\n"
            "        return hidden_states\n"
        )
    elif variant == "no_residual":
        decoder_forward = (
            "        hidden_states = self.input_layernorm(hidden_states)\n"
            "        hidden_states = self.self_attn(hidden_states, position_embeddings, mask, cache)\n"
            "        hidden_states = self.post_attention_layernorm(hidden_states)\n"
            "        hidden_states = self.mlp(hidden_states)\n"
            "        return hidden_states\n"
        )
    unused = ""
    if variant == "projection_in_helper":
        unused = (
            "    def project_queries(self, hidden_states, shape):\n"
            "        return self.q_proj(hidden_states).view(shape).transpose(1, 2)\n\n"
        )
    return (
        "# Synthetic Transformers-shaped decoder for ArchWatch tests. Parsed only; never imported or run.\n"
        "import torch\nfrom torch import nn\n\n\n"
        f"class {prefix}RMSNorm(nn.Module):\n"
        "    def __init__(self, hidden_size, eps=1e-6):\n"
        "        super().__init__()\n"
        "        self.weight = nn.Parameter(torch.ones(hidden_size))\n"
        "        self.variance_epsilon = eps\n\n"
        "    def forward(self, hidden_states):\n"
        "        variance = hidden_states.pow(2).mean(-1, keepdim=True)\n"
        "        return self.weight * hidden_states * torch.rsqrt(variance + self.variance_epsilon)\n\n\n"
        f"class {prefix}RotaryEmbedding(nn.Module):\n"
        "    def __init__(self, config):\n"
        "        super().__init__()\n"
        "        self.base = config.rope_theta\n\n"
        "    def forward(self, x, position_ids):\n"
        "        return torch.cos(position_ids), torch.sin(position_ids)\n\n\n"
        f"class {prefix}MLP(nn.Module):\n"
        "    def __init__(self, config):\n"
        "        super().__init__()\n"
        "        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)\n"
        "        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)\n"
        "        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)\n"
        "        self.act_fn = ACT2FN[config.hidden_act]\n\n"
        "    def forward(self, x):\n"
        "        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))\n\n\n"
        f"class {prefix}Attention(nn.Module):\n"
        "    def __init__(self, config, layer_idx):\n"
        "        super().__init__()\n"
        "        self.layer_idx = layer_idx\n"
        "        self.head_dim = config.head_dim\n"
        "        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)\n"
        "        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)\n"
        "        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)\n"
        "        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)\n"
        + (q_norm_init if qk_norm or variant == "extra_norm" else "")
        + "\n"
        + unused
        + "    def forward(self, hidden_states, position_embeddings, mask, cache=None):\n"
        "        input_shape = hidden_states.shape[:-1]\n"
        "        shape = (*input_shape, -1, self.head_dim)\n" + q_line + f"        key_states = {k}.transpose(1, 2)\n"
        "        value_states = self.v_proj(hidden_states).view(shape).transpose(1, 2)\n"
        "        cos, sin = position_embeddings\n" + attention_body + "\n\n"
        f"class {prefix}DecoderLayer(nn.Module):\n"
        "    def __init__(self, config, layer_idx):\n"
        "        super().__init__()\n"
        f"        self.self_attn = {prefix}Attention(config=config, layer_idx=layer_idx)\n"
        f"        self.mlp = {prefix}MLP(config)\n"
        f"        self.input_layernorm = {prefix}RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
        f"        self.post_attention_layernorm = {prefix}RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n\n"
        "    def forward(self, hidden_states, position_embeddings=None, mask=None, cache=None):\n"
        + decoder_forward
        + "\n\n"
        f"class {prefix}Model(nn.Module):\n"
        "    def __init__(self, config):\n"
        "        super().__init__()\n"
        "        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)\n"
        f"        self.layers = nn.ModuleList([{prefix}DecoderLayer(config, i) for i in range(config.num_hidden_layers)])\n"
        f"        self.norm = {prefix}RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
        f"        self.rotary_emb = {prefix}RotaryEmbedding(config=config)\n\n"
        "    def forward(self, input_ids, position_ids, mask=None, cache=None):\n"
        "        hidden_states = self.embed_tokens(input_ids)\n"
        "        position_embeddings = self.rotary_emb(hidden_states, position_ids)\n"
        "        for decoder_layer in self.layers:\n"
        "            hidden_states = decoder_layer(hidden_states, position_embeddings, mask, cache)\n"
        "        return self.norm(hidden_states)\n\n\n"
        f"class {prefix}ForCausalLM(nn.Module):\n"
        "    def __init__(self, config):\n"
        "        super().__init__()\n"
        f"        self.model = {prefix}Model(config)\n"
        "        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)\n\n"
        "    def forward(self, input_ids, position_ids):\n"
        "        hidden_states = self.model(input_ids, position_ids)\n"
        "        return self.lm_head(hidden_states)\n"
    )


@dataclass
class Synthetic:
    mid: str
    rev: str
    folder: Path
    config: dict
    files: dict = field(default_factory=dict)


class Network:
    """The fake network the real collector reads from: the checkpoint's files, Transformers, nothing else."""

    def __init__(self, mid, rev, files, model_type, modeling_text):
        self.mid, self.rev, self.files = mid, rev, files
        self.path = f"src/transformers/models/{model_type}/modeling_{model_type}.py"
        self.modeling = modeling_text.encode() if modeling_text is not None else None

    def __call__(self, url, limit):
        import claim_sources as ce

        prefix = f"https://huggingface.co/{self.mid}/resolve/{self.rev}/"
        if url.startswith(prefix) and url[len(prefix) :] in self.files:
            return self.files[url[len(prefix) :]]
        api = "https://api.github.com/repos/huggingface/transformers"
        if url == api:
            return json.dumps({"default_branch": "main", "license": {"spdx_id": "Apache-2.0"}}).encode()
        if url.startswith(api + "/commits/"):
            return json.dumps({"sha": TRANSFORMERS_SHA}).encode()
        if url.startswith(f"{api}/git/trees/{TRANSFORMERS_SHA}"):
            tree = [{"path": self.path, "type": "blob"}] if self.modeling is not None else []
            return json.dumps({"tree": tree}).encode()
        if url == f"https://raw.githubusercontent.com/huggingface/transformers/{TRANSFORMERS_SHA}/{self.path}":
            return self.modeling
        raise ce.Unavailable("missing", f"HTTP 404 for {url}")


def build(root: Path, name: str, *, model_type: str = "toy_decoder", config: dict | None = None, drop: tuple = (),
          qk_norm: bool = False, inventory=None, mutate=None, variant: str = "reference", modeling_text: str | None = "",
          readme: str = "# Synthetic test model\n\nA tiny decoder used only by ArchWatch tests.\n") -> Synthetic:  # fmt: skip
    """A pinned, collected synthetic checkpoint under `root`; `mutate(inventory)` changes the stored tensors."""
    import claim_sources as ce
    import reader_candidate as rc

    cfg = {**BASE_CONFIG, "model_type": model_type, **(config or {})}
    for key in drop:
        cfg.pop(key, None)
    mid = f"{ORG}/{name}"
    rev = hashlib.sha1(f"{name}:{json.dumps(cfg, sort_keys=True)}:{variant}:{qk_norm}".encode()).hexdigest()
    folder = Path(root) / f"{mid.replace('/', '__')}@{rev}"
    folder.mkdir(parents=True)
    inv = inventory if inventory is not None else tensors(cfg, qk_norm=qk_norm)
    if mutate:
        mutate(inv)
    files = {"config.json": json.dumps(cfg, indent=2).encode() + b"\n", "README.md": readme.encode()}
    for fname, data in files.items():
        (folder / fname).write_bytes(data)
    info = {"sha": rev, "files": sorted([*files, "model.safetensors"]), "license": "mit",
            "created_at": "2026-01-01T00:00:00+00:00", "last_modified": "2026-01-01T00:00:00+00:00",
            "pipeline_tag": "text-generation", "tags": []}  # fmt: skip
    (folder / "repo_info.json").write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    (folder / "tensors.json.gz").write_bytes(gzip.compress(rc.inventory_bytes(inv), 9, mtime=0))
    (folder / "MANIFEST.json").write_text(json.dumps({"checkpoint": f"{mid}@{rev}", "files": {}}))
    ce.manifest(folder)
    text = modeling(qk_norm=qk_norm, variant=variant) if modeling_text == "" else modeling_text
    ce.collect(mid, rev, folder, get=Network(mid, rev, files, model_type, text))
    return Synthetic(mid, rev, folder, cfg, files)
