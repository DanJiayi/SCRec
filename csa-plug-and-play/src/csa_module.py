import torch
import torch.nn as nn


class CSAModule(nn.Module):
    """
    Contrastive + Semantic + Alignment Module
    Plug-and-play for TIGER / T5 / GPT style models

    Only the gated text/ID fusion is kept; the InfoNCE contrastive and
    hyperbolic manifold alignment losses have been removed, so `forward`
    returns the fused item representation with an empty loss dict.
    """

    def __init__(
        self,
        hidden_dim,
        text_embeddings,
        dataset,
        n_codebook=None,
        code_weight_tau=1.0,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        # `text_embeddings` is item-level text embedding, typically of
        # dimension different from `hidden_dim` (e.g., 768 vs T5 d_model).
        # We record its original dimension and project it to `hidden_dim`
        # inside `text_mlp`.
        self.text_embeddings = text_embeddings
        self.text_dim = text_embeddings.shape[1]
        self.dataset = dataset

        # fusion
        self.text_mlp = nn.Linear(self.text_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

        # Optional learnable weights for aggregating code-level embeddings
        # into item-level ID embeddings (length = number of semantic codes).
        self.n_codebook = n_codebook
        self.code_weight_tau = code_weight_tau
        if n_codebook is not None:
            # Use text embeddings to dynamically generate per-code weights
            self.code_weight_fc = nn.Linear(self.text_dim, n_codebook)
        else:
            self.code_weight_fc = None

        self._text_embeddings_device_cache = {}

    # ---------------- forward ----------------

    def get_code_weights(self, batch, device):
        """
        Compute dynamic per-code weights from text embeddings.
        Returns a tensor of shape (B, S, L) where:
          B = batch size, S = sequence length, L = n_codebook.
        """
        if self.n_codebook is None or self.code_weight_fc is None:
            return None

        item_ids = batch["input_ids"].to(device)  # (B, S)

        device_key = str(device)
        if device_key not in self._text_embeddings_device_cache:
            self._text_embeddings_device_cache[device_key] = self.text_embeddings.to(device)

        text_emb = self._text_embeddings_device_cache[device_key][item_ids]  # (B, S, text_dim)
        code_logits = self.code_weight_fc(text_emb)  # (B, S, L)
        weights = torch.softmax(code_logits / self.code_weight_tau, dim=-1)
        return weights

    def forward(self, id_embeddings, batch):

        device = id_embeddings.device

        # ========= text embedding =========

        item_ids = batch["input_ids"]

        device_key = str(device)
        if device_key not in self._text_embeddings_device_cache:
            self._text_embeddings_device_cache[device_key] = self.text_embeddings.to(device)

        text_emb = self._text_embeddings_device_cache[device_key][item_ids]
        e_sem = self.text_mlp(text_emb)

        # ========= gated fusion =========

        gate_inp = torch.cat([id_embeddings, e_sem], dim=-1)
        g = torch.sigmoid(self.gate(gate_inp))
        fused = g * id_embeddings + (1 - g) * e_sem

        return fused, {}
