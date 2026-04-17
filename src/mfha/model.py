from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .utils import sigmoid, softmax


@dataclass
class LSTMCache:
    x: np.ndarray
    h_prev: np.ndarray
    c_prev: np.ndarray
    i: np.ndarray
    f: np.ndarray
    o: np.ndarray
    g: np.ndarray
    c: np.ndarray


class AttentionModule:
    def __init__(self, input_dim: int, attention_dim: int, rng: np.random.Generator, prefix: str) -> None:
        scale = 0.1
        self.params = {
            f"{prefix}.W": rng.normal(0.0, scale, size=(input_dim, attention_dim)),
            f"{prefix}.b": np.zeros(attention_dim, dtype=np.float64),
            f"{prefix}.u": rng.normal(0.0, scale, size=(attention_dim,)),
        }
        self.prefix = prefix

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        pre = x @ self.params[f"{self.prefix}.W"] + self.params[f"{self.prefix}.b"]
        state = np.tanh(pre)
        scores = state @ self.params[f"{self.prefix}.u"]
        alpha = softmax(scores, axis=0)
        context = np.sum(alpha[:, None] * x, axis=0)
        cache = {"x": x, "pre": pre, "state": state, "alpha": alpha}
        return context, cache

    def backward(self, grad_context: np.ndarray, cache: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        x = cache["x"]
        pre = cache["pre"]
        state = cache["state"]
        alpha = cache["alpha"]

        grad_x = alpha[:, None] * grad_context[None, :]
        grad_alpha = x @ grad_context
        dot = np.sum(grad_alpha * alpha)
        grad_scores = alpha * (grad_alpha - dot)

        grad_u = state.T @ grad_scores
        grad_state = grad_scores[:, None] * self.params[f"{self.prefix}.u"][None, :]
        grad_pre = grad_state * (1.0 - np.tanh(pre) ** 2)
        grad_W = x.T @ grad_pre
        grad_b = np.sum(grad_pre, axis=0)
        grad_x += grad_pre @ self.params[f"{self.prefix}.W"].T

        grads = {
            f"{self.prefix}.W": grad_W,
            f"{self.prefix}.b": grad_b,
            f"{self.prefix}.u": grad_u,
        }
        return grad_x, grads


class HierarchicalAttentionMFHA:
    def __init__(self, config: Dict, rng: np.random.Generator) -> None:
        data_cfg = config["data"]
        model_cfg = config["model"]

        vocab_size = data_cfg["vocab_size"]
        embed_dim = model_cfg["embedding_dim"]
        hidden_per_dir = model_cfg["hidden_dim_per_direction"]
        fused_dim = hidden_per_dir * 2
        image_input_dim = data_cfg["region_dim"]
        image_proj_dim = model_cfg["image_projection_dim"]
        if image_proj_dim != fused_dim:
            raise ValueError("image_projection_dim must match 2 * hidden_dim_per_direction")

        scale = 0.08
        self.params: Dict[str, np.ndarray] = {
            "embedding": rng.normal(0.0, scale, size=(vocab_size, embed_dim)),
            "text_fw.W_x": rng.normal(0.0, scale, size=(embed_dim, hidden_per_dir * 4)),
            "text_fw.W_h": rng.normal(0.0, scale, size=(hidden_per_dir, hidden_per_dir * 4)),
            "text_fw.b": np.zeros(hidden_per_dir * 4, dtype=np.float64),
            "text_bw.W_x": rng.normal(0.0, scale, size=(embed_dim, hidden_per_dir * 4)),
            "text_bw.W_h": rng.normal(0.0, scale, size=(hidden_per_dir, hidden_per_dir * 4)),
            "text_bw.b": np.zeros(hidden_per_dir * 4, dtype=np.float64),
            "image.W": rng.normal(0.0, scale, size=(image_input_dim, fused_dim)),
            "image.b": np.zeros(fused_dim, dtype=np.float64),
            "classifier.W": rng.normal(0.0, scale, size=(fused_dim, data_cfg["num_classes"])),
            "classifier.b": np.zeros(data_cfg["num_classes"], dtype=np.float64),
        }

        self.text_attention = AttentionModule(fused_dim, model_cfg["attention_dim"], rng, "attn.text")
        self.image_attention = AttentionModule(fused_dim, model_cfg["attention_dim"], rng, "attn.image")
        self.fusion_attention = AttentionModule(fused_dim, model_cfg["attention_dim"], rng, "attn.fusion")
        self.params.update(self.text_attention.params)
        self.params.update(self.image_attention.params)
        self.params.update(self.fusion_attention.params)

        self.hidden_per_dir = hidden_per_dir
        self.image_regions = data_cfg["image_regions"]
        self.region_dim = data_cfg["region_dim"]

    def _lstm_forward(
        self,
        x_seq: np.ndarray,
        w_x: np.ndarray,
        w_h: np.ndarray,
        b: np.ndarray,
    ) -> Tuple[np.ndarray, List[LSTMCache]]:
        seq_len = x_seq.shape[0]
        hidden_dim = w_h.shape[0]
        outputs = np.zeros((seq_len, hidden_dim), dtype=np.float64)
        caches: List[LSTMCache] = []
        h_prev = np.zeros(hidden_dim, dtype=np.float64)
        c_prev = np.zeros(hidden_dim, dtype=np.float64)

        for t in range(seq_len):
            gates = x_seq[t] @ w_x + h_prev @ w_h + b
            i, f, o, g = np.split(gates, 4)
            i = sigmoid(i)
            f = sigmoid(f)
            o = sigmoid(o)
            g = np.tanh(g)
            c = f * c_prev + i * g
            h = o * np.tanh(c)
            outputs[t] = h
            caches.append(LSTMCache(x_seq[t], h_prev, c_prev, i, f, o, g, c))
            h_prev = h
            c_prev = c
        return outputs, caches

    def _lstm_backward(
        self,
        grad_h_seq: np.ndarray,
        caches: List[LSTMCache],
        w_x: np.ndarray,
        w_h: np.ndarray,
        prefix: str,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        seq_len = grad_h_seq.shape[0]
        hidden_dim = w_h.shape[0]
        input_dim = w_x.shape[0]
        grad_x_seq = np.zeros((seq_len, input_dim), dtype=np.float64)
        grad_w_x = np.zeros_like(w_x)
        grad_w_h = np.zeros_like(w_h)
        grad_b = np.zeros(hidden_dim * 4, dtype=np.float64)

        grad_h_next = np.zeros(hidden_dim, dtype=np.float64)
        grad_c_next = np.zeros(hidden_dim, dtype=np.float64)

        for t in reversed(range(seq_len)):
            cache = caches[t]
            c = cache.c
            tanh_c = np.tanh(c)
            grad_h = grad_h_seq[t] + grad_h_next
            grad_o = grad_h * tanh_c
            grad_c = grad_h * cache.o * (1.0 - tanh_c * tanh_c) + grad_c_next
            grad_f = grad_c * cache.c_prev
            grad_i = grad_c * cache.g
            grad_g = grad_c * cache.i

            grad_c_next = grad_c * cache.f

            grad_i_input = grad_i * cache.i * (1.0 - cache.i)
            grad_f_input = grad_f * cache.f * (1.0 - cache.f)
            grad_o_input = grad_o * cache.o * (1.0 - cache.o)
            grad_g_input = grad_g * (1.0 - cache.g * cache.g)
            grad_gates = np.concatenate([grad_i_input, grad_f_input, grad_o_input, grad_g_input], axis=0)

            grad_w_x += np.outer(cache.x, grad_gates)
            grad_w_h += np.outer(cache.h_prev, grad_gates)
            grad_b += grad_gates
            grad_x_seq[t] = grad_gates @ w_x.T
            grad_h_next = grad_gates @ w_h.T

        grads = {
            f"{prefix}.W_x": grad_w_x,
            f"{prefix}.W_h": grad_w_h,
            f"{prefix}.b": grad_b,
        }
        return grad_x_seq, grads

    def forward_single(self, tokens: np.ndarray, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        embeddings = self.params["embedding"][tokens]

        fw_out, fw_cache = self._lstm_forward(
            embeddings,
            self.params["text_fw.W_x"],
            self.params["text_fw.W_h"],
            self.params["text_fw.b"],
        )

        reversed_embeddings = embeddings[::-1]
        bw_reversed_out, bw_cache = self._lstm_forward(
            reversed_embeddings,
            self.params["text_bw.W_x"],
            self.params["text_bw.W_h"],
            self.params["text_bw.b"],
        )
        bw_out = bw_reversed_out[::-1]
        text_hidden = np.concatenate([fw_out, bw_out], axis=1)
        z_text, text_attn_cache = self.text_attention.forward(text_hidden)

        regions = image.reshape(self.image_regions, self.region_dim)
        image_hidden = regions @ self.params["image.W"] + self.params["image.b"]
        z_image, image_attn_cache = self.image_attention.forward(image_hidden)

        fusion_inputs = np.stack([z_text, z_image], axis=0)
        z_fused, fusion_attn_cache = self.fusion_attention.forward(fusion_inputs)
        logits = z_fused @ self.params["classifier.W"] + self.params["classifier.b"]

        cache = {
            "tokens": tokens,
            "embeddings": embeddings,
            "fw_cache": fw_cache,
            "bw_cache": bw_cache,
            "text_hidden": text_hidden,
            "text_attn_cache": text_attn_cache,
            "regions": regions,
            "image_hidden": image_hidden,
            "image_attn_cache": image_attn_cache,
            "fusion_inputs": fusion_inputs,
            "fusion_attn_cache": fusion_attn_cache,
            "z_fused": z_fused,
        }
        return logits, cache

    def backward_single(self, grad_logits: np.ndarray, cache: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        grads = {name: np.zeros_like(value) for name, value in self.params.items()}

        grads["classifier.W"] += np.outer(cache["z_fused"], grad_logits)
        grads["classifier.b"] += grad_logits
        grad_z_fused = self.params["classifier.W"] @ grad_logits

        grad_fusion_inputs, fusion_grads = self.fusion_attention.backward(grad_z_fused, cache["fusion_attn_cache"])
        for key, value in fusion_grads.items():
            grads[key] += value

        grad_z_text = grad_fusion_inputs[0]
        grad_z_image = grad_fusion_inputs[1]

        grad_text_hidden, text_grads = self.text_attention.backward(grad_z_text, cache["text_attn_cache"])
        for key, value in text_grads.items():
            grads[key] += value

        grad_fw_hidden = grad_text_hidden[:, : self.hidden_per_dir]
        grad_bw_hidden = grad_text_hidden[:, self.hidden_per_dir :]

        grad_fw_embeddings, fw_grads = self._lstm_backward(
            grad_fw_hidden,
            cache["fw_cache"],
            self.params["text_fw.W_x"],
            self.params["text_fw.W_h"],
            "text_fw",
        )
        for key, value in fw_grads.items():
            grads[key] += value

        grad_bw_reversed_embeddings, bw_grads = self._lstm_backward(
            grad_bw_hidden[::-1],
            cache["bw_cache"],
            self.params["text_bw.W_x"],
            self.params["text_bw.W_h"],
            "text_bw",
        )
        for key, value in bw_grads.items():
            grads[key] += value

        grad_embeddings = grad_fw_embeddings + grad_bw_reversed_embeddings[::-1]
        for token_idx, token in enumerate(cache["tokens"]):
            grads["embedding"][token] += grad_embeddings[token_idx]

        grad_image_hidden, image_grads = self.image_attention.backward(grad_z_image, cache["image_attn_cache"])
        for key, value in image_grads.items():
            grads[key] += value
        grads["image.W"] += cache["regions"].T @ grad_image_hidden
        grads["image.b"] += np.sum(grad_image_hidden, axis=0)

        return grads

    def forward_batch(self, tokens: np.ndarray, images: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, np.ndarray]]]:
        logits = []
        caches: List[Dict[str, np.ndarray]] = []
        for idx in range(tokens.shape[0]):
            sample_logits, sample_cache = self.forward_single(tokens[idx], images[idx])
            logits.append(sample_logits)
            caches.append(sample_cache)
        return np.vstack(logits), caches

    def backward_batch(self, grad_logits: np.ndarray, caches: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        grads = {name: np.zeros_like(value) for name, value in self.params.items()}
        for idx, sample_cache in enumerate(caches):
            sample_grads = self.backward_single(grad_logits[idx], sample_cache)
            for key, value in sample_grads.items():
                grads[key] += value
        return grads


class AdamOptimizer:
    def __init__(self, params: Dict[str, np.ndarray], learning_rate: float, weight_decay: float) -> None:
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8
        self.step_count = 0
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        self.step_count += 1
        updates: Dict[str, np.ndarray] = {}
        for name in params:
            grad = grads[name] + self.weight_decay * params[name]
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[name] / (1.0 - self.beta1 ** self.step_count)
            v_hat = self.v[name] / (1.0 - self.beta2 ** self.step_count)
            update = self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)
            params[name] -= update
            updates[name] = update
        return updates

