from tokenizers import Tokenizer

import json
import struct
import numpy as np 
import math

def read_header(path):
    with open(path, "rb") as f:
        # 2. Read header len, n
        n = struct.unpack("<Q", f.read(8))[0]
        # 3. Read the actual headers
        header = json.loads(f.read(n))
    # 4. You dont need file metadata
    header.pop("__metadata__", None)
    return header, n

def load_tensor(path, header, header_len, layer): 
    info = header[layer]
    start, end = info["data_offsets"]
    size = end - start
    
    with open(path, "rb") as f:
        f.seek(8+header_len+start)
        raw = np.frombuffer(f.read(size), dtype=np.uint16)
    # Because numpy requires it
    floats = (raw.astype(np.uint32) << 16).view(np.float32)
    return floats.reshape(info["shape"])

def rmsnorm(x, w, eps=1e-5):
    rms = np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps) 
    return x / rms * w                                          

def rope_frequencies(head_dim=128, theta=500000.0, factor=32.0,
                     low_freq_factor=1.0, high_freq_factor=4.0, old_ctx=8192):
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2) / head_dim))

    wavelen = 2 * math.pi / freqs
    low_wavelen = old_ctx / low_freq_factor
    high_wavelen = old_ctx / high_freq_factor
    smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    mid = (1 - smooth) * freqs / factor + smooth * freqs
    freqs = np.where(wavelen < high_wavelen, freqs,
                     np.where(wavelen > low_wavelen, freqs / factor, mid))
    return freqs.astype(np.float32)                        

def apply_rope(x, positions, freqs):
    angles = np.outer(positions, freqs)                    
    cos = np.cos(angles)[:, None, :]                       
    sin = np.sin(angles)[:, None, :]

    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]

    return np.concatenate([x1 * cos - x2 * sin,
                           x2 * cos + x1 * sin], axis=-1)

# Weights are split across 2 files; the index says which file has each tensor
D = "models/Llama-3.2-3B-Instruct/"
index = json.load(open(D + "model.safetensors.index.json"))["weight_map"]
headers = {}

def get(name):
    file = D + index[name]
    if file not in headers:
        headers[file] = read_header(file)   # read each file's header only once
    header, n = headers[file]
    return load_tensor(file, header, n, name)

def answer(prompt):
    # 1. Tokenize and get token id
    tok = Tokenizer.from_file("models/Llama-3.2-3B-Instruct/tokenizer.json")
    ids = tok.encode(prompt).ids

    # 5. Headers are now read by get(), from whichever file holds the tensor

    # 6. Then build the embedding table
    embed = get("model.embed_tokens.weight")

    x = embed[ids]

    # Run the same steps for every layer, each with its own weights
    for L in range(28):
        w = get(f"model.layers.{L}.input_layernorm.weight") # size = [3072]

        # 7. Normalize the values
        h = rmsnorm(x, w)

        # 8. Attention mechanism. to see how the previous words impact the current word
        p = f"model.layers.{L}.self_attn."
        Wq = get(p + "q_proj.weight")
        Wk = get(p + "k_proj.weight")
        Wv = get(p + "v_proj.weight")

        q = h @ Wq.T
        k = h @ Wk.T
        v = h @ Wv.T
        if L == 0:
            print(q.shape, k.shape, v.shape)

        # 9. Applying RoPE
        T = len(ids)
        q = q.reshape(T, 24, 128)
        k = k.reshape(T, 8, 128)
        v = v.reshape(T, 8, 128)

        positions = np.arange(T)
        freqs = rope_frequencies()
        q = apply_rope(q, positions, freqs)
        k = apply_rope(k, positions, freqs)

        # 10. Attention scores
        k = np.repeat(k, 3, axis=1)                      # [T, 24, 128]
        v = np.repeat(v, 3, axis=1)

        # Score: dot product of every q with every k, per head
        scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(128)   # [24, T, T]

        # Words can't look at future words
        mask = np.triu(np.ones((T, T)), k=1) == 1
        scores[:, mask] = -np.inf

        # Softmax: turn scores into percentages per row
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        scores = scores / scores.sum(axis=-1, keepdims=True)

        # Blend the v's by those percentages
        out = np.einsum("hts,shd->thd", scores, v)       # [T, 24, 128]
        if L == 0:
            print(out.shape)

        # 11. Combine heads: 24 × 128 → 3072 per word
        out = out.reshape(T, 3072)

        # Mix the heads' results together
        Wo = get(p + "o_proj.weight")   # [3072, 3072]
        attn = out @ Wo.T

        # Add back: adjust x instead of replacing it
        x = x + attn

        if L == 0:
            words = [tok.id_to_token(i) for i in ids]
            avg = scores.mean(axis=0)[-1]
            for word, pct in zip(words, avg):
                print(f"{word:12} {pct:.0%}")

        # 12. RMSNorm again, with a different weight
        m = f"model.layers.{L}."
        w2 = get(m + "post_attention_layernorm.weight")
        h = rmsnorm(x, w2)

        # 13. MLP: expand to 8192, filter, shrink back to 3072
        Wg = get(m + "mlp.gate_proj.weight")   # [8192, 3072]
        Wu = get(m + "mlp.up_proj.weight")     # [8192, 3072]
        Wd = get(m + "mlp.down_proj.weight")   # [3072, 8192]

        g = h @ Wg.T
        u = h @ Wu.T
        silu = g / (1 + np.exp(-g))            # gate: near 0 for negatives, passes positives
        mlp = (silu * u) @ Wd.T

        # Add back
        x = x + mlp

    # 14. Final norm, then compare the last word's vector to every token's embedding
    x = rmsnorm(x, get("model.norm.weight"))
    logits = x[-1] @ embed.T                 # [128256], one score per token
    next_id = int(np.argmax(logits))
    print(tok.decode([next_id]))

if __name__ == "__main__":
    prompt = input()
    answer(prompt)