from tokenizers import Tokenizer

import json
import struct
import numpy as np 
import math
import ctypes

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
    
    # Memory-map the raw BF16 bytes: nothing is read until it's used,
    # and macOS can drop the pages again instead of swapping
    raw = np.memmap(path, dtype=np.uint16, mode="r",
                    offset=8 + header_len + start, shape=(size // 2,))
    return raw.reshape(info["shape"])

def bf16_to_f32(raw):
    # numpy has no BF16 math, so convert right before use and let it be freed after
    return (raw.astype(np.uint32) << 16).view(np.float32)

# C kernel (kernels/matmul_bf16.c): multiplies by BF16 weights directly, no float32 copy
_lib = ctypes.CDLL("kernels/libmatmul_bf16.dylib")
_lib.matmul_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3

def mm(x, W):
    # Same as x @ W.T, but W stays raw BF16 [out, in]
    x = np.ascontiguousarray(x, dtype=np.float32)
    T, n_in = x.shape
    y = np.empty((T, W.shape[0]), dtype=np.float32)
    _lib.matmul_bf16(x.ctypes.data, W.ctypes.data, y.ctypes.data, T, n_in, W.shape[0])
    return y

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

def load_model():
    # Runs once at startup: tokenizer + every weight, kept as raw BF16 (6 GB, not 12 GB)
    tok = Tokenizer.from_file(D + "tokenizer.json")
    headers = {}
    weights = {}
    for name, fname in index.items():
        file = D + fname
        if file not in headers:
            headers[file] = read_header(file)   # read each file's header only once
        header, n = headers[file]
        weights[name] = load_tensor(file, header, n, name)
    return {"tok": tok, "weights": weights}

def get(model, name):
    # Hand out a float32 copy for the math; it's freed once the layer is done
    return bf16_to_f32(model["weights"][name])

def answer(ids, model, cache, start):
    # ids: only the NEW tokens (whole prompt on prefill, then 1 token per decode step)
    # cache: {layer: (k, v)} saved from earlier calls; start: tokens already in the cache

    # 5. Headers and weights were loaded once in load_model()

    # 6. Then look up the embedding rows (convert only these T rows, not the whole table)
    embed = model["weights"]["model.embed_tokens.weight"]   # raw BF16 [128256, 3072]
    x = bf16_to_f32(embed[ids])
    # Run the same steps for every layer, each with its own weights
    for L in range(28):
        w = get(model, f"model.layers.{L}.input_layernorm.weight") # size = [3072]

        # 7. Normalize the values
        h = rmsnorm(x, w)

        # 8. Attention mechanism. to see how the previous words impact the current word
        p = f"model.layers.{L}.self_attn."
        Wq = model["weights"][p + "q_proj.weight"]
        Wk = model["weights"][p + "k_proj.weight"]
        Wv = model["weights"][p + "v_proj.weight"]

        q = mm(h, Wq)
        k = mm(h, Wk)
        v = mm(h, Wv)
        # if L == 0:
        #     print(q.shape, k.shape, v.shape)

        # 9. Applying RoPE
        T = len(ids)
        q = q.reshape(T, 24, 128)
        k = k.reshape(T, 8, 128)
        v = v.reshape(T, 8, 128)

        positions = np.arange(start, start + T)   # real positions, continuing after the cache
        freqs = rope_frequencies()
        q = apply_rope(q, positions, freqs)
        k = apply_rope(k, positions, freqs)

        # 10. KV cache: add the new tokens' k, v (after RoPE, before repeat) to this layer's saved ones
        if L in cache:
            k = np.concatenate([cache[L][0], k], axis=0)   # [start+T, 8, 128]
            v = np.concatenate([cache[L][1], v], axis=0)
        cache[L] = (k, v)

        # Attention scores
        k = np.repeat(k, 3, axis=1)                      # [T, 24, 128]
        v = np.repeat(v, 3, axis=1)

        # Score: dot product of every q with every k, per head
        scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(128)   # [24, T, start+T]

        # Words can't look at future words
        # A key is "future" if its position is after the query's position
        mask = np.arange(start + T)[None, :] > positions[:, None]
        scores[:, mask] = -np.inf

        # Softmax: turn scores into percentages per row
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        scores = scores / scores.sum(axis=-1, keepdims=True)

        # Blend the v's by those percentages
        out = np.einsum("hts,shd->thd", scores, v)       # [T, 24, 128]

        # 11. Combine heads: 24 × 128 → 3072 per word
        out = out.reshape(T, 3072)

        # Mix the heads' results together
        Wo = model["weights"][p + "o_proj.weight"]   # [3072, 3072]
        attn = mm(out, Wo)

        # Add back: adjust x instead of replacing it
        x = x + attn

        # 12. RMSNorm again, with a different weight
        m = f"model.layers.{L}."
        w2 = get(model, m + "post_attention_layernorm.weight")
        h = rmsnorm(x, w2)

        # 13. MLP: expand to 8192, filter, shrink back to 3072
        Wg = model["weights"][m + "mlp.gate_proj.weight"]   # [8192, 3072]
        Wu = model["weights"][m + "mlp.up_proj.weight"]     # [8192, 3072]
        Wd = model["weights"][m + "mlp.down_proj.weight"]   # [3072, 8192]

        g = mm(h, Wg)
        u = mm(h, Wu)
        silu = g / (1 + np.exp(-g))            # gate: near 0 for negatives, passes positives
        mlp = mm(silu * u, Wd)

        # Add back
        x = x + mlp

    # 14. Final norm, then compare the last word's vector to every token's embedding
    x = rmsnorm(x, get(model, "model.norm.weight"))
    logits = mm(x[-1:], embed)[0]           # [128256], one score per token
    next_id = int(np.argmax(logits))
    return next_id

if __name__ == "__main__":
    model = load_model()    # once, not per prompt
    prompt = input()

    # 1. Tokenize and get token id
    tok = model["tok"]
    ids = tok.encode(prompt).ids

    token_limit = 250
    cache = {}

    # Prefill: run the whole prompt once, filling the cache
    next_id = answer(ids, model, cache, 0)
    start = len(ids)

    # Decode: one new token per step; the cache remembers everything before it
    i = 0
    while i < token_limit and next_id not in (128001, 128008, 128009):
        print(tok.decode([next_id]), end="", flush=True)
        next_id = answer([next_id], model, cache, start)
        start += 1
        i += 1