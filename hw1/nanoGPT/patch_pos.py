import re

# ---- model.py ----
m = open("model.py").read()

# 1. GPTConfig 增加 pos_type 和 rope_base
m = re.sub(r"(\n    mlp_type: str = [^\n]*\n)",
           r"\1    pos_type: str = 'learned'  # 'learned', 'none' (NoPE), or 'rope'\n"
           r"    rope_base: float = 10000.0\n", m, count=1)
assert "pos_type: str" in m

# 2. 定义 apply_rope（放在 CausalSelfAttention 之前）
anchor = "class CausalSelfAttention(nn.Module):"
assert anchor in m
m = m.replace(anchor, '''def apply_rope(x, cos, sin):
    """ x: (B, nh, T, hs). Rotate the pairs (x_i, x_{i+hs/2}) by angle pos * theta_i """
    T, half = x.size(-2), x.size(-1) // 2
    cos, sin = cos[:T].type_as(x), sin[:T].type_as(x)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

''' + anchor, 1)

# 3. 在注意力模块里预先算好 cos/sin
anchor = "self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')"
assert anchor in m
m = m.replace(anchor, anchor + '''
        self.pos_type = config.pos_type
        if self.pos_type == 'rope':
            hs = config.n_embd // config.n_head
            inv_freq = 1.0 / (config.rope_base ** (torch.arange(0, hs, 2).float() / hs))
            freqs = torch.outer(torch.arange(config.block_size).float(), inv_freq)  # (T, hs/2)
            self.register_buffer("rope_cos", freqs.cos(), persistent=False)
            self.register_buffer("rope_sin", freqs.sin(), persistent=False)''', 1)

# 4. 在 q、k、v 变形之后、计算注意力之前，对 q 和 k 做旋转
m, n = re.subn(r"(\n(\s*)v = v\.view\(B, T, self\.n_head, C // self\.n_head\)\.transpose\(1, 2\)[^\n]*\n)",
               r"\1\2if self.pos_type == 'rope':\n\2    q = apply_rope(q, self.rope_cos, self.rope_sin)\n"
               r"\2    k = apply_rope(k, self.rope_cos, self.rope_sin)\n", m, count=1)
assert n == 1

# 5. 输入层：只有 learned 时才加位置嵌入
old = "x = self.transformer.drop(tok_emb + pos_emb)"
assert old in m
m = m.replace(old, "x = self.transformer.drop(tok_emb + pos_emb if self.config.pos_type == 'learned' else tok_emb)", 1)
open("model.py", "w").write(m)
print("model.py: added NoPE / RoPE")

# ---- train.py ----
t = open("train.py").read()
t = re.sub(r"(\nmlp_type = [^\n]*\n)", r"\1pos_type = 'learned'\n", t, count=1)
old = "mlp_type=mlp_type)"
assert old in t
t = t.replace(old, "mlp_type=mlp_type, pos_type=pos_type)", 1)
open("train.py", "w").write(t)
print("train.py: added pos_type")
