import re

# ---- model.py ----
m = open("model.py").read()

# 1. GPTConfig 增加 n_kv_head
m = re.sub(r"(\n    rope_base: float = [^\n]*\n)",
           r"\1    n_kv_head: int = 0  # 0 = same as n_head (MHA); smaller = GQA\n", m, count=1)
assert "n_kv_head: int" in m

# 2. __init__: c_attn 输出维度改为 n_embd + 2 * n_kv_head * head_size
old = "self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)"
assert old in m
m = m.replace(old, '''self.n_kv_head = config.n_kv_head or config.n_head
        assert config.n_head % self.n_kv_head == 0
        kv_dim = self.n_kv_head * (config.n_embd // config.n_head)
        self.c_attn = nn.Linear(config.n_embd, config.n_embd + 2 * kv_dim, bias=config.bias)''', 1)

# 3. forward: 按新的维度切分 q, k, v
m, n = re.subn(r"q, k, v\s*=\s*self\.c_attn\(x\)\.split\(self\.n_embd, dim=2\)",
               "hs = C // self.n_head\n        q, k, v = self.c_attn(x).split("
               "[self.n_embd, self.n_kv_head * hs, self.n_kv_head * hs], dim=2)", m, count=1)
assert n == 1
m, n = re.subn(r"k = k\.view\(B, T, self\.n_head, C // self\.n_head\)",
               "k = k.view(B, T, self.n_kv_head, hs)", m, count=1); assert n == 1
m, n = re.subn(r"v = v\.view\(B, T, self\.n_head, C // self\.n_head\)",
               "v = v.view(B, T, self.n_kv_head, hs)", m, count=1); assert n == 1

# 4. 计算注意力之前，把 k, v 复制到 n_head 个头（每组内共享）
m, n = re.subn(r"\n(\s*)if self\.flash:",
               r"\n\1if self.n_kv_head != self.n_head:\n"
               r"\1    rep = self.n_head // self.n_kv_head\n"
               r"\1    k = k.repeat_interleave(rep, dim=1)  # (B, nh, T, hs)\n"
               r"\1    v = v.repeat_interleave(rep, dim=1)\n"
               r"\1if self.flash:", m, count=1)
assert n == 1
open("model.py", "w").write(m)
print("model.py: added GQA")

# ---- train.py ----
t = open("train.py").read()
t = re.sub(r"(\npos_type = [^\n]*\n)", r"\1n_kv_head = 0\n", t, count=1)
old = "pos_type=pos_type)"
assert old in t
t = t.replace(old, "pos_type=pos_type, n_kv_head=n_kv_head)", 1)
open("train.py", "w").write(t)
print("train.py: added n_kv_head")
