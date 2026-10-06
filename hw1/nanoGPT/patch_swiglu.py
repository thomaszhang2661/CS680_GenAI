import re

# ---- model.py ----
m = open("model.py").read()

# 1. GPTConfig 增加 mlp_type 字段
m = re.sub(r"(\n    norm_type: str = [^\n]*\n)",
           r"\1    mlp_type: str = 'gelu'  # 'gelu' or 'swiglu'\n", m, count=1)
assert "mlp_type: str" in m

# 2. 在 Block 类前面加入 SwiGLU MLP
anchor = "class Block(nn.Module):"
assert anchor in m
m = m.replace(anchor, '''class SwiGLUMLP(nn.Module):
    """ SwiGLU MLP: c_proj( silu(w1 x) * w3 x ), hidden = 8d/3 to match params """
    def __init__(self, config):
        super().__init__()
        d = config.n_embd
        h = int(8 * d / 3)
        h = 64 * ((h + 63) // 64)        # round up to a multiple of 64
        self.w1     = nn.Linear(d, h, bias=config.bias)   # gate
        self.w3     = nn.Linear(d, h, bias=config.bias)   # value
        self.c_proj = nn.Linear(h, d, bias=config.bias)   # name kept for scaled init
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = F.silu(self.w1(x)) * self.w3(x)
        x = self.c_proj(x)
        return self.dropout(x)

''' + anchor, 1)

# 3. Block 里根据 mlp_type 选择 MLP
old = "self.mlp = MLP(config)"
assert old in m
m = m.replace(old, "self.mlp = SwiGLUMLP(config) if config.mlp_type == 'swiglu' else MLP(config)", 1)
open("model.py", "w").write(m)
print("model.py: added SwiGLUMLP")

# ---- train.py ----
t = open("train.py").read()
t = re.sub(r"(\nnorm_type = [^\n]*\n)", r"\1mlp_type = 'gelu'\n", t, count=1)
old = "norm_type=norm_type)"
assert old in t
t = t.replace(old, "norm_type=norm_type, mlp_type=mlp_type)", 1)
open("train.py", "w").write(t)
print("train.py: added mlp_type")
