import re

# ---- model.py ----
m = open("model.py").read()

# 1. GPTConfig 增加 norm_type 字段
m = re.sub(r"(\n    bias: bool = True[^\n]*\n)",
           r"\1    norm_type: str = 'layernorm'  # 'layernorm' or 'rmsnorm'\n", m, count=1)

# 2. 在 LayerNorm 类后面加入 RMSNorm 和 make_norm
anchor = "return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)\n"
assert anchor in m
m = m.replace(anchor, anchor + '''
class RMSNorm(nn.Module):
    """ RMSNorm: no mean subtraction, no bias """
    def __init__(self, ndim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(ndim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight

def make_norm(config):
    if config.norm_type == 'rmsnorm':
        return RMSNorm(config.n_embd)
    return LayerNorm(config.n_embd, bias=config.bias)
''', 1)

# 3. 把 ln_1、ln_2、ln_f 三处都改成 make_norm
n = m.count("LayerNorm(config.n_embd, bias=config.bias)")
m = m.replace("    return LayerNorm(config.n_embd, bias=config.bias)", "    return __KEEP__")
m = m.replace("LayerNorm(config.n_embd, bias=config.bias)", "make_norm(config)")
m = m.replace("    return __KEEP__", "    return LayerNorm(config.n_embd, bias=config.bias)")
open("model.py", "w").write(m)
print("model.py: replaced", n - 1, "norm layers")

# ---- train.py ----
t = open("train.py").read()
t = re.sub(r"(\nbias = False[^\n]*\n)", r"\1norm_type = 'layernorm'\n", t, count=1)
old = "bias=bias, vocab_size=None, dropout=dropout)"
assert old in t
t = t.replace(old, "bias=bias, vocab_size=None, dropout=dropout, norm_type=norm_type)", 1)
open("train.py", "w").write(t)
print("train.py: added norm_type")
