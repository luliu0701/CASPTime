"""CASPTime model components for multi-horizon forecasting."""

import torch
from torch import nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model, GPT2TokenizerFast


PROMPT_BUDGET = 512
DEFAULT_HEAD_WIDTH = 256
LIGHT_HEAD_WIDTHS = {"light": DEFAULT_HEAD_WIDTH, "light_960": 960}


class LightEncoder(nn.Module):
    width = 128

    def __init__(self, vocab):
        super().__init__()
        self.wte = nn.Embedding(vocab, 128)
        self.wpe = nn.Embedding(PROMPT_BUDGET, 128)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(128, 4, 256, 0.1, "gelu", batch_first=True), 2
        )

    def forward(self, x):
        return self.layers(x + self.wpe(torch.arange(x.size(1), device=x.device)))


def load_tokenizer(path):
    tok = GPT2TokenizerFast.from_pretrained(path)
    if len(tok) != GPT2Config().vocab_size:
        raise ValueError("Expected the unmodified GPT-2 vocabulary")
    tok.padding_side = tok.truncation_side = "right"
    tok.pad_token = tok.eos_token
    return tok


def load_gpt(path, backbone="frozen"):
    tok = load_tokenizer(path)
    if backbone == "light":
        return tok, LightEncoder(len(tok))
    if backbone == "scratch":
        gpt = GPT2Model(GPT2Config.from_pretrained(path))
    else:
        gpt = GPT2Model.from_pretrained(path, use_safetensors=True)
    cfg = gpt.config
    if ((cfg.n_layer, cfg.n_head, cfg.n_embd) != (12, 12, 768)
            or cfg.n_positions != 1024 or cfg.vocab_size != len(tok)
            or cfg.n_inner not in (None, 3072)):
        raise ValueError("Expected the standard GPT-2 Small dimensions")
    gpt.width = cfg.n_embd
    return tok, gpt.requires_grad_(backbone != "frozen").eval()


class WCMTE(nn.Module):
    def __init__(self, features, d, enabled):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(11 * features, 256), nn.GELU(), nn.Linear(256, d))
        self.pos = nn.Parameter(0.02 * torch.randn(7, d))
        self.enabled = enabled
        if enabled:
            self.branches = nn.ModuleList(
                [
                    nn.TransformerEncoder(
                        nn.TransformerEncoderLayer(d, 4, 256, 0.1, "gelu", batch_first=True), 2
                    )
                    for _ in range(3)
                ]
            )
            self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1, bias=False))
            self.norm = nn.LayerNorm(d)

    def forward(self, x):
        p = x.reshape(len(x), 7, 7, -1)
        z = (
            self.patch(
                torch.cat(
                    [p.flatten(2), p.mean(2), p.std(2, unbiased=False), p.amin(2), p.amax(2)], -1
                )
            )
            + self.pos
        )
        if not self.enabled:
            return z
        branches = []
        for scale, encoder in zip((1, 3, 7), self.branches):
            r = scale // 2
            a = F.pad(z.transpose(1, 2), (r, r), mode="reflect")
            branches.append(encoder(F.avg_pool1d(a, scale, stride=1).transpose(1, 2)))
        u = torch.stack(branches, 1)
        w = self.score(u.mean(2)).softmax(1)
        return self.norm(z + (w.unsqueeze(-1) * u).sum(1))


def pool(x, valid):
    return (x * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


class CASPTime(nn.Module):
    def __init__(self, gpt, series, *, fusion="sum", light_head_width=None):
        super().__init__()
        d, g = 128, gpt.width
        self.gpt = gpt
        self.mode = m = series.mode
        if fusion not in ("sum", "concat") or (fusion == "concat" and m != "no_cmaf"):
            raise ValueError("concat fusion is only available for no_cmaf")
        if light_head_width is not None:
            if not isinstance(gpt, LightEncoder) or light_head_width <= 0:
                raise ValueError("light_head_width requires LightEncoder and a positive width")
        head_width = DEFAULT_HEAD_WIDTH if light_head_width is None else light_head_width
        self.temporal = WCMTE(series.x.shape[1], d, m != "no_wcmte")
        self.time_proj = nn.Linear(d, d)
        if m in ("numeric", "direct"):
            self.factor = nn.Embedding(len(series.names), d)
            self.numbers = nn.Linear(3, d)
            self.meta = nn.Linear(series.cal.shape[1] + 6, d)
        elif m != "no_prompt":
            self.summary = nn.Linear(g, d)
            self.token = nn.Linear(g, d, bias=False)
            self.broadcast = nn.Linear(d, d)
        if m not in ("no_cmaf", "no_prompt"):
            self.ts = nn.MultiheadAttention(d, 4, batch_first=True)
            self.st = nn.MultiheadAttention(d, 4, batch_first=True)
            self.gate = nn.Linear(3 * d, d)
        elif m == "no_cmaf" and fusion == "concat":
            self.fusion_proj = nn.Linear(2 * d, d)
        self.norm = nn.LayerNorm(d)
        self.project = nn.Linear(d, g)
        self.heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(g, head_width), nn.GELU(), nn.Linear(head_width, 1))
             for _ in range(3)]
        )

    def train(self, mode=True):
        super().train(mode)
        if not self.gpt.wte.weight.requires_grad:
            self.gpt.eval()
        return self

    def forward(self, x, ids, mask, context, meta):
        t = self.time_proj(self.temporal(x)).repeat_interleave(3, 0)
        if self.mode == "no_prompt":
            fused = t
        else:
            if self.mode in ("numeric", "direct"):
                f = self.factor(context[..., 0].long()) + self.numbers(context[..., 1:])
                if self.mode == "direct":
                    f = f * context[..., 3:]
                s = torch.cat(
                    [f.repeat_interleave(3, 0), self.meta(meta.flatten(0, 1))[:, None]], 1
                )
                valid = torch.ones(s.shape[:2], device=s.device, dtype=torch.bool)
            else:
                valid = mask.flatten(0, 1).bool()
                ids = ids.flatten(0, 1)
                ep = self.gpt.wte(ids) + self.gpt.wpe(torch.arange(ids.size(1), device=x.device))
                s = self.token(ep) + self.broadcast(self.summary(pool(ep, valid)))[:, None]
            if self.mode == "no_cmaf":
                summary = pool(s, valid)[:, None]
                if hasattr(self, "fusion_proj"):
                    fused = self.fusion_proj(torch.cat([t, summary.expand_as(t)], dim=-1))
                else:
                    fused = t + summary
            else:
                a = self.ts(t, s, s, key_padding_mask=~valid, need_weights=False)[0]
                b = pool(self.st(s, t, t, need_weights=False)[0], valid)[:, None].expand_as(t)
                gate = self.gate(torch.cat([t, a, b], -1)).sigmoid()
                fused = t + gate * a + (1 - gate) * b
        # Keep autograd through frozen GPT-2 to the input projection.
        xg = self.project(self.norm(fused))
        if isinstance(self.gpt, LightEncoder):
            hidden = self.gpt(xg)
        else:
            hidden = self.gpt(inputs_embeds=xg, use_cache=False).last_hidden_state
        h = hidden.mean(1).reshape(len(x), 3, -1)
        return torch.cat([head(h[:, j]) for j, head in enumerate(self.heads)], 1)
