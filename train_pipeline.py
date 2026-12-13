import re, json, random, time
import numpy as np, torch
from transformers import (AutoTokenizer, AutoModelForTokenClassification,
                          DataCollatorForTokenClassification, get_linear_schedule_with_warmup)

ROLE = {False: "Покупатель", True: "Продавец"}

class SpanModel:
    def __init__(self, path="models/rumodernbert-small", seed=1, batch=16, epochs=3, lr=5e-5, max_len=512):
        self.path, self.seed, self.batch, self.epochs, self.lr, self.max_len = path, seed, batch, epochs, lr, max_len
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForTokenClassification.from_pretrained(path, num_labels=2).to(self.dev)

    def build(self, payload, target="NONE"):
        """Текст диалога и символьные спаны цены. Сюда потом добавите чистку/префикс."""
        text, spans = "", []
        for m in json.loads(payload):
            pre = f"{ROLE[m['side']]}: "
            st = len(text) + len(pre)
            text += pre + m["text"] + "\n"
            if not m["side"] and target != "NONE":
                pat = rf"(?<!\d)(?<!\d[.,]){re.escape(target)}(?!\d)(?![.,]\d)"
                spans += [(st + h.start(), st + h.end()) for h in re.finditer(pat, m["text"])]
        return text, spans

    def _example(self, payload, target):
        text, spans = self.build(payload, target)
        enc = self.tok(text, return_offsets_mapping=True, truncation=True, max_length=self.max_len)
        lab = [-100 if s == e else int(any(s < b and e > a for a, b in spans)) for s, e in enc["offset_mapping"]]
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": lab}

    def fit(self, df, print_every=100):
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        data = [self._example(p, t) for p, t in zip(df.payload, df.target)]
        coll = DataCollatorForTokenClassification(self.tok, pad_to_multiple_of=8)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        total = self.epochs * -(-len(data) // self.batch)
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
        step, t0 = 0, time.time()
        for ep in range(self.epochs):
            self.model.train()
            idx = list(range(len(data))); random.shuffle(idx); bs = []
            for i in range(0, len(idx), self.batch * 50):
                part = sorted(idx[i:i + self.batch * 50], key=lambda j: len(data[j]["input_ids"]))
                bs += [part[k:k + self.batch] for k in range(0, len(part), self.batch)]
            random.shuffle(bs)
            for b in bs:
                x = {k: t.to(self.dev) for k, t in coll([data[j] for j in b]).items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev == "cuda"):
                    loss = self.model(**x).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % print_every == 0:
                    print(f"ep {ep+1}  step {step}/{total}  loss {loss.item():.4f}  {time.time()-t0:.0f}s", flush=True)
            print(f"=== эпоха {ep+1}/{self.epochs} готова, {time.time()-t0:.0f}s", flush=True)
        return self

    @torch.no_grad()
    def predict(self, df, bs=32):
        """-> {позиция в df: (текст, offsets, вероятность цены на токен)}"""
        self.model.eval()
        texts = [self.build(p)[0] for p in df.payload]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i])); res = {}
        for k in range(0, len(order), bs):
            ids = order[k:k + bs]
            enc = self.tok([texts[i] for i in ids], return_offsets_mapping=True, truncation=True,
                           max_length=self.max_len, padding=True, return_tensors="pt")
            offs = enc.pop("offset_mapping")
            pr = self.model(**{a: t.to(self.dev) for a, t in enc.items()}).logits.float().softmax(-1)[..., 1].cpu().numpy()
            for j, i in enumerate(ids):
                n = int(enc["attention_mask"][j].sum())
                res[i] = (texts[i], offs[j][:n].numpy(), pr[j][:n])
        return res

    @torch.no_grad()
    def predict_windows(self, df, stride=128, chunk=8):
        res = self.predict(df)                                   # обычный прогон для всех
        for i, p in enumerate(df.payload):
            text = self.build(p)[0]
            if len(self.tok(text)["input_ids"]) <= self.max_len: continue
            enc = self.tok(text, max_length=self.max_len, stride=stride, truncation=True, padding=True,
                           return_overflowing_tokens=True, return_offsets_mapping=True, return_tensors="pt")
            offs = enc.pop("offset_mapping").numpy(); enc.pop("overflow_to_sample_mapping")
            acc = {}
            for a in range(0, len(offs), chunk):
                x = {k: t[a:a + chunk].to(self.dev) for k, t in enc.items()}
                pr = self.model(**x).logits.float().softmax(-1)[..., 1].cpu().numpy()
                for o, q in zip(offs[a:a + chunk], pr):
                    for (s, e), v in zip(o, q):
                        if s != e: acc.setdefault((s, e), []).append(v)
            keys = sorted(acc)
            res[i] = (text, np.array(keys), np.array([np.mean(acc[k]) for k in keys]))
        return res

    def save(self, path):
        self.model.save_pretrained(path); self.tok.save_pretrained(path)

def decode(text, offs, probs, thr=0.3):
    spans, cur = [], None
    for (s, e), p in zip(offs, probs):
        if s == e or p < thr:
            if cur: spans.append(cur); cur = None
            continue
        gap = text[cur["end"]:s] if cur else ""
        if cur and not re.search(r"[^ \xa0]", gap) and "\n" not in gap:
            cur["end"] = e; cur["ps"].append(p)
        else:
            if cur: spans.append(cur)
            cur = {"start": s, "end": e, "ps": [p]}
    if cur: spans.append(cur)
    if not spans: return "NONE"
    b = max(spans, key=lambda x: (np.mean(x["ps"]), x["start"]))
    return text[b["start"]:b["end"]].strip() or "NONE"

def score(df, col="pred"):
    d = df.copy()
    d["P"] = d[col] != "NONE"; d["T"] = d.target != "NONE"
    d["C"] = d.P & d["T"] & (d[col] == d.target)
    g = d.groupby("vertical")[["P", "T", "C"]].sum()
    f = 2 * g.C / (g.P + g["T"])
    return f.round(4).to_dict(), round(f.mean(), 4)