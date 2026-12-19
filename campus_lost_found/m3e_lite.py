"""Single-text CPU inference for the pinned four-layer M3E-small checkpoint.
Run python m3e_lite.py during build. No runtime network model downloads.
"""
import json
import os
import hashlib
from pathlib import Path
from threading import Lock
from functools import lru_cache

ROOT = Path(os.getenv("M3E_DIR") or Path(__file__).with_name(".m3e"))
FILES = {
    "model.safetensors": ("02aa3c72baa8d9a5534c54f7cfd252959f6a1878",
                          "390934212e8543c81f8e32ed9a2c687e0b96f80807ac655b1420635927b3cd3e"),
    "tokenizer.json": ("44c696631b2a8c200220aaaad5f987f096e986df",
                       "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26")
}
_lock = Lock()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(262144), b''):
            h.update(part)
    return h.hexdigest()


def prepare():
    import requests
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, (revision, expected) in FILES.items():
        dest = ROOT/name
        if dest.is_file() and digest(dest) == expected:
            continue
        tmp = dest.with_suffix(".part")
        with requests.get(f"https://huggingface.co/moka-ai/m3e-small/resolve/{revision}/{name}",
                          timeout=(10, 120), stream=True) as r:
            r.raise_for_status()
            with tmp.open("wb") as out:
                for part in r.iter_content(262144):
                    out.write(part)
        if digest(tmp) != expected:
            raise ValueError("M3E checksum mismatch")
        tmp.replace(dest)


@lru_cache(maxsize=1)
def load():
    import numpy as np
    from tokenizers import Tokenizer
    for name, (_, expected) in FILES.items():
        if digest(ROOT/name) != expected:
            raise ValueError("Unexpected M3E weights")
    tok = Tokenizer.from_file(str(ROOT/"tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.no_padding()
    path = ROOT/"model.safetensors"
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(length))
    mem = np.memmap(path, dtype="uint8", mode="r")
    weights = {k: np.ndarray(v["shape"], dtype="<f4", buffer=mem,
                             offset=8+length+v["data_offsets"][0])
               for k,v in hdr.items() if v.get("dtype") == "F32"}
    return tok,weights


def encode(text):
    import numpy as np
    with _lock:
        tok,w = load()
        ids = tok.encode(text).ids
        n = len(ids)
        def norm(x,key):
            x = x-x.mean(-1,keepdims=True)
            return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-12)*w[key+".weight"]+w[key+".bias"]
        def dense(x,key):
            return x @ w[key+".weight"].T+w[key+".bias"]
        x = norm(w["embeddings.word_embeddings.weight"][ids] +
                 w["embeddings.token_type_embeddings.weight"][0] +
                 w["embeddings.position_embeddings.weight"][:n], "embeddings.LayerNorm")
        for i in range(4):
            p = f"encoder.layer.{i}."
            q,k,v = (dense(x,p+"attention.self."+key).reshape(n,8,64).transpose(1,0,2)
                     for key in ("query","key","value"))
            a = (q @ k.transpose(0,2,1))/8
            a = np.exp(a-a.max(-1,keepdims=True))
            h = ((a/a.sum(-1,keepdims=True)) @ v).transpose(1,0,2).reshape(n,512)
            x = norm(x+dense(h,p+"attention.output.dense"),p+"attention.output.LayerNorm")
            h = dense(x,p+"intermediate.dense")
            # Normal CDF approximation (Abramowitz and Stegun 26.2.17).
            t = 1/(1+0.2316419*np.abs(h))
            tail = (np.exp(-0.5*h*h)*0.3989422804*t*
                    (0.319381530+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429)))))
            h = h*np.where(h>=0,1-tail,tail)
            x = norm(x+dense(h,p+"output.dense"),p+"output.LayerNorm")
        v = x.mean(0)
        if not np.isfinite(v).all() or np.linalg.norm(v)<1e-9:
            raise ValueError("invalid M3E result")
        return (v/np.linalg.norm(v)).astype("<f4").tobytes()


if __name__ == "__main__":
    prepare()
    print("M3E verified",len(encode("物品名称：绿色水杯")))
