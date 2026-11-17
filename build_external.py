"""build_external.py: turn the EDGAR cache into external.parquet (run once, after fetch_edgar.py).

external.parquet: one row per stock with
  sic, sic_desc, form, filing_date, url        (provenance; every filing_date is before the allowed date)
  text                                          business-overview excerpt (~1,500 words) from that filing
  sampled_text                                  12 chunks of 180 words spread over the first 60% of the filing
  e5_0..e5_1023                                 intfloat/e5-large-v2 embedding of the excerpt (mean of chunk embeddings)
  bge_0..bge_767                                BAAI/bge-base-en-v1.5 embedding of the same excerpt
Models are loaded at the pinned revisions from the handout and run locally. The models only embed filing
text; they are never asked about a named company (company names are masked as "the Company").
"""
import re
import warnings

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
CACHE = "edgar_cache"
NWORDS = 1500

HEADS = {
    "ipo": [r"(?=this\s+summary\s+highlights)", r"prospectus\s+summary", r"(?=overview\s+(we|our|the company))",
            r"\bbusiness\s+overview", r"our\s+business"],
    "annual": [r"item\s*1\.?\s*[\-–—:]?\s*business(?!\s+overview)", r"item\s*4\.?\s*b\.?\s*[\-–—:]?\s*business\s+overview",
               r"business\s+overview", r"description\s+of\s+the\s+business", r"(?=overview\s+(we|our|the company))"],
}


def html_text(path):
    raw = open(path, "rb").read()
    soup = BeautifulSoup(raw, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    txt = soup.get_text(" ")
    txt = re.sub(r"\xa0", " ", txt)
    return re.sub(r"\s+", " ", txt)


def prose_score(s):
    """How much the snippet looks like running prose rather than a table of contents."""
    words = s.split()
    if not words:
        return 0
    sentences = len(re.findall(r"[a-z]{3,}[.;] [A-Z]", s))
    digits = sum(w.strip(".,").isdigit() for w in words) / len(words)
    return sentences * (1 - digits)


def excerpt(txt, kind):
    for pat in HEADS[kind]:
        best, bs = None, 0
        for m in re.finditer(pat, txt, flags=re.I):
            snip = txt[m.end(): m.end() + 3000]
            sc = prose_score(snip)
            if sc > bs:
                best, bs = m.end(), sc
        if best is not None and bs >= 8:
            return " ".join(txt[best:].split()[:NWORDS])
    # fallback: the most prose-like window of the document
    words = txt.split()
    wins = [" ".join(words[i:i + NWORDS]) for i in range(0, max(1, len(words) - NWORDS), 500)]
    return max(wins, key=prose_score) if wins else txt


def mask_name(text, name):
    core = re.sub(r"[,\.]?\s*(inc|corp|corporation|co|ltd|plc|llc|holdings?|group|n\.?v|s\.?a|limited|company)\.?$",
                  "", name.strip().strip('"'), flags=re.I).strip()
    for n in {name.strip('"'), core}:
        if len(n) >= 3:
            text = re.sub(re.escape(n), "the Company", text, flags=re.I)
    return text


def sample_chunks(full, n=12, chunk_words=180, span=0.6):
    """n chunks spread evenly over the first `span` of the document (robust to a mis-detected section)."""
    w = full.split()
    end = max(chunk_words, int(len(w) * span))
    starts = np.linspace(0, max(0, end - chunk_words), n).astype(int)
    return [" ".join(w[s:s + chunk_words]) for s in starts]


def embed(texts, samples, repo, rev, prefix, chunk_words=180, max_chunks=8):
    """Mean of the normalised embeddings of the excerpt chunks and the sampled document chunks."""
    from sentence_transformers import SentenceTransformer
    import torch
    torch.manual_seed(0)
    model = SentenceTransformer(repo, revision=rev, device="cpu")
    out = []
    for t, smp in zip(texts, samples):
        w = t.split()
        chunks = [" ".join(w[i:i + chunk_words]) for i in range(0, len(w), chunk_words)][:max_chunks] + smp
        e = model.encode([prefix + ch for ch in chunks], normalize_embeddings=True, batch_size=8)
        v = e.mean(0)
        out.append(v / np.linalg.norm(v))
    return np.vstack(out).astype(np.float32)


def main():
    comp = pd.read_csv("data/companies.csv", dtype=str)
    idx = pd.read_csv(f"{CACHE}/index.csv", dtype=str)
    df = comp[["stock_id", "company_name", "status"]].merge(idx, on="stock_id")
    texts, samples = [], []
    for _, r in df.iterrows():
        kind = "annual" if r.status == "established" else "ipo"
        full = html_text(f"{CACHE}/doc_{r.stock_id}.html")
        texts.append(mask_name(excerpt(full, kind), r.company_name))
        samples.append([mask_name(ch, r.company_name) for ch in sample_chunks(full)])
    df["text"] = texts
    df["sampled_text"] = [" || ".join(s) for s in samples]
    e5 = embed(texts, samples, "intfloat/e5-large-v2", "b322e09026e4ea05f42beadf4d661fb4e101d311", "passage: ")
    bge = embed(texts, samples, "BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7", "")
    emb = pd.concat([pd.DataFrame(e5, columns=[f"e5_{j}" for j in range(e5.shape[1])]),
                     pd.DataFrame(bge, columns=[f"bge_{j}" for j in range(bge.shape[1])])], axis=1)
    out = pd.concat([df[["stock_id", "sic", "sic_desc", "form", "filing_date", "url", "text", "sampled_text"]].reset_index(drop=True),
                     emb], axis=1)
    out.to_parquet("external.parquet", index=False)
    print(out[["stock_id", "sic", "form", "filing_date"]].to_string())
    print("mean words:", out.text.str.split().str.len().mean())


if __name__ == "__main__":
    main()
