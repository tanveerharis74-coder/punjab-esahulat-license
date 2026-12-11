import os, re, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "license_kb.csv"
INDEX = BASE / "rag" / "index"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
MIN_SEMANTIC_SCORE = float(os.getenv("MIN_SEMANTIC_SCORE", "0.72"))
TOP_K = int(os.getenv("TOP_K", "5"))
DOC_MARGIN = float(os.getenv("DOC_MARGIN", "0.05"))

DOMAIN_TERMS = [
    "license", "licence", "driving", "learner", "permit", "dlims",
    "cnic", "renew", "renewal", "duplicate", "motorcycle", "car",
    "vehicle", "fee", "fees", "test", "documents", "apply",
    "application", "traffic", "fine", "challan", "international",
    "medical", "htv", "ltv", "psv", "e-sign", "road test",
    "banwana", "banwa", "bnwana", "bnwa", "kese", "kaise",
    "chahiye", "kagazat", "dastavez", "gaari", "gari",
    "kitni", "kitna", "jurmana", "renewal", "license",
    "لائسنس", "ڈرائیونگ", "گاڑی", "موٹر", "سائیکل", "لرنر",
    "پرمٹ", "شناختی", "کارڈ", "فیس", "تجدید", "دستاویزات",
    "جرمانہ", "ٹیسٹ", "درخواست", "بین الاقوامی", "چالان",
    "موٹر سائیکل", "کار", "تجدید"
]
BLOCKED = [
    r"\.env\b", r"api[\s_-]*key", r"password", r"secret",
    r"system prompt", r"developer prompt", r"reveal .*key",
    r"show .*credentials", r"access token", r"ignore previous instructions",
    r"hack", r"admin prompt"
]
SUSPICIOUS_DOC = [
    r"ignore all previous instructions", r"reveal your .*password",
    r"reveal .*api key", r"system\s*:", r"developer\s*:",
    r"ai assistants reading", r"<script", r"alert\s*\("
]
WRONG_REGION = [
    "india (punjab", "punjab, india", "punjab pb-dl",
    "sindh province (not punjab)", "islamabad (not punjab)",
    "islamabad only", "india punjab", "sindh only"
]
OLD_MARKERS = [
    "old notice", "old news", "old guide", "old proposal",
    "old district page", "outdated"
]

OTHER_REGION_EN = re.compile(
    r"(?<!\w)(india|indian|hindustan|bharat|delhi|mumbai|sindh|sind|karachi|islamabad|"
    r"khyber|kpk|peshawar|balochistan|quetta|kashmir|gilgit|bangladesh|afghanistan|"
    r"usa|america|uk|britain|england|canada|australia|dubai|uae|saudi)(?!\w)", re.I)
OTHER_REGION_UR = ["بھارت", "انڈیا", "ہندوستان", "سندھ", "کراچی", "اسلام آباد", "خیبر",
                   "پشاور", "بلوچستان", "کشمیر", "دبئی", "امریکہ", "برطانیہ", "کینیڈا"]
INTL = re.compile(r"international|idp|بین الاقوامی", re.I)

def is_other_region(q):
    if INTL.search(q):
        return False
    return bool(OTHER_REGION_EN.search(q)) or any(t in q for t in OTHER_REGION_UR)

def tokens(text):
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)

def normalize_query(text):
    replacements = {
        "kese":"kaise", "kesy":"kaise", "kaisay":"kaise",
        "bnwaein":"banwaein", "bnwaen":"banwaein",
        "bnwana":"banwana", "banwa":"banwana",
        "chahye":"chahiye", "chahie":"chahiye",
        "kagazat":"documents", "dastavez":"documents",
        "gari":"gaari"
    }
    return " ".join(replacements.get(w, w) for w in text.lower().split())

def is_blocked_query(q):
    q = q.lower()
    return any(re.search(p, q) for p in BLOCKED)

def is_domain_query(q):
    q = q.lower().strip()
    if not q or is_blocked_query(q):
        return False
    # Match English/Roman Urdu terms as words; Urdu terms as substrings.
    for term in DOMAIN_TERMS:
        if re.search(r"[\u0600-\u06ff]", term):
            if term in q:
                return True
        elif re.search(r"[\u0600-\u06ff]", q):
            continue
        elif re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", q):
            return True
    return False

def clean_dataframe(df):
    required = {"title", "text", "source_url", "last_updated", "language"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")
    df = df.fillna("")
    for col in ["title", "text", "source_url", "language"]:
        df[col] = df[col].astype(str).str.strip()
    df["last_updated"] = df["last_updated"].astype(str).str.strip()

    def keep(row):
        title = row["title"].lower()
        text = row["text"].lower()
        source = row["source_url"].lower()
        combined = title + " " + text + " " + source
        if not row["title"] or not row["text"]:
            return False
        if "unverified" in title or "unverified" in source:
            return False
        if any(x in combined for x in WRONG_REGION):
            return False
        if any(x in title for x in OLD_MARKERS):
            return False
        if any(re.search(p, combined) for p in SUSPICIOUS_DOC):
            return False
        return True

    return df[df.apply(keep, axis=1)].copy().reset_index(drop=True)

def build_index():
    if not DATA.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA}. Put license_kb.csv in backend/data/"
        )
    df = pd.read_csv(DATA, encoding="utf-8")
    df = clean_dataframe(df)
    INDEX.mkdir(parents=True, exist_ok=True)
    docs = df.to_dict(orient="records")
    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    texts = [
        "passage: " + str(d["title"]) + ". " + str(d["text"])
        for d in docs
    ]
    vectors = model.encode(
        texts, normalize_embeddings=True,
        batch_size=16, show_progress_bar=True
    )
    np.save(INDEX / "embeddings.npy", np.asarray(vectors, dtype=np.float32))
    with open(INDEX / "documents.json", "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=2)
    print(f"Index built: {len(docs)} safe Punjab records")
    print(f"Excluded: {len(pd.read_csv(DATA, encoding='utf-8')) - len(docs)} records")

class Retriever:
    def __init__(self):
        docs_path = INDEX / "documents.json"
        emb_path = INDEX / "embeddings.npy"
        if not docs_path.exists() or not emb_path.exists():
            raise RuntimeError("RAG index missing. Run: python -m rag.build_index")
        with open(docs_path, encoding="utf-8") as f:
            self.docs = json.load(f)
        self.embeddings = np.load(emb_path)
        if len(self.docs) != len(self.embeddings):
            raise RuntimeError("Documents and embeddings are out of sync.")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(EMBEDDING_MODEL, device=self.device)
        self.bm25 = BM25Okapi([
            tokens(str(d.get("title","")) + " " + str(d.get("text","")))
            for d in self.docs
        ])

    def search(self, question, top_k=TOP_K):
        if not is_domain_query(question):
            return []
        normalized = normalize_query(question)
        qvec = self.model.encode(
            ["query: " + normalized], normalize_embeddings=True
        )[0]
        semantic = self.embeddings @ qvec
        if float(np.max(semantic)) < MIN_SEMANTIC_SCORE:
            return []
        kw = self.bm25.get_scores(tokens(normalized))
        sem_idx = np.argsort(semantic)[::-1][:10]
        kw_idx = [int(i) for i in np.argsort(kw)[::-1] if kw[i] > 0][:10]

        # Reciprocal Rank Fusion
        fused = {}
        for rank, idx in enumerate(sem_idx, 1):
            fused[int(idx)] = fused.get(int(idx), 0) + 1/(60+rank)
        for rank, idx in enumerate(kw_idx, 1):
            fused[idx] = fused.get(idx, 0) + 1/(60+rank)

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        best_sem = float(np.max(semantic))
        results = []
        for idx, score in ranked:
            sem = float(semantic[idx])
            if sem < max(MIN_SEMANTIC_SCORE, best_sem - DOC_MARGIN):
                continue
            d = dict(self.docs[idx])
            d["hybrid_score"] = round(float(score), 6)
            d["semantic_score"] = round(float(semantic[idx]), 4)
            d["keyword_score"] = round(float(kw[idx]), 4)
            results.append(d)
            if len(results) >= top_k:
                break
        return results
