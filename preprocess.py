"""Preprocessing teks untuk ML klasik (dipakai notebook DAN aplikasi Streamlit)."""
import re
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Kata negasi dipertahankan karena membawa makna sentimen ("tidak setuju", "bukan solusi")
_NEGASI = {"tidak", "tak", "bukan", "belum", "jangan", "tanpa", "kurang"}
STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) - _NEGASI

# Normalisasi singkat bahasa gaul / singkatan umum
SLANG = {
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "tdk": "tidak", "yg": "yang", "dgn": "dengan", "dg": "dengan",
    "utk": "untuk", "krn": "karena", "karna": "karena", "jd": "jadi", "jdi": "jadi",
    "sy": "saya", "gue": "saya", "gw": "saya", "gua": "saya", "aku": "saya",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "blm": "belum", "bgt": "banget",
    "tp": "tapi", "klo": "kalau", "kalo": "kalau", "sm": "sama", "dr": "dari",
    "pake": "pakai", "pakek": "pakai", "bgmn": "bagaimana", "gmn": "bagaimana",
    "gimana": "bagaimana", "emg": "memang", "emang": "memang", "org": "orang",
    "nilai2": "nilai", "tka": "tka", "rapot": "rapor", "raport": "rapor",
}

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NONALPHA = re.compile(r"[^a-z\s]")          # buang emoji, angka, tanda baca
_REPEAT = re.compile(r"(.)\1{2,}")           # "benerrrrr" -> "bener"


def case_folding(t): return str(t).lower()
def remove_url(t): return _URL.sub(" ", t)
def remove_mention(t): return _MENTION.sub(" ", t)
def remove_hashtag(t): return _HASHTAG.sub(" ", t)
def remove_symbols(t): return _NONALPHA.sub(" ", t)
def squeeze_repeat(t): return _REPEAT.sub(r"\1", t)
def tokenize(t): return t.split()
def normalize(tokens): return [SLANG.get(w, w) for w in tokens]
def remove_stopwords(tokens): return [w for w in tokens if w not in STOPWORDS and len(w) > 1]


def preprocess_tokens(text):
    t = case_folding(text)
    t = remove_url(t)
    t = remove_mention(t)
    t = remove_hashtag(t)
    t = remove_symbols(t)
    t = squeeze_repeat(t)
    return remove_stopwords(normalize(tokenize(t)))


def preprocess(text):
    return " ".join(preprocess_tokens(text))


def minimal_clean(text):
    """Preprocessing minimal untuk Transformer: hanya URL & mention dinormalisasi."""
    t = _URL.sub("http", str(text))
    t = _MENTION.sub("@user", t)
    return re.sub(r"\s+", " ", t).strip()
