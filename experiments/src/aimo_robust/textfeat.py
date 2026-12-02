"""Level 1: black-box text features of a problem statement.

Two feature families, both implemented with the standard library + numpy only
so that the shipped artifact does not depend on any pickled estimator:

* :func:`hand_features` -- a fixed list of interpretable numeric descriptors
  (length, LaTeX density, number statistics, topic keyword groups, answer-format
  cues).
* :class:`CharNgramTfidf` -- a character n-gram TF-IDF vectoriser with
  JSON-serialisable state (vocabulary + idf).
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# --------------------------------------------------------------------------- #
# Hand-crafted descriptors
# --------------------------------------------------------------------------- #

KEYWORD_GROUPS: dict[str, tuple[str, ...]] = {
    "geometry": (
        "triangle", "circle", "tangent", "angle", "radius", "area", "perimeter",
        "incenter", "circumradius", "circumcircle", "sphere", "tetrahedron",
        "trapezoid", "parallel", "perpendicular", "segment", "bisect", "reflection",
        "heptagon", "quadrilateral", "inscribed", "cone", "isosceles", "vertex",
        "vertices", "polygon", "rectangle", "diagonal", "midpoint", "altitude",
        "parabola", "centered at", "acute", "right triangle",
    ),
    "number_theory": (
        "divisor", "divisible", "remainder", "modulo", " mod ", "prime", "gcd", "lcm",
        "digit", "base-", "base $", "factor", "relatively prime", "coprime",
        "multiple of", "divides", "positive integer", "integers",
    ),
    "combinatorics": (
        "probability", "sequence", "number of ways", "arrange", "grouped", "pairs",
        "grid", "sudoku", "permutation", "subset", "choose", "randomly", "expected",
        "distinct", "how many", "number of sequences", "fill", "cells",
    ),
    "algebra": (
        "function", "equation", "polynomial", "real number", "satisf", "system",
        "solution", "root", "complex", "\\log", "\\sqrt", "\\frac", "infinite sum",
        "\\sum", "\\lfloor", "floor", "define", "f(",
    ),
    "word_problem": (
        "alice", "bob", "ken", "patrick", "tanya", "jose", "sweets", "marbles",
        "walk", "school", "weigh", "board", "blackboard", "started", "miles",
        "hour", "island", "company",
    ),
    "answer_format": (
        "relatively prime", "m+n", "$m+n$", "remainder when", "divided by",
        "find the sum of all", "sum of all", "minimum possible", "maximum possible",
        "greatest possible", "least", "unique", "exactly one", "how many", "count",
        "number of positive", "prime factors",
    ),
}

HAND_FEATURE_NAMES: tuple[str, ...] = (
    "log_chars", "log_words", "n_sentences", "n_lines", "avg_word_len",
    "n_math_segments", "n_display_math", "n_latex_cmds", "latex_density",
    "n_numbers", "max_log10_number", "n_big_numbers", "n_numbers_ge_100",
    "digit_fraction", "n_variables", "n_point_labels", "n_equation_envs",
    "n_question_marks", "has_find", "has_what_is", "has_how_many", "has_sum_of_all",
    "has_remainder", "has_min_max", "has_mn_format", "has_example",
    "kw_geometry", "kw_number_theory", "kw_combinatorics", "kw_algebra",
    "kw_word_problem", "kw_answer_format",
)

_NUM_RE = re.compile(r"(?<![A-Za-z\\])\d+(?:[.,]\d+)*")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_MATH_SEG_RE = re.compile(r"\$[^$]+\$")
_DISPLAY_RE = re.compile(r"\\\[|\\\]|\\begin\{(?:equation|align|array)")
_SENT_RE = re.compile(r"[.?!](?:\s|$)")
_POINT_RE = re.compile(r"\b([A-Z])\b")


def _count_any(text_lc: str, words: tuple[str, ...]) -> int:
    return sum(text_lc.count(w) for w in words)


def hand_features(problem: str) -> np.ndarray:
    """Return the fixed-length numeric descriptor vector for one problem."""
    text = problem.strip()
    lc = text.lower()
    words = re.findall(r"[A-Za-z]+", text)
    n_words = max(len(words), 1)
    n_chars = max(len(text), 1)
    numbers = _NUM_RE.findall(text)
    num_vals = []
    for n in numbers:
        try:
            num_vals.append(float(n.replace(",", "")))
        except ValueError:
            continue
    max_log10 = math.log10(max(num_vals) + 1.0) if num_vals else 0.0
    math_segs = _MATH_SEG_RE.findall(text)
    latex_cmds = _LATEX_CMD_RE.findall(text)
    variables = set()
    for seg in math_segs:
        variables.update(re.findall(r"(?<![A-Za-z\\])([a-z])(?![A-Za-z])", seg))
    points = set(_POINT_RE.findall(text))
    feats = [
        math.log(n_chars),
        math.log(n_words),
        float(len(_SENT_RE.findall(text)) or 1),
        float(text.count("\n") + 1),
        float(sum(len(w) for w in words) / n_words),
        float(len(math_segs)),
        float(len(_DISPLAY_RE.findall(text))),
        float(len(latex_cmds)),
        float(len(latex_cmds) / n_words),
        float(len(numbers)),
        float(max_log10),
        float(sum(v >= 1000 for v in num_vals)),
        float(sum(v >= 100 for v in num_vals)),
        float(sum(c.isdigit() for c in text) / n_chars),
        float(len(variables)),
        float(len(points)),
        float(text.count("\\begin{")),
        float(text.count("?")),
        float("find" in lc),
        float("what is" in lc),
        float("how many" in lc),
        float("sum of all" in lc),
        float("remainder" in lc),
        float(any(k in lc for k in ("minimum", "maximum", "greatest", "least", "smallest", "largest"))),
        float(("relatively prime" in lc) or ("coprime" in lc) or ("m+n" in lc.replace(" ", ""))),
        float("example" in lc),
    ]
    for group in ("geometry", "number_theory", "combinatorics", "algebra", "word_problem", "answer_format"):
        feats.append(float(_count_any(lc, KEYWORD_GROUPS[group])))
    out = np.asarray(feats, dtype=np.float64)
    assert out.shape[0] == len(HAND_FEATURE_NAMES)
    return out


def hand_feature_matrix(problems: list[str]) -> np.ndarray:
    return np.stack([hand_features(p) for p in problems], axis=0)


# --------------------------------------------------------------------------- #
# Explicit length block (round 3, 2026-10-23)
# --------------------------------------------------------------------------- #

LENGTH_FEATURE_NAMES: tuple[str, ...] = ("log_chars_norm", "log_ws_tokens", "log_pieces")

# One match per letter run, per single digit and per single non-space symbol.  Qwen-family
# tokenizers split digits individually, so this count tracks the DeepSeek-R1-0528-Qwen3-8B /
# Qwen3.5-4B prompt-token count at Pearson 0.99 (178 public problems) without any tokenizer.
_PIECE_RE = re.compile(r"[A-Za-z]+|\d|[^\sA-Za-z\d]")


def length_features(problem: str) -> np.ndarray:
    """log(1 + chars), log(1 + whitespace tokens), log(1 + tokenizer-proxy pieces) of the
    whitespace-normalised statement; model-free, deterministic."""
    t = " ".join(str(problem).split())
    return np.asarray([math.log1p(len(t)), math.log1p(len(t.split())), math.log1p(len(_PIECE_RE.findall(t)))],
                      dtype=np.float64)


def length_feature_matrix(problems: list[str]) -> np.ndarray:
    return np.stack([length_features(p) for p in problems], axis=0)


# --------------------------------------------------------------------------- #
# Character n-gram TF-IDF (JSON serialisable)
# --------------------------------------------------------------------------- #

def normalise_for_ngrams(text: str) -> str:
    t = text.lower()
    t = re.sub(r"\d", "0", t)
    t = re.sub(r"\s+", " ", t).strip()
    return f" {t} "


def char_ngrams(text: str, n_min: int, n_max: int) -> Counter:
    t = normalise_for_ngrams(text)
    c: Counter = Counter()
    for n in range(n_min, n_max + 1):
        for i in range(len(t) - n + 1):
            c[t[i : i + n]] += 1
    return c


class CharNgramTfidf:
    """Minimal char n-gram TF-IDF (sublinear tf, smooth idf, l2 norm)."""

    def __init__(self, n_min: int = 2, n_max: int = 4, min_df: int = 2, max_features: int = 4000):
        self.n_min = n_min
        self.n_max = n_max
        self.min_df = min_df
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)

    def fit(self, texts: list[str]) -> "CharNgramTfidf":
        df: Counter = Counter()
        for t in texts:
            df.update(set(char_ngrams(t, self.n_min, self.n_max).keys()))
        n_docs = len(texts)
        items = [(g, d) for g, d in df.items() if d >= self.min_df]
        items.sort(key=lambda x: (-x[1], x[0]))
        items = items[: self.max_features]
        self.vocab = {g: i for i, (g, _) in enumerate(items)}
        self.idf = np.asarray(
            [math.log((1.0 + n_docs) / (1.0 + d)) + 1.0 for _, d in items], dtype=np.float64
        )
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        X = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for r, t in enumerate(texts):
            counts = char_ngrams(t, self.n_min, self.n_max)
            for g, c in counts.items():
                j = self.vocab.get(g)
                if j is not None:
                    X[r, j] = (1.0 + math.log(c)) * self.idf[j]
            norm = np.linalg.norm(X[r])
            if norm > 0:
                X[r] /= norm
        return X

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)

    def to_dict(self) -> dict:
        inv = sorted(self.vocab.items(), key=lambda kv: kv[1])
        return {
            "n_min": self.n_min,
            "n_max": self.n_max,
            "min_df": self.min_df,
            "max_features": self.max_features,
            "ngrams": [g for g, _ in inv],
            "idf": self.idf.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CharNgramTfidf":
        obj = cls(d["n_min"], d["n_max"], d["min_df"], d["max_features"])
        obj.vocab = {g: i for i, g in enumerate(d["ngrams"])}
        obj.idf = np.asarray(d["idf"], dtype=np.float64)
        return obj
