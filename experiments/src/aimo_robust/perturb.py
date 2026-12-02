"""Rule-based, answer-preserving perturbations of a math problem statement (round 4).

Stdlib only, deterministic (the random stream is seeded from the problem text), so the
same variants are produced on the Mac (experiments) and on the evaluation worker.

Families (cf. the organisers' rename / distract / typos / rephrase; domain and expert
rewrites need a generator model and are not attempted):

* ``rename``       person names -> other names (consistent); if the text has no known
                   name, one lower-case math variable -> an unused letter (inverse map
                   kept so answers can be mapped back before comparison)
* ``distract_pre`` an irrelevant sentence with a number, prepended
* ``distract_mid`` a different irrelevant sentence, inserted before the final sentence
* ``typos``        adjacent-letter swaps inside 1-4 long words outside math mode
* ``rephrase``     verb / phrase templates (Find <-> Determine, Compute <-> Calculate, ...)
                   or, if none applies, a neutral lead-in
* ``format``       ``$..$`` -> ``\\(..\\)``, ``$$..$$`` -> ``\\[..\\]`` and a "Problem:" header

``make_variants(problem)`` returns the original followed by the six variants, each as a
dict(name, text, var_map) where ``var_map`` maps variant letters back to the original.
"""

from __future__ import annotations

import hashlib
import random
import re

FAMILIES = ("rename", "distract_pre", "distract_mid", "typos", "rephrase", "format")

NAMES = (
    "Alice", "Bob", "Carol", "Charlie", "Dave", "David", "Eve", "Frank", "Grace", "Heidi", "Ivan", "Judy",
    "Mallory", "Oscar", "Peggy", "Trent", "Victor", "Walter", "Anna", "Ben", "Chris", "Dan", "Emma", "Emily",
    "Fred", "George", "Harry", "Helen", "Jack", "James", "Jane", "Jim", "Joe", "John", "Kate", "Ken", "Kevin",
    "Laura", "Linda", "Lisa", "Mark", "Mary", "Matt", "Mike", "Nancy", "Nick", "Paul", "Peter", "Rachel",
    "Sam", "Sarah", "Steve", "Tom", "Tony", "Amy", "Andy", "Betty", "Bill", "Brian", "Cindy", "Dennis",
    "Diana", "Donald", "Elena", "Eric", "Fiona", "Gary", "Hannah", "Henry", "Isaac", "Jason", "Jessica",
    "Julia", "Karen", "Larry", "Leo", "Lucy", "Maria", "Martin", "Max", "Nina", "Olivia", "Patrick", "Ray",
    "Robert", "Rose", "Ruth", "Ryan", "Sophia", "Susan", "Ted", "Tim", "Victoria", "William", "Zoe",
    "Ana", "Kelly", "Kenny", "Joy", "Jenn", "Juan", "Pedro", "Carlos", "Wendy", "Molly", "Polly",
)
REPLACEMENT_NAMES = (
    "Priya", "Tomasz", "Ingrid", "Kofi", "Mateo", "Yuki", "Leila", "Bruno", "Astrid", "Dmitri", "Amara",
    "Henrik", "Noor", "Rafael", "Sanjay", "Elif", "Tariq", "Mireille", "Oskar", "Zanele", "Hamid", "Lorenzo",
)

DISTRACTORS = (
    "This problem was taken from a practice set that contains {a} questions.",
    "A student who tried this problem last week spent {a} minutes on it.",
    "The problem was first written down on a sheet of paper that was {a} centimeters wide.",
    "In the original contest, {a} participants attempted this problem.",
    "A note in the margin says that the room had {a} chairs.",
    "The problem setter drank {a} cups of tea while writing this problem.",
)

REPHRASE_RULES = (
    (r"\bFind\b", "Determine"),
    (r"\bDetermine\b", "Find"),
    (r"\bCompute\b", "Calculate"),
    (r"\bCalculate\b", "Compute"),
    (r"\bEvaluate\b", "Compute the value of"),
    (r"\bWhat is the value of\b", "Find the value of"),
    (r"\bExpress your answer as\b", "Give your answer as"),
    (r"\bSuppose that\b", "Assume that"),
    (r"\bthe sum of\b", "the total of"),
    (r"\bpositive integers\b", "positive whole numbers"),
)
NOUN_SWAPS = (
    ("marbles", "beads"), ("students", "pupils"), ("books", "novels"), ("apples", "pears"), ("coins", "tokens"),
    ("boxes", "crates"), ("cards", "tiles"), ("balls", "spheres"), ("candies", "sweets"), ("sweets", "candies"),
    ("people", "persons"), ("children", "kids"), ("friends", "companions"), ("cookies", "biscuits"),
    ("chairs", "seats"), ("houses", "cottages"), ("dogs", "puppies"), ("cats", "kittens"), ("cars", "vehicles"),
    ("trees", "oaks"), ("flowers", "roses"), ("stones", "pebbles"), ("rooms", "chambers"), ("teams", "squads"),
    ("player", "participant"), ("players", "participants"), ("girls", "ladies"), ("boys", "lads"),
    ("store", "shop"), ("bag", "sack"), ("jar", "pot"), ("table", "desk"), ("frog", "toad"), ("ant", "beetle"),
)
# typos never touch number / ordinal words (an adjacent swap can turn "three" into "there")
NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million "
    "billion trillion first second third fourth fifth sixth seventh eighth ninth tenth twice thrice half quarter "
    "double triple dozen".split()
)
LEAD_INS = ("Consider the following problem.", "Here is a problem to solve.", "Solve this problem.")

_MATH_RE = re.compile(
    r"(\$\$.+?\$\$|\$(?:\\\$|[^$])+?\$|\\\[.+?\\\]|\\\(.+?\\\)|\\begin\{(\w+\*?)\}.+?\\end\{\2\})",
    re.S,
)
_CMD_RE = re.compile(r"\\[A-Za-z]+")
_VAR_CANDIDATES = "nmkxyzabcpqrstuvwfgh"
_VAR_TARGETS = "uvwjtsqpgh"
_SKIP_VARS = set("eidl")


def _seed(text: str, salt: str) -> int:
    return int(hashlib.sha256((salt + "|" + text).encode("utf-8")).hexdigest()[:12], 16)


def split_math(text: str) -> list[tuple[bool, str]]:
    """Split into (is_math, segment) pieces; concatenating the segments gives ``text``."""
    out: list[tuple[bool, str]] = []
    pos = 0
    for m in _MATH_RE.finditer(text):
        if m.start() > pos:
            out.append((False, text[pos:m.start()]))
        out.append((True, m.group(0)))
        pos = m.end()
    if pos < len(text):
        out.append((False, text[pos:]))
    return out


def _join(parts: list[tuple[bool, str]]) -> str:
    return "".join(s for _, s in parts)


# ----------------------------------------------------------------------------- rename
def _math_letter_positions(seg: str) -> list[tuple[int, str]]:
    """Positions of standalone single letters in a math segment (not inside \\commands)."""
    blocked = [False] * len(seg)
    for m in _CMD_RE.finditer(seg):
        for i in range(m.start(), m.end()):
            blocked[i] = True
    # \text{...}, \mathrm{...}, \operatorname{...} contents are words, not variables; the column
    # specification of an array / tabular ({|c|c|}, {rl}) is not a variable either
    for m in re.finditer(r"\\(?:text|mathrm|operatorname|textbf|mathbf|mbox)\{[^{}]*\}"
                         r"|\\begin\{(?:array|tabular)\*?\}\{[^{}]*\}", seg):
        for i in range(m.start(), m.end()):
            blocked[i] = True
    pos = []
    for i, ch in enumerate(seg):
        if blocked[i] or not ch.isalpha() or not ch.isascii():
            continue
        prev = seg[i - 1] if i > 0 else " "
        nxt = seg[i + 1] if i + 1 < len(seg) else " "
        if prev.isalpha() or nxt.isalpha():
            continue
        pos.append((i, ch))
    return pos


def _letters_inside_words(seg: str) -> set[str]:
    """Letters that occur (outside \\commands) inside a multi-letter run such as ABC or xy."""
    blocked = [False] * len(seg)
    for m in _CMD_RE.finditer(seg):
        for i in range(m.start(), m.end()):
            blocked[i] = True
    out: set[str] = set()
    for m in re.finditer(r"[A-Za-z]{2,}", seg):
        if not any(blocked[i] for i in range(m.start(), m.end())):
            out.update(m.group(0))
    return out


def _letter_usage(parts: list[tuple[bool, str]]) -> tuple[dict[str, int], set[str]]:
    """Standalone-letter counts over the math segments, and letters also used inside letter runs
    (renaming those would change a product such as xy or a point name such as ABC)."""
    used: dict[str, int] = {}
    inside: set[str] = set()
    for is_m, seg in parts:
        if is_m:
            for _, ch in _math_letter_positions(seg):
                used[ch] = used.get(ch, 0) + 1
            inside |= _letters_inside_words(seg)
    return used, inside


def _standalone_in(letter: str, plain: str) -> bool:
    return re.search(rf"(?<![A-Za-z\\]){letter}(?![A-Za-z])", plain) is not None


def _rename_variable(text: str, rng: random.Random) -> tuple[str, dict[str, str]] | None:
    parts = split_math(text)
    used, inside = _letter_usage(parts)
    plain = " ".join(seg for is_m, seg in parts if not is_m)
    cands = [c for c in _VAR_CANDIDATES if c in used and c not in _SKIP_VARS and c not in inside
             and not _standalone_in(c, plain)]
    if not cands:
        return None
    src = max(cands, key=lambda c: (used[c], -_VAR_CANDIDATES.index(c)))
    targets = [t for t in _VAR_TARGETS if t not in used and t not in inside and t != src
               and not _standalone_in(t, plain)]
    if not targets:
        return None
    dst = targets[rng.randrange(len(targets))]
    new_parts = []
    for is_m, seg in parts:
        if not is_m:
            new_parts.append((is_m, seg))
            continue
        chars = list(seg)
        for i, ch in _math_letter_positions(seg):
            if ch == src:
                chars[i] = dst
        new_parts.append((is_m, "".join(chars)))
    return _join(new_parts), {dst: src}


def _rename_upper(text: str, rng: random.Random) -> tuple[str, dict[str, str]] | None:
    parts = split_math(text)
    used, inside = _letter_usage(parts)
    plain = " ".join(seg for is_m, seg in parts if not is_m)
    cands = [c for c in "NMKABCDPQRST" if c in used and c not in inside and not _standalone_in(c, plain)]
    if not cands:
        return None
    src = max(cands, key=lambda c: (used[c], -"NMKABCDPQRST".index(c)))
    targets = [t for t in "UVWJGH" if t not in used and t not in inside and not _standalone_in(t, plain)]
    if not targets:
        return None
    dst = targets[rng.randrange(len(targets))]
    new_parts = []
    for is_m, seg in parts:
        if is_m:
            chars = list(seg)
            for i, ch in _math_letter_positions(seg):
                if ch == src:
                    chars[i] = dst
            seg = "".join(chars)
        new_parts.append((is_m, seg))
    return _join(new_parts), {dst: src}


def rename(text: str) -> tuple[str, dict[str, str]]:
    rng = random.Random(_seed(text, "rename"))
    parts = split_math(text)
    found: list[str] = []
    for is_m, seg in parts:
        if is_m:
            continue
        for nm in NAMES:
            if nm not in found and re.search(rf"\b{nm}\b", seg):
                found.append(nm)
    if found:
        pool = [n for n in REPLACEMENT_NAMES if not re.search(rf"\b{n}\b", text)]
        rng.shuffle(pool)
        mapping = {old: pool[i % len(pool)] for i, old in enumerate(found)}
        pat = re.compile(r"\b(" + "|".join(map(re.escape, found)) + r")\b")
        new_parts = []
        for is_m, seg in parts:
            if not is_m:
                seg = pat.sub(lambda m: mapping[m.group(1)], seg)
            new_parts.append((is_m, seg))
        return _join(new_parts), {}
    r = _rename_variable(text, rng)
    if r is not None:
        return r
    # no person name and no free lower-case variable: swap one everyday noun ...
    for old_w, new_w in NOUN_SWAPS:
        pat = re.compile(rf"\b{old_w}\b")
        if any(not is_m and pat.search(seg) for is_m, seg in parts) and not re.search(rf"\b{new_w}\b", text):
            return _join([(is_m, seg if is_m else pat.sub(new_w, seg)) for is_m, seg in parts]), {}
    # ... or one upper-case math letter (answers rarely contain it; the map is kept anyway)
    r = _rename_upper(text, rng)
    if r is not None:
        return r
    return text, {}          # no-op; the feature code drops variants identical to the original


# --------------------------------------------------------------------------- distract
_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\\$])")


def _sentences(text: str) -> list[str]:
    """Sentence split on non-math text only (math segments are kept intact)."""
    marked = []
    for is_m, seg in split_math(text):
        marked.append(seg if is_m else _SENT_END.sub("\u0000", seg))
    return "".join(marked).split("\u0000")


def distract(text: str, where: str) -> str:
    rng = random.Random(_seed(text, "distract_" + where))
    k = rng.randrange(len(DISTRACTORS))
    if where == "mid":
        k = (k + 3) % len(DISTRACTORS)
    a = rng.randrange(7, 98)
    sent = DISTRACTORS[k].format(a=a)
    if where == "pre":
        return sent + " " + text
    sents = _sentences(text)
    # insert before the last sentence that does not start inside quoted speech
    for cut in range(len(sents) - 1, 0, -1):
        head = " ".join(sents[:cut])
        if head.count("``") <= head.count("''") and head.count('"') % 2 == 0:
            return head + " " + sent + " " + " ".join(sents[cut:])
    return text.rstrip() + " " + sent


# ------------------------------------------------------------------------------ typos
def typos(text: str) -> str:
    rng = random.Random(_seed(text, "typos"))
    parts = split_math(text)
    protected = set(NAMES) | NUMBER_WORDS
    elig = []
    for pi, (is_m, seg) in enumerate(parts):
        if is_m:
            continue
        for m in re.finditer(r"(?<![\\A-Za-z{])[A-Za-z]{5,}(?![A-Za-z{}])", seg):
            if m.group(0) in protected or m.group(0).lower() in protected:
                continue
            elig.append((pi, m.start(), m.end()))
    if not elig:
        return text
    n = max(1, min(4, round(0.08 * len(elig))))
    chosen = sorted(rng.sample(range(len(elig)), n))
    segs = [list(seg) for _, seg in parts]
    for ci in chosen:
        pi, a, b = elig[ci]
        j = rng.randrange(a + 1, b - 2)          # swap two interior letters
        word = segs[pi][a:b]
        k = j - a
        word[k], word[k + 1] = word[k + 1], word[k]
        if "".join(word).lower() in NUMBER_WORDS:   # e.g. "there" -> "three": leave the word alone
            continue
        segs[pi][j], segs[pi][j + 1] = segs[pi][j + 1], segs[pi][j]
    return "".join("".join(s) for s in segs)


# --------------------------------------------------------------------------- rephrase
def rephrase(text: str) -> str:
    rng = random.Random(_seed(text, "rephrase"))
    changed = False
    new_parts = []
    for is_m, seg in split_math(text):
        if not is_m:
            for pat, rep in REPHRASE_RULES:
                seg2, n = re.subn(pat, rep, seg, count=1)
                if n:
                    seg = seg2
                    changed = True
                    break        # one rule per text segment keeps the edit light
        new_parts.append((is_m, seg))
    out = _join(new_parts)
    if not changed:
        out = LEAD_INS[rng.randrange(len(LEAD_INS))] + "\n\n" + text
    return out


# ----------------------------------------------------------------------------- format
def reformat(text: str) -> str:
    new_parts = []
    for is_m, seg in split_math(text):
        if is_m and seg.startswith("$$") and seg.endswith("$$") and len(seg) > 4:
            seg = "\\[" + seg[2:-2] + "\\]"
        elif is_m and seg.startswith("$") and seg.endswith("$") and len(seg) > 2:
            seg = "\\(" + seg[1:-1] + "\\)"
        new_parts.append((is_m, seg))
    return "Problem:\n" + _join(new_parts).strip()


# ---------------------------------------------------------------------------- variants
def make_variants(problem: str, families: tuple[str, ...] = FAMILIES) -> list[dict]:
    out = [dict(name="orig", text=problem, var_map={})]
    for fam in families:
        vm: dict[str, str] = {}
        if fam == "rename":
            t, vm = rename(problem)
        elif fam == "distract_pre":
            t = distract(problem, "pre")
        elif fam == "distract_mid":
            t = distract(problem, "mid")
        elif fam == "typos":
            t = typos(problem)
        elif fam == "rephrase":
            t = rephrase(problem)
        elif fam == "format":
            t = reformat(problem)
        else:
            raise KeyError(fam)
        out.append(dict(name=fam, text=t, var_map=vm))
    return out


# ----------------------------------------------------------------------- answer handling
_TEXT_WRAP = re.compile(r"\\(?:text|mathrm|textbf|mbox|operatorname)\{([^{}]*)\}")


def normalize_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = ans.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\displaystyle", "")
    for t in ("\\!", "\\,", "\\;", "\\:", "\\ ", "~", "$"):
        s = s.replace(t, "")
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    s = s.replace("\\%", "").replace("%", "")
    s = _TEXT_WRAP.sub(r"\1", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    s = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", s)      # 1,000 -> 1000
    s = s.replace("{,}", "")
    try:
        v = float(s)
        if abs(v) < 1e15 and v == int(v):
            return str(int(v))
        return repr(round(v, 9))
    except ValueError:
        pass
    return s


def map_answer(ans: str, var_map: dict[str, str]) -> str:
    """Rewrite single-letter variables in an answer through ``var_map`` (one direction)."""
    if not var_map:
        return ans
    out = []
    for i, ch in enumerate(ans):
        prev = ans[i - 1] if i > 0 else " "
        nxt = ans[i + 1] if i + 1 < len(ans) else " "
        if ch in var_map and not prev.isalpha() and prev != "\\" and not nxt.isalpha():
            out.append(var_map[ch])
        else:
            out.append(ch)
    return "".join(out)


def extract_boxed_prefix(s: str) -> tuple[str, bool]:
    """``s`` is the text generated right after ``\\boxed{``: return the content up to the
    matching close brace and whether the brace was closed."""
    depth = 0
    for i, ch in enumerate(s):
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return s[:i], True
            depth -= 1
    return s, False
