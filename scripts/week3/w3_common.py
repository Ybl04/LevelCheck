"""
w3_common.py - helpers shared by week3_preprocess.py and week3_analysis.py
==========================================================================
Everything here is plain functions (no classes) so each rule can be read, explained and tested alone.

Contents
  1. configuration (label mapping, file names)
  2. small LaTeX / number helpers
  3. load_corpus()      : the Week 2 funnel again, plus removal of conflicting duplicates
  4. cleaning rules     : one function per rule, applied in a fixed order (CLEAN_STEPS)
  5. stop-word lists    : the default list and our task-specific list
  6. find_experience_spans() : "N years of experience" evidence finder
"""

import os
import re
import html
import unicodedata

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 1) CONFIGURATION
# ----------------------------------------------------------------------------
LEVEL_ORDER = ["Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive"]
FOUR_CLASS_MAP = {                     # same mapping as Week 2
    "Internship": "Entry", "Entry level": "Entry", "Associate": "Associate",
    "Mid-Senior level": "Mid-Senior", "Director": "Director+", "Executive": "Director+",
}
CLASS_ORDER = ["Entry", "Associate", "Mid-Senior", "Director+"]
PROCESSED_FILE = "corpus_processed.csv.gz"
DEV_IDS_FILE = "dev_sample_ids.csv"
SEED = 42

os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

# ----------------------------------------------------------------------------
# 2) LATEX / NUMBER HELPERS (same idea as Week 2)
# ----------------------------------------------------------------------------
TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
               "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
numbers = {}


def tex_escape(text):
    text = str(text).encode("ascii", "ignore").decode()
    text = re.sub(r"[\x00-\x1f]", " ", text)
    return "".join(TEX_SPECIAL.get(ch, ch) for ch in text)


def fmt_int(n):
    if pd.isna(n):
        return "-"
    return f"{int(n):,}".replace(",", r"\,")


def fmt_pct(p):
    if pd.isna(p):
        return "-"
    return f"{p:.1f}\\%"


def put(name, value):
    assert name.isalpha(), name          # LaTeX macro names: letters only
    numbers[name] = value


def write_numbers(filename):
    with open(filename, "w", encoding="utf-8") as f:
        for name, value in numbers.items():
            f.write("\\newcommand{\\" + name + "}{" + str(value) + "}\n")


def write_table(filename, header, rows, col_format, caption, label):
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\begin{tabular}{" + col_format + "}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(str(c) for c in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join("tables", filename), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join("figures", name), dpi=200)
    plt.close()


# ----------------------------------------------------------------------------
# 3) LOAD THE CORPUS (Week 2 funnel + conflicting duplicates removed)
# ----------------------------------------------------------------------------
EN_WORDS = {"the", "and", "of", "to", "in", "a", "for", "with", "on", "is", "are", "as", "be",
            "will", "you", "our", "we", "or", "by", "an"}


def english_ratio(text):
    """Share of very common English words; used only to drop clearly non-English texts."""
    text = text[:3000]
    letters = re.findall(r"[^\W\d_]", text)
    if letters and sum(ch.isascii() for ch in letters) / len(letters) < 0.8:
        return 0.0
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if len(tokens) < 20:
        return 1.0
    return sum(t in EN_WORDS for t in tokens) / len(tokens)


def load_corpus(csv_path):
    """Returns (dataframe, funnel). Same rules as Week 2, with one addition:
    texts that appear several times with DIFFERENT labels are removed completely
    (an identical text cannot have two correct labels, and 'keep the first' would be arbitrary)."""
    df = pd.read_csv(csv_path, usecols=["job_id", "title", "description", "formatted_experience_level"])
    funnel = [("Raw postings", len(df))]

    df = df[df["description"].fillna("").str.strip() != ""]
    funnel.append(("Non-empty description", len(df)))
    df = df[df["formatted_experience_level"].notna()].copy()
    funnel.append(("With a seniority label", len(df)))

    df["desc_key"] = df["description"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    labels_per_text = df.groupby("desc_key")["formatted_experience_level"].transform("nunique")
    n_conflict_rows = int((labels_per_text > 1).sum())
    n_conflict_groups = int(df.loc[labels_per_text > 1, "desc_key"].nunique())
    df = df[labels_per_text == 1]
    funnel.append(("Conflicting-label texts removed", len(df)))

    df = df.drop_duplicates("desc_key", keep="first")
    funnel.append(("Exact duplicates removed", len(df)))

    df = df[df["description"].apply(english_ratio) >= 0.10]
    funnel.append(("English-looking texts", len(df)))

    df = df.assign(level4=df["formatted_experience_level"].map(FOUR_CLASS_MAP))
    df = df[df["level4"].notna()].drop(columns="desc_key").reset_index(drop=True)
    funnel.append(("Mapped to 4 classes", len(df)))
    return df, funnel, n_conflict_rows, n_conflict_groups


# ----------------------------------------------------------------------------
# 4) CLEANING RULES - one small function per rule, applied in this order
# ----------------------------------------------------------------------------
BULLETS = "\u2022\u00b7\u25aa\u25cf\u25e6\u25a0\u25b8\u25ba\u2713\u2714\u27a2\u2023\u2043"
TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                            "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " "})
BULLET_TABLE = str.maketrans({b: "\n" for b in BULLETS})


def rule_unicode(t):
    """HTML entities -> characters, Unicode NFKC, typographic quotes/dashes -> ASCII, bullets -> line breaks,
    anything still non-ASCII (emoji, symbols) removed."""
    t = html.unescape(t)
    t = unicodedata.normalize("NFKC", t)
    t = t.translate(TYPOGRAPHY).translate(BULLET_TABLE)
    return t.encode("ascii", "ignore").decode()


def rule_markup(t):
    """HTML tags and markdown decoration removed; list markers at line start removed (the line break stays)."""
    t = re.sub(r"(?i)<\s*(?:br|/p|/li|/div|li|p)\s*/?>", "\n", t)
    t = re.sub(r"<[a-zA-Z/][^>]*>", " ", t)
    t = t.replace("\\r\\n", "\n").replace("\\n", "\n")
    t = re.sub(r"\\([*_#\-+])", r"\1", t)
    t = re.sub(r"\*\*|__", "", t)
    t = re.sub(r"(?m)^\s*#{1,6}\s*", "", t)
    t = re.sub(r"(?m)^\s*[*\-+]\s+", "", t)
    return t


URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")


def rule_contacts(t):
    """URLs, e-mail addresses and phone numbers: unique strings with no link to seniority."""
    return PHONE_RE.sub(" ", EMAIL_RE.sub(" ", URL_RE.sub(" ", t)))


NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20}
_NW = "|".join(NUM_WORDS)
# a number word counts only if 'years' follows it directly, possibly after "(3)", "to five", "+" or "-"
NUMWORD_RE = re.compile(r"\b(" + _NW + r")\b(?=(?:\s*\(\d{1,2}\))?(?:\s*(?:-|to|or)\s*(?:\d{1,2}|" + _NW +
                        r")(?:\s*\(\d{1,2}\))?)?\s*\+?\s*(?:years?|yrs?)\b)", re.I)


def rule_number_words(t):
    """'three (3) years' -> '3 years', 'three to five years' -> '3 to 5 years'."""
    t = NUMWORD_RE.sub(lambda m: str(NUM_WORDS[m.group(1).lower()]), t)
    return re.sub(r"(\d{1,2})\s*\(\s*\d{1,2}\s*\)", r"\1", t)


BOILERPLATE_RE = re.compile(
    r"equal (?:employment )?opportunity|\beeo\b|affirmative action|without regard to|"
    r"regardless of (?:race|gender|sex|age|religion|color)|reasonable accommodation|protected (?:veteran|class)|"
    r"(?:does|do) not discriminate|e-verify|all qualified applicants|committed to (?:diversity|a diverse|creating an inclusive)",
    re.I)
KEEP_RE = re.compile(r"experience|years|degree|bachelor|master|required|qualification", re.I)


def is_boilerplate(sentence):
    return bool(BOILERPLATE_RE.search(sentence)) and not KEEP_RE.search(sentence)


def rule_boilerplate(t):
    """Drop legal equal-opportunity sentences. A sentence that also mentions experience/degree/requirements is kept."""
    lines = []
    for line in t.split("\n"):
        sentences = re.split(r"(?<=[.!?])\s+", line)
        lines.append(" ".join(s for s in sentences if not is_boilerplate(s)))
    return "\n".join(lines)


def rule_symbols(t):
    """Keep letters, digits and the punctuation that carries meaning here (. , ; : ! ? ' ( ) / & + # % $ @ -)."""
    t = re.sub(r"[^A-Za-z0-9\s.,;:!?'\"()/&+#%$@-]", " ", t)
    return re.sub(r"([.,;:!?-])\1+", r"\1", t)


def rule_spaces(t):
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    return re.sub(r"\n{2,}", "\n", t).strip()


CLEAN_STEPS = [   # (key, label for the report, function)
    ("unicode", "Unicode, HTML entities, bullets, non-ASCII", rule_unicode),
    ("markup", "HTML tags and markdown", rule_markup),
    ("contacts", "URLs, e-mails, phone numbers", rule_contacts),
    ("numwords", "Spelled-out numbers before 'years'", rule_number_words),
    ("boilerplate", "Equal-opportunity boilerplate", rule_boilerplate),
    ("symbols", "Special symbols, repeated punctuation", rule_symbols),
    ("spaces", "Whitespace and blank lines", rule_spaces),
]


def clean_text(text, skip=()):
    """Apply every cleaning rule in order (rules named in `skip` are left out - used for the ablation)."""
    for key, _, func in CLEAN_STEPS:
        if key not in skip:
            text = func(text)
    return text


# ----------------------------------------------------------------------------
# 5) STOP-WORD LISTS
# ----------------------------------------------------------------------------
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS   # noqa: E402

DEFAULT_STOP = set(ENGLISH_STOP_WORDS)

# Words that a generic list deletes but that carry the seniority signal in a job description.
PROTECTED_WHY = {
    "no": "no experience required", "not": "experience not required", "nor": "neither a degree nor experience",
    "none": "none required", "never": "never managed a team", "without": "without prior experience",
    "or": "degree or equivalent experience", "at": "at least 3 years", "least": "at least 3 years",
    "more": "more than 5 years", "than": "more than 5 years", "over": "over 10 years",
    "less": "less than 2 years", "up": "up to 2 years", "under": "under the guidance of",
    "several": "several years of experience", "many": "many years of experience",
    "few": "a few years of experience", "some": "some experience preferred",
    "any": "any relevant experience", "must": "must have 5 years", "should": "should have experience",
    "may": "may be required", "can": "can work independently", "own": "own the roadmap",
    "full": "full ownership of", "top": "top-level stakeholders",
}
NUMBER_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "fifteen", "twenty", "thirty", "forty", "fifty", "hundred"}
PROTECTED = (set(PROTECTED_WHY) | NUMBER_WORDS) & DEFAULT_STOP
CUSTOM_STOP = DEFAULT_STOP - PROTECTED


# ----------------------------------------------------------------------------
# 6) EXPERIENCE EVIDENCE: "N years" expressions close to the word "experience"
# ----------------------------------------------------------------------------
EXP_RE = re.compile(r"(?<!\d)(\d{1,2})\s*\+?\s*(?:-|to)?\s*(\d{1,2})?\s*\+?\s*(?:years?|yrs?)\b")


def find_experience_spans(text):
    """List of (start, end, years) for every 'N years' expression with the word 'experience' within 80 characters.
    '3-5 years' -> 3 (lower bound). Works on cleaned text, where spelled-out numbers are already digits."""
    low = text.lower()
    spans = []
    for m in EXP_RE.finditer(low):
        start, end = m.start(), m.end()
        years = int(m.group(1))
        if years <= 20 and "experience" in low[max(0, start - 80): end + 80]:
            spans.append((start, end, years))
    return spans


def max_years(text):
    spans = find_experience_spans(text)
    return max((s[2] for s in spans), default=np.nan)
