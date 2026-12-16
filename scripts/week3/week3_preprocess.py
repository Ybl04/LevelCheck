"""
LevelCheck - Week 3 (part 1): text cleaning and normalization
=============================================================
Usage:   python week3_preprocess.py postings.csv            (full run, about 20-40 minutes)
         python week3_preprocess.py postings.csv 3000       (quick test on 3000 documents)

Needs:   pandas numpy matplotlib scikit-learn nltk spacy  +  python -m spacy download en_core_web_sm

What it does, in the order of the report:
  1. rebuilds the Week 2 corpus (+ removes texts that appear with conflicting labels)
  2. applies the cleaning rules one by one and measures what each rule changes
  3. collects evidence for the stop-word decision (which "useless" words carry the signal?)
  4. ablation: reverses each design decision on a development sample and measures the effect
  5. normalizes the whole corpus (tokenization, lowercasing, stop-words, lemmatization)
  6. saves corpus_processed.csv.gz (input of week3_analysis.py and of Week 4)

Design rule: every step is STATELESS (it learns nothing from the data), so applying it before the
train/test split cannot leak information. Anything that learns from data (vocabulary, min_df, IDF)
is left for Week 4, after the split.
"""

import re
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import spacy
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from w3_common import *      # helpers, cleaning rules, stop lists (see w3_common.py)

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "postings.csv"
MAX_DOCS = int(sys.argv[2]) if len(sys.argv) > 2 else None   # limit for a quick test run
MIN_WORDS = 30          # documents shorter than this after cleaning are dropped (justified in step 2)
ABL_PER_CLASS = 1500    # development sample for the ablation: documents per class
CV_FOLDS = 4
NPROC = 1               # spaCy worker processes for the full corpus (raise it if your CPU has cores to spare)

summary = []


def say(line):
    line = str(line).replace("\\%", "%").replace("\\,", ",")
    print(line)
    summary.append(line)


# ----------------------------------------------------------------------------
# 1) CORPUS
# ----------------------------------------------------------------------------
print("1/6 Loading and filtering (Week 2 funnel + conflicting duplicates) ...")
df, funnel, n_conf_rows, n_conf_groups = load_corpus(CSV_PATH)
if MAX_DOCS:
    df = df.sample(min(MAX_DOCS, len(df)), random_state=SEED).reset_index(drop=True)
    say(f"(quick test: using a random sample of {len(df)} documents)")
put("ConflictRows", fmt_int(n_conf_rows))
put("ConflictGroupsW", fmt_int(n_conf_groups))
write_table("funnel_w3.tex", ["Step", "Postings", "Kept (\\%)"],
            [[tex_escape(n), fmt_int(v), fmt_pct(v / funnel[0][1] * 100)] for n, v in funnel],
            "lrr", "Corpus construction: Week 2 filters plus removal of conflicting duplicates.", "tab:funnelw")

# ----------------------------------------------------------------------------
# 2) CLEANING - apply every rule, measure what it changes
# ----------------------------------------------------------------------------
print("2/6 Cleaning ...")
raw_texts = df["description"].tolist()
total_chars = sum(len(t) for t in raw_texts)
current = raw_texts
rows = []
for key, label, func in CLEAN_STEPS:
    new = [func(t) for t in current]
    changed = sum(a != b for a, b in zip(current, new))
    removed = sum(len(a) - len(b) for a, b in zip(current, new))
    rows.append([tex_escape(label), fmt_pct(changed / len(current) * 100), fmt_pct(removed / total_chars * 100)])
    put("Chg" + key.capitalize(), fmt_pct(changed / len(current) * 100))
    current = new
df["text_clean"] = current
rows.append([r"\textbf{All rules}", "", fmt_pct((total_chars - sum(len(t) for t in current)) / total_chars * 100)])
write_table("cleaning_steps.tex", ["Rule (in order of application)", "Documents changed", "Characters removed"],
            rows, "lrr", "Effect of each cleaning rule on the %s documents." % fmt_int(len(df)), "tab:cleaning")

df["n_words_raw"] = df["description"].str.split().str.len()
df["n_words_clean"] = df["text_clean"].str.split().str.len()
put("WordsRemovedPct", fmt_pct((1 - df["n_words_clean"].sum() / df["n_words_raw"].sum()) * 100))

# boilerplate: is it spread evenly over the classes? (if yes, it carries no signal)
df["has_eeo"] = [bool(BOILERPLATE_RE.search(t)) for t in raw_texts]
eeo_by_class = df.groupby("level4")["has_eeo"].mean().reindex(CLASS_ORDER) * 100
put("EeoPct", fmt_pct(df["has_eeo"].mean() * 100))
put("EeoMinPct", fmt_pct(eeo_by_class.min()))
put("EeoMaxPct", fmt_pct(eeo_by_class.max()))

# very short documents
df["years"] = df["text_clean"].apply(max_years)
short = df["n_words_clean"] < MIN_WORDS
put("MinWords", str(MIN_WORDS))
put("ShortDropN", fmt_int(short.sum()))
put("ShortYearsPct", fmt_pct(df.loc[short, "years"].notna().mean() * 100 if short.any() else 0))
put("AllYearsPct", fmt_pct(df["years"].notna().mean() * 100))
df = df[~short].reset_index(drop=True)
put("CorpusN", fmt_int(len(df)))

# ----------------------------------------------------------------------------
# 3) EVIDENCE FOR THE STOP-WORD DECISION
# ----------------------------------------------------------------------------
print("3/6 Stop-word evidence ...")
exp_counter = Counter()
for t in df["text_clean"]:
    for sentence in re.split(r"[.\n;]", t.lower()):
        if "experience" in sentence and re.search(r"\d|year", sentence):
            exp_counter.update(re.findall(r"[a-z]+", sentence))
total_tok = sum(exp_counter.values())
removed_default = sum(c for w, c in exp_counter.items() if w in DEFAULT_STOP)
removed_protected = sum(c for w, c in exp_counter.items() if w in PROTECTED)
put("ExpSentTokens", fmt_int(total_tok))
put("ExpSentStopPct", fmt_pct(removed_default / total_tok * 100))
put("ProtectedOfRemovedPct", fmt_pct(removed_protected / max(removed_default, 1) * 100))
put("NProtected", str(len(PROTECTED)))
put("NDefaultStop", str(len(DEFAULT_STOP)))

top_protected = sorted(((w, c) for w, c in exp_counter.items() if w in PROTECTED), key=lambda x: -x[1])[:12]
rows = [[tex_escape(w), fmt_int(c), fmt_pct(c / total_tok * 100),
         tex_escape(PROTECTED_WHY.get(w, "spelled-out number, e.g. 'five years'"))] for w, c in top_protected]
write_table("protected_words.tex", ["Word", "Occurrences", "Share", "Typical phrase"], rows, "lrrl",
            "Words deleted by the default stop list inside experience sentences, with their role.", "tab:protected")

low = df["text_clean"].str.lower()
PHRASES = [
    ("Negated experience (no / not / without)", r"\b(?:no|not|without)\b[^.\n]{0,25}\bexperience\b|\bexperience\b[^.\n]{0,25}\bnot (?:required|necessary|needed)"),
    ("``at least'' / ``minimum'' + years", r"\b(?:at least|minimum(?: of)?)\s+\d{1,2}\+?\s*(?:years?|yrs?)"),
    ("``more than'' / ``over'' + years", r"\b(?:more than|over)\s+\d{1,2}\s*(?:years?|yrs?)"),
    ("``or equivalent / related / relevant''", r"\bor (?:equivalent|related|relevant)\b"),
    ("Hard requirement (must / required)", r"\b(?:must|required)\b"),
    ("Soft requirement (preferred / a plus)", r"\b(?:preferred|nice to have|a plus|desirable)\b"),
]
rows = []
for name, pattern in PHRASES:
    hit = low.str.contains(pattern, regex=True)
    by_class = hit.groupby(df["level4"]).mean().reindex(CLASS_ORDER) * 100
    rows.append([name] + [fmt_pct(v) for v in by_class])
write_table("protected_phrases.tex", ["Phrase using protected words"] + CLASS_ORDER, rows, "lrrrr",
            "Share of documents of each class containing phrases built from words a default stop list deletes.",
            "tab:phrases")

# ----------------------------------------------------------------------------
# 4) ABLATION: reverse each decision on a development sample and measure the effect
# ----------------------------------------------------------------------------
print("4/6 Ablation on a development sample (several minutes) ...")
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])      # tokenizer + tagger + lemmatizer
stemmer = SnowballStemmer("english")
stem_cache = {}


def stem(word):
    if word not in stem_cache:
        stem_cache[word] = stemmer.stem(word)
    return stem_cache[word]


def doc_to_records(doc):
    """Keep only what we may need later: (lower form, lemma, kind). kind: a = word, d = digits, p = plus sign."""
    rec = []
    for tok in doc:
        txt = tok.text
        if txt == "+":
            rec.append(("+", "+", "p"))
        elif txt.isdigit():
            rec.append((txt, txt, "d"))
        elif tok.is_alpha:
            rec.append((sys.intern(txt.lower()), sys.intern(tok.lemma_.lower()), "a"))
    return rec


def build_tokens(rec, lemma_mode="lemma", stop="custom", digits="short"):
    """The normalization step. lemma_mode: lemma | stem | lower.  stop: custom | default | none.
    digits: short (<=2 digits kept) | none | all."""
    stop_set = {"custom": CUSTOM_STOP, "default": DEFAULT_STOP, "none": set()}[stop]
    out = []
    for low_form, lemma, kind in rec:
        if kind == "p":
            if digits != "none":
                out.append("+")
        elif kind == "d":
            if digits == "all" or (digits == "short" and len(low_form) <= 2):
                out.append(low_form)
        elif low_form not in stop_set:
            out.append(lemma if lemma_mode == "lemma" else stem(low_form) if lemma_mode == "stem" else low_form)
    return out


def parse_records(texts, n_process=1):
    return [doc_to_records(d) for d in nlp.pipe(texts, batch_size=64, n_process=n_process)]


parts = []
for cls in CLASS_ORDER:
    g = df[df["level4"] == cls]
    parts.append(g.sample(min(len(g), ABL_PER_CLASS), random_state=SEED))
dev = pd.concat(parts).reset_index(drop=True)
dev[["job_id"]].to_csv(DEV_IDS_FILE, index=False)
y_dev = dev["level4"].map({c: i for i, c in enumerate(CLASS_ORDER)}).values
put("DevN", fmt_int(len(dev)))

t0 = time.time()
rec_clean = parse_records(dev["text_clean"].tolist())
rec_noboiler = parse_records([clean_text(t, skip=("boilerplate",)) for t in dev["description"]])
rec_raw = parse_records(dev["description"].tolist())
say(f"Ablation parsing took {time.time() - t0:.0f}s for {len(dev)} documents x 3 versions")
PARSES = {"clean": rec_clean, "noboiler": rec_noboiler, "raw": rec_raw}

CHOSEN = dict(parse="clean", lemma="lemma", stop="custom", digits="short")
VARIANTS = [
    ("Chosen pipeline", {}),
    ("Digits and ``+'' removed (textbook)", dict(digits="none")),
    ("All numbers kept (salaries, dates, ...)", dict(digits="all")),
    ("Default stop list instead of ours", dict(stop="default")),
    ("No stop-word removal", dict(stop="none")),
    ("Stemming instead of lemmatization", dict(lemma="stem")),
    ("Lower-casing only (no lemmas)", dict(lemma="lower")),
    ("Boilerplate sentences kept", dict(parse="noboiler")),
    ("No cleaning at all (raw text)", dict(parse="raw")),
    ("Textbook recipe (all four reversed)", dict(parse="raw", lemma="stem", stop="default", digits="none")),
]


def evaluate(texts, seed):
    """TF-IDF (1-2 grams) + logistic regression, out-of-fold predictions. token_pattern keeps 1-character
    tokens such as '5' and '+', which scikit-learn's default pattern would silently delete."""
    model = make_pipeline(
        TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=3, sublinear_tf=True),
        OneVsRestClassifier(LogisticRegression(solver="liblinear", C=2.0, class_weight="balanced")))
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed)
    pred = cross_val_predict(model, texts, y_dev, cv=cv)
    return f1_score(y_dev, pred, average="macro"), cohen_kappa_score(y_dev, pred, weights="quadratic")


results = []
for name, change in VARIANTS:
    cfg = {**CHOSEN, **change}
    token_lists = [build_tokens(r, cfg["lemma"], cfg["stop"], cfg["digits"]) for r in PARSES[cfg["parse"]]]
    texts = [" ".join(t) for t in token_lists]
    f1, qwk = evaluate(texts, SEED)
    vocab = len(set(w for t in token_lists for w in t))
    results.append(dict(name=name, vocab=vocab, tokens=np.mean([len(t) for t in token_lists]), f1=f1, qwk=qwk,
                        texts=texts if name == "Chosen pipeline" else None))
    print(f"   {name}: macro-F1 {f1:.3f}")

# noise floor: same pipeline, different CV shuffling
f1_b, _ = evaluate(results[0]["texts"], SEED + 1)
noise = abs(f1_b - results[0]["f1"])
threshold = max(0.01, noise)
put("NoiseFloor", f"{threshold * 100:.1f}")
f1_ref = results[0]["f1"]

rows = []
for i, r in enumerate(results):
    delta = r["f1"] - f1_ref
    if i == 0:
        reading = "reference"
    elif delta < -threshold:
        reading = "worse: decision supported"
    elif delta > threshold:
        reading = "better: reconsider"
        say(f"WARNING: '{r['name']}' beats the chosen pipeline by {delta * 100:.1f} points - reconsider this decision")
    else:
        reading = "no measurable effect"
    r["delta"] = delta
    rows.append([tex_escape(r["name"]), fmt_int(r["vocab"]),
                 f"{r['tokens']:.0f}", f"{r['f1']:.3f}", f"{r['qwk']:.3f}", f"{delta * 100:+.1f}", reading])
write_table("ablation.tex", ["Variant", "Vocab.", "Tok./doc", "F1", "QWK", "$\\Delta$ F1", "Reading"],
            rows, "p{4.3cm}rrrrrp{2.6cm}",
            "Ablation on the development sample (4-fold cross-validation, TF-IDF + logistic regression). "
            "$\\Delta$ F1 is the change in macro-F1 points relative to the chosen pipeline.", "tab:ablation")
for key, idx in [("Digits", 1), ("AllNum", 2), ("DefStop", 3), ("NoStop", 4), ("Stem", 5), ("Lower", 6),
                 ("Boiler", 7), ("NoClean", 8), ("Textbook", 9)]:
    put("Delta" + key, f"{results[idx]['delta'] * 100:+.1f}")
put("ChosenF", f"{f1_ref:.3f}")
put("VocabChosen", fmt_int(results[0]["vocab"]))
put("VocabStem", fmt_int(results[5]["vocab"]))
put("VocabLower", fmt_int(results[6]["vocab"]))
put("VocabRaw", fmt_int(results[8]["vocab"]))

plt.figure(figsize=(7, 4))
names = [r["name"].replace("``", '"').replace("''", '"') for r in results][::-1]
vals = [r["f1"] for r in results][::-1]
colors = ["#55A868" if n == "Chosen pipeline" else "#4C72B0" for n in names]
plt.barh(names, vals, color=colors)
plt.axvspan(f1_ref - threshold, f1_ref + threshold, color="gray", alpha=0.2, label="noise floor")
plt.xlim(min(vals) - 0.03, max(vals) + 0.02)
plt.xlabel("Macro-F1 (development sample)")
plt.legend(fontsize=8, loc="lower right")
plt.title("Effect of reversing each preprocessing decision", fontsize=10)
save_fig("ablation.png")

# ----------------------------------------------------------------------------
# 5) NORMALIZE THE WHOLE CORPUS WITH THE CHOSEN PIPELINE
# ----------------------------------------------------------------------------
print("5/6 Normalizing the full corpus (tokenization, lowercasing, stop-words, lemmas) ...")
texts = df["text_clean"].tolist()
t0 = time.time()
list(nlp.pipe(texts[:200], batch_size=64))                 # timing probe
per_doc = (time.time() - t0) / min(200, len(texts))
say(f"Estimated time for {len(texts):,} documents: about {per_doc * len(texts) / NPROC / 60:.0f} minutes")
lemma_texts = []
for i, doc in enumerate(nlp.pipe(texts, batch_size=64, n_process=NPROC)):
    lemma_texts.append(" ".join(build_tokens(doc_to_records(doc), CHOSEN["lemma"], CHOSEN["stop"], CHOSEN["digits"])))
    if (i + 1) % 10000 == 0:
        print(f"   {i + 1:,} / {len(texts):,}")
df["text_lemma"] = lemma_texts
df["n_tokens"] = df["text_lemma"].str.split().str.len()

out = df[["job_id", "title", "formatted_experience_level", "level4", "n_words_raw", "n_words_clean",
          "n_tokens", "years", "text_clean", "text_lemma"]]
out.to_csv(PROCESSED_FILE, index=False, compression="gzip")
put("TokensMedian", fmt_int(df["n_tokens"].median()))

# vocabulary at each stage (same tokenizer for raw and cleaned so that the stages are comparable)
def vocab_stats(token_iter, n_docs):
    counter = Counter()
    for tokens in token_iter:
        counter.update(tokens)
    total = sum(counter.values())
    hapax = sum(1 for c in counter.values() if c == 1)
    return total, len(counter), hapax / len(counter) * 100, total / n_docs


simple = lambda t: re.findall(r"[a-z]+|\d+", t.lower())   # noqa: E731
stages = [("Raw descriptions", vocab_stats((simple(t) for t in df["description"]), len(df))),
          ("After cleaning", vocab_stats((simple(t) for t in df["text_clean"]), len(df))),
          ("After normalization (lemmas, our stop list)", vocab_stats((t.split() for t in df["text_lemma"]), len(df)))]
rows = [[tex_escape(n), fmt_int(s[0]), fmt_int(s[1]), fmt_pct(s[2]), f"{s[3]:.0f}"] for n, s in stages]
write_table("vocab_stages.tex", ["Stage", "Tokens", "Vocabulary", "Hapax", "Tokens/doc"], rows, "lrrrr",
            "Corpus size at each stage of the pipeline.", "tab:vocabstages")
put("VocabRawFull", fmt_int(stages[0][1][1]))
put("VocabCleanFull", fmt_int(stages[1][1][1]))
put("VocabFinalFull", fmt_int(stages[2][1][1]))
put("VocabReductionPct", fmt_pct((1 - stages[2][1][1] / stages[0][1][1]) * 100))

# ----------------------------------------------------------------------------
# 6) WRITE OUTPUT
# ----------------------------------------------------------------------------
print("6/6 Writing numbers_w3a.tex and summary_w3a.txt ...")
write_numbers("numbers_w3a.tex")
say("=" * 60)
say("WEEK 3 / PART 1 SUMMARY")
say("=" * 60)
for n, v in funnel:
    say(f"{n}: {v:,}")
say(f"Conflicting-label texts removed: {n_conf_rows:,} rows in {n_conf_groups:,} groups")
say(f"Documents shorter than {MIN_WORDS} words dropped: {numbers['ShortDropN']} (years mention in {numbers['ShortYearsPct']} of them vs {numbers['AllYearsPct']} overall)")
say(f"Final corpus: {len(df):,} documents | words removed by cleaning: {numbers['WordsRemovedPct']}")
say(f"EEO statement in {numbers['EeoPct']} of documents (by class: {numbers['EeoMinPct']} to {numbers['EeoMaxPct']})")
say(f"Default stop list deletes {numbers['ExpSentStopPct']} of tokens in experience sentences; {numbers['ProtectedOfRemovedPct']} of those deletions are protected words")
for r in results:
    say(f"Ablation | {r['name']}: macro-F1 {r['f1']:.3f} (delta {r.get('delta', 0) * 100:+.1f}), vocabulary {r['vocab']:,}")
say(f"Noise floor: +/-{numbers['NoiseFloor']} points")
say(f"Vocabulary: raw {numbers['VocabRawFull']} -> clean {numbers['VocabCleanFull']} -> final {numbers['VocabFinalFull']}")
with open("summary_w3a.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(summary) + "\n")
print("Done. Next: python week3_analysis.py")
