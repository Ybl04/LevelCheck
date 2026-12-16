"""
LevelCheck - Week 3 (part 2): linguistic analysis and exploratory text analysis
===============================================================================
Usage:   python week3_analysis.py          (run week3_preprocess.py first; takes about 5-10 minutes)

Needs:   pandas numpy matplotlib spacy wordcloud   +  python -m spacy download en_core_web_sm

Sections (same order as the report):
  A. vocabulary and word frequency (Zipf curve, class vocabularies, distinctive words, word clouds)
  B. text length after processing, and WHERE in the text the experience requirement appears
  C. n-grams (phrases) overall and per class
  D. cue words for seniority (leadership vs. junior vocabulary) per class
  E. linguistic analysis with spaCy on a stratified sample: POS tags, modals, verbs, NER,
     and a custom matcher for degrees (built-in NER is compared with our rules)
  F. experience requirement per class using the cleaned text
"""

import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import spacy
from spacy.matcher import Matcher
from spacy.util import filter_spans

try:
    from wordcloud import WordCloud
    HAVE_WORDCLOUD = True
except ImportError:
    HAVE_WORDCLOUD = False
    print("(wordcloud is not installed: pip install wordcloud - the word-cloud figure will be skipped)")

from w3_common import *      # helpers, cleaning rules, stop lists, find_experience_spans

SPACY_PER_CLASS = 1000       # documents per class for the spaCy analysis
NGRAM_PER_CLASS = 3000       # documents per class for the n-gram counts
LIMIT_WORDS = 380            # about 512 word pieces for a transformer (assuming ~1.35 pieces per word)
summary = []


def say(line):
    line = str(line).replace("\\%", "%").replace("\\,", ",")
    print(line)
    summary.append(line)


def log_odds_z(c_in, c_out, prior, min_count=20, alpha0=500.0):
    """Log-odds ratio with an informative Dirichlet prior (Monroe et al., 2008).
    Positive z = the item is used more in the class than in the other classes; a z-score above ~2 is a reliable difference.
    Unlike raw frequency, it does not just return the words that every class uses (the, team, experience)."""
    n_in, n_out, n_prior = sum(c_in.values()), sum(c_out.values()), sum(prior.values())
    z = {}
    for w, p in prior.items():
        if p < min_count:
            continue
        a = alpha0 * p / n_prior
        y_in, y_out = c_in.get(w, 0), c_out.get(w, 0)
        l_in = np.log((y_in + a) / (n_in + alpha0 - y_in - a))
        l_out = np.log((y_out + a) / (n_out + alpha0 - y_out - a))
        z[w] = (l_in - l_out) / np.sqrt(1 / (y_in + a) + 1 / (y_out + a))
    return z


def top_by_class(counters, n_top, min_count=20):
    """For every class: the n_top items with the highest log-odds z-score."""
    prior = sum(counters.values(), Counter())
    out = {}
    for cls in CLASS_ORDER:
        z = log_odds_z(counters[cls], prior - counters[cls], prior, min_count)
        out[cls] = sorted(z.items(), key=lambda x: -x[1])[:n_top]
    return out


# ----------------------------------------------------------------------------
# LOAD
# ----------------------------------------------------------------------------
print("Loading", PROCESSED_FILE, "...")
df = pd.read_csv(PROCESSED_FILE)
df["text_clean"] = df["text_clean"].fillna("")
df["text_lemma"] = df["text_lemma"].fillna("")
put("AnalysisN", fmt_int(len(df)))
counts4 = df["level4"].value_counts().reindex(CLASS_ORDER)
put("ClassCounts", ", ".join(f"{c}: {fmt_int(counts4[c])}" for c in CLASS_ORDER))

# ----------------------------------------------------------------------------
# A. VOCABULARY AND WORD FREQUENCY
# ----------------------------------------------------------------------------
print("A. Vocabulary and word frequency ...")
class_counters = {c: Counter() for c in CLASS_ORDER}
for cls, text in zip(df["level4"], df["text_lemma"]):
    class_counters[cls].update(text.split())
overall = sum(class_counters.values(), Counter())
total_tokens = sum(overall.values())

# Zipf curve and coverage
sorted_counts = np.array(sorted(overall.values(), reverse=True))
cum = np.cumsum(sorted_counts) / sorted_counts.sum()
for share, word in ((0.5, "Fifty"), (0.8, "Eighty"), (0.9, "Ninety")):
    put("Cover" + word, fmt_int(int(np.searchsorted(cum, share)) + 1))
plt.figure(figsize=(5.5, 3.6))
ranks = np.arange(1, len(sorted_counts) + 1)
plt.loglog(ranks, sorted_counts, color="#4C72B0", label="observed")
plt.loglog(ranks, sorted_counts[0] / ranks, "--", color="gray", label="ideal Zipf (slope -1)")
plt.xlabel("Rank of the word (log)")
plt.ylabel("Frequency (log)")
plt.title("Rank-frequency distribution of the normalized vocabulary", fontsize=10)
plt.legend(fontsize=8)
save_fig("zipf.png")
put("HapaxFinalPct", fmt_pct(float((sorted_counts == 1).mean() * 100)))

# vocabulary per class and overlap
types5 = {c: {w for w, n in class_counters[c].items() if n >= 5} for c in CLASS_ORDER}
all5 = set().union(*types5.values())
in_all = {w for w in all5 if all(w in types5[c] for c in CLASS_ORDER)}
put("VocabAllFourPct", fmt_pct(len(in_all) / len(all5) * 100))
rows = []
for a in CLASS_ORDER:
    rows.append([tex_escape(a), fmt_int(len(class_counters[a])), fmt_int(len(types5[a]))] +
                [f"{len(types5[a] & types5[b]) / len(types5[a] | types5[b]):.2f}" for b in CLASS_ORDER])
write_table("vocab_overlap.tex", ["Class", "Types", "Types $\\geq$5"] + CLASS_ORDER, rows, "lrrcccc",
            "Vocabulary per class and Jaccard overlap between the class vocabularies (types occurring at least 5 times).",
            "tab:overlap")

# most frequent words with their rate in every class
rows = []
class_tokens = {c: sum(class_counters[c].values()) for c in CLASS_ORDER}
for w, n in overall.most_common(15):
    rows.append([tex_escape(w), fmt_int(n)] + [f"{class_counters[c][w] / class_tokens[c] * 10000:.0f}" for c in CLASS_ORDER])
write_table("top_words.tex", ["Word (lemma)", "Frequency"] + [c + " /10k" for c in CLASS_ORDER], rows, "lrrrrr",
            "Most frequent normalized words and their rate per 10,000 tokens in each class.", "tab:topwords")

# distinctive words: log-odds instead of raw frequency
distinct = top_by_class(class_counters, 40)
rows = [[tex_escape(distinct[c][i][0]) for c in CLASS_ORDER] for i in range(10)]
write_table("distinct_words.tex", CLASS_ORDER, rows, "llll",
            "Ten most distinctive words per class (log-odds z-score against the other classes).", "tab:distinct")

if HAVE_WORDCLOUD:
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6))
    for ax, cls in zip(axes.ravel(), CLASS_ORDER):
        freq = {w: max(z, 0.1) for w, z in distinct[cls]}
        cloud = WordCloud(width=700, height=420, background_color="white", colormap="viridis",
                          random_state=SEED).generate_from_frequencies(freq)
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(cls, fontsize=11)
        ax.axis("off")
    save_fig("wordclouds.png")

# ----------------------------------------------------------------------------
# B. LENGTH AFTER PROCESSING AND POSITION OF THE REQUIREMENT
# ----------------------------------------------------------------------------
print("B. Length and position of the requirement ...")
rows = []
for c in CLASS_ORDER:
    g = df[df["level4"] == c]
    rows.append([tex_escape(c), fmt_int(g["n_words_raw"].median()), fmt_int(g["n_words_clean"].median()),
                 fmt_int(g["n_tokens"].median()), fmt_pct((1 - g["n_tokens"].sum() / g["n_words_raw"].sum()) * 100)])
write_table("lengths_w3.tex", ["Class", "Raw words", "Cleaned words", "Final tokens", "Reduction"], rows, "lrrrr",
            "Median document length at each stage (words or tokens) and total reduction from raw words to final tokens.",
            "tab:lengthsw")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
cap = df["n_words_raw"].quantile(0.99)
axes[0].hist(df["n_words_raw"].clip(upper=cap), bins=50, alpha=0.6, label="raw words", color="#C44E52")
axes[0].hist(df["n_words_clean"].clip(upper=cap), bins=50, alpha=0.6, label="cleaned words", color="#4C72B0")
axes[0].hist(df["n_tokens"].clip(upper=cap), bins=50, alpha=0.6, label="final tokens", color="#55A868")
axes[0].axvline(LIMIT_WORDS, color="black", ls="--", lw=1)
axes[0].text(LIMIT_WORDS, axes[0].get_ylim()[1] * 0.9, " ~512 word pieces", fontsize=7)
axes[0].set_xlabel("Length (clipped at 99th percentile)")
axes[0].set_ylabel("Documents")
axes[0].legend(fontsize=8)
axes[1].boxplot([df.loc[df["level4"] == c, "n_tokens"] for c in CLASS_ORDER], showfliers=False)
axes[1].set_xticklabels(CLASS_ORDER)
axes[1].set_ylabel("Final tokens per document")
save_fig("length_processing.png")

offsets, off_class = [], []
for text, cls in zip(df["text_clean"], df["level4"]):
    spans = find_experience_spans(text)
    if spans:
        start = max(spans, key=lambda s: s[2])[0]       # position of the most demanding requirement
        offsets.append(len(text[:start].split()))
        off_class.append(cls)
off = pd.DataFrame({"offset": offsets, "level4": off_class})
rows = []
for c in CLASS_ORDER + ["All"]:
    sub_all = df if c == "All" else df[df["level4"] == c]
    sub = off if c == "All" else off[off["level4"] == c]
    rows.append([tex_escape(c) if c != "All" else r"\textbf{All}",
                 fmt_pct((sub_all["n_words_clean"] > LIMIT_WORDS).mean() * 100), fmt_int(len(sub))] +
                [fmt_pct((sub["offset"] > k).mean() * 100) for k in (128, 256, LIMIT_WORDS)])
write_table("position.tex", ["Class", f"Docs $>$ {LIMIT_WORDS} words", "With requirement", "Req. after 128 w.",
                            "after 256 w.", f"after {LIMIT_WORDS} w."], rows, "lrrrrr",
            "Position of the most demanding experience requirement (words from the start of the cleaned text).",
            "tab:position")
put("LongDocPct", fmt_pct((df["n_words_clean"] > LIMIT_WORDS).mean() * 100))
put("ReqBeyondTwoFiftySix", fmt_pct((off["offset"] > 256).mean() * 100))
put("ReqBeyondLimit", fmt_pct((off["offset"] > LIMIT_WORDS).mean() * 100))
put("LimitWords", str(LIMIT_WORDS))
put("MedianOffset", fmt_int(off["offset"].median()))

plt.figure(figsize=(5.5, 3.4))
xs = np.sort(off["offset"].values)
plt.plot(xs, np.arange(1, len(xs) + 1) / len(xs) * 100, color="#4C72B0")
plt.axvline(LIMIT_WORDS, color="black", ls="--", lw=1)
plt.xlim(0, max(1000, LIMIT_WORDS * 1.5))
plt.xlabel("Position of the requirement (words from the start)")
plt.ylabel("% of documents (cumulative)")
plt.title("Where does the experience requirement appear?", fontsize=10)
save_fig("requirement_position.png")

# ----------------------------------------------------------------------------
# C. N-GRAMS (stop-words KEPT: phrases such as 'at least 3 years' need them)
# ----------------------------------------------------------------------------
print("C. N-grams ...")
parts = []
for c in CLASS_ORDER:
    g = df[df["level4"] == c]
    parts.append(g.sample(min(len(g), NGRAM_PER_CLASS), random_state=SEED))
ng_df = pd.concat(parts)
TOKEN = re.compile(r"[a-z]+|\d+|\+")


def doc_ngrams(text, n):
    tokens = TOKEN.findall(text.lower())
    grams = {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)
             if not all(t in CUSTOM_STOP for t in tokens[i:i + n])}
    return grams        # a set: document frequency, not raw count


bigrams = {c: Counter() for c in CLASS_ORDER}
trigrams = {c: Counter() for c in CLASS_ORDER}
for cls, text in zip(ng_df["level4"], ng_df["text_clean"]):
    bigrams[cls].update(doc_ngrams(text, 2))
    trigrams[cls].update(doc_ngrams(text, 3))
bi_all = sum(bigrams.values(), Counter())
tri_all = sum(trigrams.values(), Counter())
n_ng = len(ng_df)
rows = [[tex_escape(g), fmt_pct(n / n_ng * 100), tex_escape(t), fmt_pct(m / n_ng * 100)]
        for (g, n), (t, m) in zip(bi_all.most_common(12), tri_all.most_common(12))]
write_table("ngrams.tex", ["Bigram", "Docs", "Trigram", "Docs"], rows, "lrlr",
            "Most frequent bigrams and trigrams (share of the sampled documents containing them; stop-words kept).",
            "tab:ngrams")
put("NgramDocs", fmt_int(n_ng))
put("YoeDfPct", fmt_pct(tri_all.get("years of experience", 0) / n_ng * 100))

dist_bi = top_by_class(bigrams, 8, min_count=15)
fig, axes = plt.subplots(2, 2, figsize=(9, 5.4))
for ax, cls in zip(axes.ravel(), CLASS_ORDER):
    items = dist_bi[cls][::-1]
    ax.barh([w for w, _ in items], [z for _, z in items], color="#4C72B0")
    ax.set_title(cls, fontsize=10)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("log-odds z-score", fontsize=8)
save_fig("distinctive_bigrams.png")

# ----------------------------------------------------------------------------
# D. CUE WORDS: leadership vs. junior vocabulary per class
# ----------------------------------------------------------------------------
print("D. Seniority cue words ...")
low = df["text_clean"].str.lower()
LEADERSHIP = [("lead / leading / led", r"\b(?:lead|leads|leading|led)\b"), ("manage / management", r"\bmanag\w*"),
              ("mentor / coach", r"\b(?:mentor\w*|coach\w*)\b"), ("own / ownership", r"\bown(?:s|ed|ership)?\b"),
              ("strategy / strategic", r"\bstrateg\w*"), ("stakeholders", r"\bstakeholders?\b"),
              ("direct reports", r"\bdirect reports?\b"), ("cross-functional", r"\bcross[- ]functional\b"),
              ("budget", r"\bbudgets?\b"), ("roadmap", r"\broadmaps?\b")]
JUNIOR = [("assist / support", r"\b(?:assist\w*|support\w*)\b"), ("learn / training", r"\b(?:learn\w*|training)\b"),
          ("entry-level / graduate", r"\bentry[- ]level\b|\bgraduates?\b"), ("intern / internship", r"\bintern(?:s|ship)?\b"),
          ("under guidance / supervision", r"\bunder (?:the )?(?:guidance|supervision|direction)\b")]
for fname, cues, caption, label in [("leadership_cues.tex", LEADERSHIP, "Leadership and ownership cues: share of documents containing them.", "tab:lead"),
                                    ("junior_cues.tex", JUNIOR, "Junior-level cues: share of documents containing them.", "tab:junior")]:
    rows = []
    for name, pattern in cues:
        by_class = low.str.contains(pattern, regex=True).groupby(df["level4"]).mean().reindex(CLASS_ORDER) * 100
        rows.append([tex_escape(name)] + [fmt_pct(v) for v in by_class])
        if name == "own / ownership":
            put("OwnEntry", fmt_pct(by_class["Entry"]))
            put("OwnDirector", fmt_pct(by_class["Director+"]))
    write_table(fname, ["Cue"] + CLASS_ORDER, rows, "lrrrr", caption, label)

# ----------------------------------------------------------------------------
# E. LINGUISTIC ANALYSIS WITH spaCy (stratified sample)
# ----------------------------------------------------------------------------
print("E. spaCy analysis on a stratified sample (a few minutes) ...")
nlp = spacy.load("en_core_web_sm", disable=["parser"])
DEGREE_PATTERNS = {
    "HIGHSCHOOL": [[{"LOWER": "high"}, {"LOWER": "school"}], [{"LOWER": "ged"}]],
    "ASSOCIATE": [[{"LOWER": "associate"}, {"LOWER": {"IN": ["degree", "'s", "s"]}}]],
    "BACHELOR": [[{"LOWER": {"IN": ["bachelor", "bachelors", "bsc", "b.s.", "b.sc."]}}]],
    "MASTER": [[{"LOWER": {"IN": ["masters", "msc", "m.s.", "m.sc.", "mba"]}}],
               [{"LOWER": "master"}, {"LOWER": {"IN": ["'s", "s", "degree", "of"]}}]],
    "DOCTORATE": [[{"LOWER": {"IN": ["phd", "ph.d.", "ph.d", "doctorate", "doctoral"]}}]],
}
DEGREE_LEVEL = {"HIGHSCHOOL": 1, "ASSOCIATE": 2, "BACHELOR": 3, "MASTER": 4, "DOCTORATE": 5}
DEGREE_NAMES = ["None", "High school", "Associate", "Bachelor", "Master", "Doctorate"]
matcher = Matcher(nlp.vocab)
for key, patterns in DEGREE_PATTERNS.items():
    matcher.add(key, patterns)

parts = []
for c in CLASS_ORDER:
    g = df[df["level4"] == c]
    parts.append(g.sample(min(len(g), SPACY_PER_CLASS), random_state=SEED))
sp = pd.concat(parts).reset_index(drop=True)

pos_counts = {c: Counter() for c in CLASS_ORDER}
modal_counts = {c: Counter() for c in CLASS_ORDER}
verb_counts = {c: Counter() for c in CLASS_ORDER}
n_tok = Counter()
ner_labels = Counter()
exp_ner = Counter()        # label of the entity that overlaps an experience expression ("none" if no entity)
deg_ner = Counter()
degree_level = {c: Counter() for c in CLASS_ORDER}
MODALS = ["must", "should", "will", "can", "may", "would", "could"]


def overlapping_label(start, end, ents):
    for e in ents:
        if e.start_char < end and e.end_char > start:
            return e.label_
    return "none"


t0 = time.time()
for cls, doc in zip(sp["level4"], nlp.pipe(sp["text_clean"].tolist(), batch_size=32)):
    for tok in doc:
        if tok.is_space or tok.is_punct:
            continue
        pos_counts[cls][tok.pos_] += 1
        n_tok[cls] += 1
        if tok.tag_ == "MD" and tok.lower_ in MODALS:
            modal_counts[cls][tok.lower_] += 1
        if tok.pos_ == "VERB" and tok.is_alpha:
            verb_counts[cls][tok.lemma_.lower()] += 1
    ner_labels.update(e.label_ for e in doc.ents)
    for start, end, _ in find_experience_spans(doc.text):
        exp_ner[overlapping_label(start, end, doc.ents)] += 1
    matches = matcher(doc)
    key_of = {(s, e): nlp.vocab.strings[mid] for mid, s, e in matches}          # (start, end) -> degree key
    best = 0
    for span in filter_spans([doc[s:e] for _, s, e in matches]):               # longest non-overlapping matches
        deg_ner[overlapping_label(span.start_char, span.end_char, doc.ents)] += 1
        best = max(best, DEGREE_LEVEL[key_of[(span.start, span.end)]])
    degree_level[cls][best] += 1
say(f"spaCy analysis of {len(sp)} documents took {time.time() - t0:.0f}s")

# POS distribution
top_pos = [p for p, _ in sum(pos_counts.values(), Counter()).most_common(9)]
rows = [[p] + [fmt_pct(pos_counts[c][p] / n_tok[c] * 100) for c in CLASS_ORDER] for p in top_pos]
write_table("pos_by_class.tex", ["POS tag"] + CLASS_ORDER, rows, "lrrrr",
            "Part-of-speech distribution (share of tokens, universal POS tags; spaCy en\\_core\\_web\\_sm).", "tab:pos")

# modals
rows = [[m] + [f"{modal_counts[c][m] / n_tok[c] * 1000:.1f}" for c in CLASS_ORDER] for m in MODALS]
write_table("modals.tex", ["Modal verb"] + CLASS_ORDER, rows, "lrrrr",
            "Modal verbs per 1,000 tokens.", "tab:modals")

# distinctive verbs
dv = top_by_class(verb_counts, 8, min_count=10)
rows = [[tex_escape(dv[c][i][0]) if i < len(dv[c]) else "" for c in CLASS_ORDER] for i in range(8)]
write_table("verbs.tex", CLASS_ORDER, rows, "llll",
            "Most distinctive verbs per class (lemmas, log-odds z-score).", "tab:verbs")

# NER labels
NER_NOTE = {"ORG": "employers; also degrees ('Bachelor')", "DATE": "durations such as '5 years'", "CARDINAL": "bare numbers",
            "GPE": "cities and countries", "PERSON": "names; also job nouns", "NORP": "nationalities, groups",
            "MONEY": "salaries", "PERCENT": "percentages", "TIME": "hours", "PRODUCT": "software and tools",
            "LAW": "regulations", "QUANTITY": "measures", "WORK_OF_ART": "mostly noise", "EVENT": "events", "FAC": "buildings"}
tot_ents = sum(ner_labels.values())
rows = [[tex_escape(l), fmt_int(n), fmt_pct(n / tot_ents * 100), tex_escape(NER_NOTE.get(l, ""))] for l, n in ner_labels.most_common(8)]
write_table("ner_labels.tex", ["Label", "Entities", "Share", "Typically"], rows, "lrrl",
            "Entity labels predicted by the built-in spaCy model on the sample.", "tab:ner")

# coverage of our targets by the built-in NER
n_exp, n_deg = sum(exp_ner.values()), sum(deg_ner.values())


def cov_row(name, counter):
    n = sum(counter.values())
    groups = ["none", "DATE", "CARDINAL", "ORG", "PERSON"]
    shown = [counter.get(g, 0) for g in groups]
    return [name, fmt_int(n)] + [fmt_pct(v / max(n, 1) * 100) for v in shown + [n - sum(shown)]]


rows = [cov_row("Experience expressions (regex)", exp_ner), cov_row("Degree mentions (custom matcher)", deg_ner)]
write_table("ner_coverage.tex", ["Found by our rules", "Found", "None", "DATE", "CARD.", "ORG", "PERS.", "Other"],
            rows, "p{3.6cm}rrrrrrr", "Label given by the built-in NER to the spans that our own rules find.", "tab:nercov")
put("ExpFound", fmt_int(n_exp))
put("ExpNerNonePct", fmt_pct(exp_ner.get("none", 0) / max(n_exp, 1) * 100))
put("ExpNerDatePct", fmt_pct(exp_ner.get("DATE", 0) / max(n_exp, 1) * 100))
put("DegFound", fmt_int(n_deg))
put("DegNerNonePct", fmt_pct(deg_ner.get("none", 0) / max(n_deg, 1) * 100))
put("DegNerOrgPct", fmt_pct(deg_ner.get("ORG", 0) / max(n_deg, 1) * 100))

# highest degree level per class
rows, shares = [], {}
for c in CLASS_ORDER:
    n = sum(degree_level[c].values())
    shares[c] = [degree_level[c].get(k, 0) / n * 100 for k in range(6)]
    rows.append([tex_escape(c)] + [fmt_pct(v) for v in shares[c]])
write_table("degree_by_class.tex", ["Class"] + DEGREE_NAMES, rows, "lrrrrrr",
            "Highest degree level mentioned (custom matcher, sample).", "tab:degree")
plt.figure(figsize=(6.5, 3.4))
bottom = np.zeros(len(CLASS_ORDER))
for k, color in zip(range(6), ["#CCCCCC", "#8DA0CB", "#66C2A5", "#4C72B0", "#DD8452", "#C44E52"]):
    vals = np.array([shares[c][k] for c in CLASS_ORDER])
    plt.bar(CLASS_ORDER, vals, bottom=bottom, label=DEGREE_NAMES[k], color=color)
    bottom += vals
plt.ylabel("% of documents")
plt.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
plt.title("Highest degree level mentioned, by class", fontsize=10)
save_fig("degree_by_class.png")
put("SpacyN", fmt_int(len(sp)))
put("BachEntry", fmt_pct(shares["Entry"][3]))
put("MasterPlusDirector", fmt_pct(shares["Director+"][4] + shares["Director+"][5]))

# ----------------------------------------------------------------------------
# F. EXPERIENCE REQUIREMENT PER CLASS (cleaned text, full corpus)
# ----------------------------------------------------------------------------
rows, st = [], {}
for c in CLASS_ORDER:
    y = df.loc[df["level4"] == c, "years"]
    st[c] = [y.notna().mean() * 100, (y >= 2).mean() * 100, (y >= 3).mean() * 100, (y >= 5).mean() * 100, y.median()]
    rows.append([tex_escape(c), fmt_int(len(y)), fmt_pct(st[c][0]), "-" if pd.isna(st[c][4]) else f"{st[c][4]:.0f}",
                 fmt_pct(st[c][1]), fmt_pct(st[c][2]), fmt_pct(st[c][3])])
write_table("years_w3.tex", ["Class", "Documents", "Explicit req.", "Median yrs", "$\\geq$2 yrs", "$\\geq$3 yrs", "$\\geq$5 yrs"],
            rows, "lrrrrrr", "Experience requirement per class, extracted from the cleaned text (refines the Week 2 preview).",
            "tab:yearsw")
put("EntryExplicitW", fmt_pct(st["Entry"][0]))
put("EntryGeThreeW", fmt_pct(st["Entry"][2]))
put("EntryGeFiveW", fmt_pct(st["Entry"][3]))

# ----------------------------------------------------------------------------
# WRITE
# ----------------------------------------------------------------------------
write_numbers("numbers_w3b.tex")
say("=" * 60)
say("WEEK 3 / PART 2 SUMMARY")
say("=" * 60)
say(f"Corpus: {len(df):,} documents ({numbers['ClassCounts']})")
say(f"Types covering 50/80/90% of tokens: {numbers['CoverFifty']} / {numbers['CoverEighty']} / {numbers['CoverNinety']}; hapax {numbers['HapaxFinalPct']}")
say(f"Vocabulary (types>=5) present in all four classes: {numbers['VocabAllFourPct']}")
say("Distinctive words: " + " | ".join(f"{c}: " + ", ".join(w for w, _ in distinct[c][:6]) for c in CLASS_ORDER))
say("Distinctive bigrams: " + " | ".join(f"{c}: " + ", ".join(w for w, _ in dist_bi[c][:4]) for c in CLASS_ORDER))
say(f"Documents longer than {LIMIT_WORDS} words: {numbers['LongDocPct']}; requirement after {LIMIT_WORDS} words in {numbers['ReqBeyondLimit']} of documents with one; median position {numbers['MedianOffset']} words")
say(f"Built-in NER on experience expressions: no entity {numbers['ExpNerNonePct']}, DATE {numbers['ExpNerDatePct']} ({numbers['ExpFound']} found)")
say(f"Built-in NER on degree mentions: no entity {numbers['DegNerNonePct']}, ORG {numbers['DegNerOrgPct']} ({numbers['DegFound']} found)")
for c in CLASS_ORDER:
    say(f"Experience [{c}]: explicit {st[c][0]:.1f}% | >=3y {st[c][2]:.1f}% | >=5y {st[c][3]:.1f}% | highest degree: " +
        ", ".join(f"{DEGREE_NAMES[k]} {shares[c][k]:.0f}%" for k in range(6)))
say(f"'own / ownership' cue: Entry {numbers['OwnEntry']} vs Director+ {numbers['OwnDirector']}")
with open("summary_w3b.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(summary) + "\n")
print("Analysis complete.")
