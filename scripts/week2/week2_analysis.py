import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")         
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# CONFIG - the only part you may want to edit
# ----------------------------------------------------------------------------
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "postings.csv"

# LinkedIn gives 6 levels; Week 1 promised 4 ordered classes -> merge the extremes.
LEVEL_ORDER = ["Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive"]
FOUR_CLASS_MAP = {
    "Internship": "Entry",
    "Entry level": "Entry",
    "Associate": "Associate",
    "Mid-Senior level": "Mid-Senior",
    "Director": "Director+",
    "Executive": "Director+",
}
CLASS_ORDER = ["Entry", "Associate", "Mid-Senior", "Director+"]

# columns we try to read (missing ones are simply skipped)
WANTED = ["job_id", "company_name", "title", "description", "formatted_experience_level",
          "listed_time", "location", "skills_desc", "work_type", "formatted_work_type",
          "max_salary", "med_salary", "min_salary", "views", "applies", "remote_allowed"]

COLUMN_DOC = {   # (role in the project, short description)
    "job_id": ("Metadata", "LinkedIn job identifier (unique key)"),
    "company_name": ("Metadata", "Employer name"),
    "title": ("Text (optional input)", "Job title"),
    "description": ("Text (main input)", "Full free-text job description"),
    "formatted_experience_level": ("Label", "Advertised seniority level (6 values)"),
    "listed_time": ("Metadata", "Listing timestamp (epoch, ms)"),
    "location": ("Metadata", "Job location as free text"),
    "skills_desc": ("Text (not used)", "Optional skills field"),
    "work_type": ("Metadata", "Contract type code"),
    "formatted_work_type": ("Metadata", "Contract type (full-time, part-time...)"),
    "max_salary": ("Metadata", "Maximum advertised salary"),
    "med_salary": ("Metadata", "Median advertised salary"),
    "min_salary": ("Metadata", "Minimum advertised salary"),
    "views": ("Metadata", "Number of views of the posting"),
    "applies": ("Metadata", "Number of applications"),
    "remote_allowed": ("Metadata", "Remote work flag"),
}

os.makedirs("figures", exist_ok=True)
os.makedirs("tables", exist_ok=True)

numbers = {}      # name -> value written to numbers.tex  (names must be letters only)
summary = []      # lines of summary.txt


# ----------------------------------------------------------------------------
# SMALL HELPERS
# ----------------------------------------------------------------------------
TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
               "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(text):
    """Make any string safe for LaTeX (drops non-ASCII characters and control characters)."""
    text = str(text).encode("ascii", "ignore").decode()
    text = re.sub(r"[\x00-\x1f]", " ", text)
    return "".join(TEX_SPECIAL.get(ch, ch) for ch in text)


def fmt_int(n):
    if pd.isna(n):
        return "-"
    return f"{int(n):,}".replace(",", r"\,")          # thin space as thousands separator


def fmt_pct(p):
    return f"{p:.1f}\\%"


def put(name, value):
    """Store a macro. LaTeX macro names can only contain letters."""
    assert name.isalpha(), name
    numbers[name] = value


def say(line):
    line = line.replace("\\%", "%").replace("\\,", ",")      # plain text, not LaTeX
    print(line)
    summary.append(line)


def write_table(filename, header, rows, col_format, caption, label):
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\begin{tabular}{" + col_format + "}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(str(cell) for cell in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join("tables", filename), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join("figures", name), dpi=200)
    plt.close()


# ----------------------------------------------------------------------------
# 1) LOAD
# ----------------------------------------------------------------------------
print("1/7 Loading", CSV_PATH, "...")
header = pd.read_csv(CSV_PATH, nrows=0).columns
usecols = [c for c in WANTED if c in header]
for needed in ["title", "description", "formatted_experience_level"]:
    if needed not in usecols:
        sys.exit(f"Column '{needed}' not found. Columns in file: {list(header)}")

raw = pd.read_csv(CSV_PATH, usecols=usecols)
n_raw = len(raw)
put("RawRows", fmt_int(n_raw))
put("RawCols", str(len(header)))

# completeness of every column we read (before any filtering)
miss_pct = (raw.isna().mean() * 100).sort_values(ascending=False)
put("MissLabelPct", fmt_pct(miss_pct["formatted_experience_level"]))
put("MissDescPct", fmt_pct(miss_pct["description"]))
put("MissTitlePct", fmt_pct(miss_pct["title"]))
put("MissSkillsPct", fmt_pct(miss_pct["skills_desc"]) if "skills_desc" in miss_pct else "n/a")
n_dup_id = int(raw["job_id"].duplicated().sum()) if "job_id" in raw else 0

# table of the columns we read: role in the project + completeness
rows = []
for col in usecols:
    role, desc = COLUMN_DOC.get(col, ("Metadata", ""))
    rows.append(["\\texttt{" + tex_escape(col) + "}", tex_escape(role), tex_escape(desc), fmt_pct(miss_pct[col])])
write_table("columns.tex", ["Column", "Role", "Description", "Missing"], rows, "llp{5.6cm}r",
            "Columns read from postings.csv.", "tab:columns")

# diversity + time span (on the raw file)
n_companies = raw["company_name"].nunique() if "company_name" in raw else 0
top10_share = (raw["company_name"].value_counts().head(10).sum() / raw["company_name"].notna().sum() * 100
               if "company_name" in raw else 0)
put("NCompanies", fmt_int(n_companies))
put("TopTenShare", fmt_pct(top10_share))
put("NTitles", fmt_int(raw["title"].nunique()))
put("NLocations", fmt_int(raw["location"].nunique()) if "location" in raw else "n/a")
if "listed_time" in raw:
    dates = pd.to_datetime(raw["listed_time"], unit="ms", errors="coerce").dropna()
    put("DateFrom", dates.min().strftime("%B %Y") if len(dates) else "n/a")
    put("DateTo", dates.max().strftime("%B %Y") if len(dates) else "n/a")
else:
    put("DateFrom", "n/a")
    put("DateTo", "n/a")

# ----------------------------------------------------------------------------
# 2) FUNNEL: raw rows -> usable corpus
# ----------------------------------------------------------------------------
print("2/7 Building the data funnel ...")
funnel = [("Raw postings in postings.csv", n_raw)]

df = raw[raw["description"].fillna("").str.strip() != ""].copy()
funnel.append(("With a non-empty description", len(df)))
put("RowsDesc", fmt_int(len(df)))

df = df[df["formatted_experience_level"].notna()].copy()
funnel.append(("With a seniority label", len(df)))
put("RowsLabel", fmt_int(len(df)))
labelled_counts = df["formatted_experience_level"].value_counts()      # raw 6-level distribution

# exact duplicates = same description after lower-casing and collapsing spaces
df["desc_key"] = df["description"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
n_dup_rows = int(df.duplicated("desc_key").sum())
labels_per_text = df.groupby("desc_key")["formatted_experience_level"].nunique()
n_conflict = int((labels_per_text > 1).sum())          # same text, different labels
df = df.drop_duplicates("desc_key", keep="first").copy()
funnel.append(("After removing exact duplicate descriptions", len(df)))
put("RowsDedup", fmt_int(len(df)))
put("DupDescRows", fmt_int(n_dup_rows))
put("DupDescPct", fmt_pct(n_dup_rows / funnel[2][1] * 100))
put("ConflictGroups", fmt_int(n_conflict))

# very simple English check: share of very common English words among the first 3000 characters
EN_WORDS = {"the", "and", "of", "to", "in", "a", "for", "with", "on", "is", "are", "as", "be",
            "will", "you", "our", "we", "or", "by", "an"}


def english_ratio(text):
    text = text[:3000]
    letters = re.findall(r"[^\W\d_]", text)
    if letters and sum(ch.isascii() for ch in letters) / len(letters) < 0.8:
        return 0.0                                   # mostly non-Latin script (Arabic, Chinese, ...)
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if len(tokens) < 20:
        return 1.0                                   # too short to judge -> counted in the 'short text' check
    return sum(t in EN_WORDS for t in tokens) / len(tokens)


df["en_ratio"] = df["description"].apply(english_ratio)
non_english = df["en_ratio"] < 0.10
n_non_en = int(non_english.sum())
put("NonEnN", fmt_int(n_non_en))
put("NonEnPct", fmt_pct(n_non_en / len(df) * 100))
n_before_lang = len(df)
df = df[~non_english].copy()
funnel.append(("After removing non-English-looking texts", len(df)))
put("RowsEnglish", fmt_int(len(df)))

df["level4"] = df["formatted_experience_level"].map(FOUR_CLASS_MAP)
df = df[df["level4"].notna()].copy()
funnel.append(("Final corpus (4 ordered classes)", len(df)))
put("FinalRows", fmt_int(len(df)))

write_table("funnel.tex", ["Step", "Postings", "Kept (\\%)"],
            [[tex_escape(name), fmt_int(n), fmt_pct(n / n_raw * 100)] for name, n in funnel],
            "lrr", "From the raw file to the usable corpus (each step filters the previous one).", "tab:funnel")

# ----------------------------------------------------------------------------
# 3) LABEL DISTRIBUTION
# ----------------------------------------------------------------------------
print("3/7 Label distribution ...")
final_counts6 = df["formatted_experience_level"].value_counts()
rows = []
for lvl in LEVEL_ORDER:
    n_lab = int(labelled_counts.get(lvl, 0))
    n_fin = int(final_counts6.get(lvl, 0))
    rows.append([tex_escape(lvl), tex_escape(FOUR_CLASS_MAP[lvl]), fmt_int(n_lab), fmt_int(n_fin)])
write_table("labels6.tex", ["Original label", "Merged class", "Labelled postings", "Final corpus"],
            rows, "llrr", "LinkedIn seniority label: original six levels and their mapping to the four classes.",
            "tab:labels6")

counts4 = df["level4"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
rows = [[tex_escape(c), fmt_int(counts4[c]), fmt_pct(counts4[c] / counts4.sum() * 100)] for c in CLASS_ORDER]
write_table("labels4.tex", ["Class", "Postings", "Share"], rows, "lrr",
            "Class distribution of the final corpus.", "tab:labels4")

ratio = counts4.max() / max(counts4.min(), 1)
put("ImbalanceRatio", f"{ratio:.1f}")
put("ImbalanceWord", "strongly imbalanced" if ratio >= 10 else "moderately imbalanced" if ratio >= 3 else "fairly balanced")
put("MajorityClass", counts4.idxmax())
put("MinorityClass", counts4.idxmin())
put("ClassMinN", fmt_int(counts4.min()))

# figure: raw six-level distribution
plt.figure(figsize=(6.5, 3.4))
vals = [int(labelled_counts.get(l, 0)) for l in LEVEL_ORDER]
bars = plt.bar(LEVEL_ORDER, vals, color="#4C72B0")
for b, v in zip(bars, vals):
    plt.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
plt.ylabel("Labelled postings")
plt.xticks(rotation=20, ha="right")
plt.title("Advertised seniority level (labelled postings)")
save_fig("label_distribution.png")

# figure: missing values per column
plt.figure(figsize=(6.5, 3.6))
plt.barh(miss_pct.index[::-1], miss_pct.values[::-1], color="#C44E52")
plt.xlabel("Missing values (%)")
plt.title("Completeness of the columns read from postings.csv")
save_fig("missingness.png")

# ----------------------------------------------------------------------------
# 4) TEXT: length, vocabulary, noise
# ----------------------------------------------------------------------------
print("4/7 Text length and vocabulary (about a minute) ...")
df["n_words"] = df["description"].str.split().str.len()
df["n_chars"] = df["description"].str.len()
put("MedWords", fmt_int(df["n_words"].median()))
put("MeanWords", fmt_int(df["n_words"].mean()))
put("PFiveWords", fmt_int(df["n_words"].quantile(0.05)))
put("PNinetyFiveWords", fmt_int(df["n_words"].quantile(0.95)))
put("MaxWords", fmt_int(df["n_words"].max()))
n_short = int((df["n_words"] < 50).sum())
put("ShortDescN", fmt_int(n_short))
put("ShortDescPct", fmt_pct(n_short / len(df) * 100))

rows = []
for c in CLASS_ORDER:
    w = df.loc[df["level4"] == c, "n_words"]
    rows.append([tex_escape(c), fmt_int(len(w)), fmt_int(w.mean()), fmt_int(w.median()),
                 fmt_int(w.quantile(0.05)), fmt_int(w.quantile(0.95))])
w = df["n_words"]
rows.append([r"\textbf{All}", fmt_int(len(w)), fmt_int(w.mean()), fmt_int(w.median()),
             fmt_int(w.quantile(0.05)), fmt_int(w.quantile(0.95))])
write_table("lengths.tex", ["Class", "Postings", "Mean", "Median", "5th pct.", "95th pct."],
            rows, "lrrrrr", "Description length in words.", "tab:lengths")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].hist(df["n_words"].clip(upper=df["n_words"].quantile(0.99)), bins=50, color="#4C72B0")
axes[0].set_xlabel("Words per description (clipped at 99th percentile)")
axes[0].set_ylabel("Postings")
axes[1].boxplot([df.loc[df["level4"] == c, "n_words"] for c in CLASS_ORDER], showfliers=False)
axes[1].set_xticklabels(CLASS_ORDER)
axes[1].set_ylabel("Words per description")
axes[1].set_title("By class (outliers hidden)", fontsize=10)
save_fig("length_distribution.png")

# vocabulary
try:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
    STOP = set(STOP)
except ImportError:
    STOP = EN_WORDS | {"it", "that", "this", "at", "from", "your", "all", "can", "have", "has"}

counter = Counter()
for text in df["description"]:
    counter.update(re.findall(r"[a-z]+", text.lower()))
total_tokens = sum(counter.values())
hapax = sum(1 for c in counter.values() if c == 1)
put("TotalTokens", fmt_int(total_tokens))
put("VocabSize", fmt_int(len(counter)))
put("HapaxPct", fmt_pct(hapax / len(counter) * 100))

top = [(w_, c_) for w_, c_ in counter.most_common(400) if w_ not in STOP and len(w_) > 2][:15]
rows = [[tex_escape(w_), fmt_int(c_)] for w_, c_ in top]
write_table("topwords.tex", ["Word", "Frequency"], rows, "lr",
            "15 most frequent content words (stop-words removed for this table only).", "tab:topwords")

# residual noise (informs the Week 3 cleaning step)
NOISE = [
    ("HTML tags", r"<[a-zA-Z/][^>]*>"),
    ("HTML entities", r"&(?:amp|nbsp|lt|gt|quot|#\d+);"),
    ("Markdown bold (**)", r"\*\*"),
    ("URLs", r"https?://|www\."),
    ("E-mail addresses", r"[\w.+-]+@[\w-]+\.[\w.]+"),
    ("Bullet symbols", "[\u2022\u00b7\u25aa\u25cf\u25e6]"),
    ("Equal-opportunity boilerplate", r"equal (?:employment )?opportunity|affirmative action|\beeo\b"),
    ("Non-ASCII characters", r"[^\x00-\x7f]"),
]
rows = []
for name, pattern in NOISE:
    share = df["description"].str.contains(pattern, case=False, regex=True).mean() * 100
    rows.append([tex_escape(name), fmt_pct(share)])
write_table("noise.tex", ["Pattern", "Descriptions containing it"], rows, "lr",
            "Residual noise in the final corpus.", "tab:noise")

# ----------------------------------------------------------------------------
# 5) PREVIEW OF THE CENTRAL SIGNAL: required years of experience (simple regex)
# ----------------------------------------------------------------------------
print("5/7 Years-of-experience preview ...")
WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
            "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
WORD_NUM_RE = re.compile(r"\b(" + "|".join(WORD_NUM) + r")\b")
YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:-|\u2013|\u2014|to)?\s*(?:\d{1,2})?\s*\+?\s*(?:years?|yrs?)")


def years_required(text):
    """Highest 'N years' found in a sentence that also contains the word 'experience'.
    '3-5 years' counts as 3 (the lower bound). Returns (years or None, sentence)."""
    best_years, best_sentence = None, ""
    for sentence in re.split(r"[\n.;\u2022]", text):
        if "experience" not in sentence.lower():
            continue
        t = sentence.lower().replace("(", " ").replace(")", " ")
        t = WORD_NUM_RE.sub(lambda m: str(WORD_NUM[m.group(1)]), t)       # "three" -> "3"
        for m in YEARS_RE.finditer(t):
            y = int(m.group(1))
            if y <= 20 and (best_years is None or y > best_years):
                best_years, best_sentence = y, sentence.strip()
    return best_years, best_sentence


found = [years_required(t) for t in df["description"]]
df["years"] = pd.Series([f[0] for f in found], index=df.index, dtype="float64")
df["years_sentence"] = [f[1] for f in found]
put("ExplicitYearsPct", fmt_pct(df["years"].notna().mean() * 100))

rows, stats = [], {}
for c in CLASS_ORDER:
    sub = df[df["level4"] == c]
    explicit = sub["years"].notna().mean() * 100
    ge2 = (sub["years"] >= 2).mean() * 100
    ge3 = (sub["years"] >= 3).mean() * 100
    ge5 = (sub["years"] >= 5).mean() * 100
    med = sub["years"].median()
    stats[c] = (explicit, ge2, ge3, ge5)
    rows.append([tex_escape(c), fmt_int(len(sub)), fmt_pct(explicit),
                 "-" if pd.isna(med) else f"{med:.0f}", fmt_pct(ge2), fmt_pct(ge3), fmt_pct(ge5)])
write_table("years.tex",
            ["Class", "Postings", "Explicit req.", "Median yrs", "$\\geq$2 yrs", "$\\geq$3 yrs", "$\\geq$5 yrs"],
            rows, "lrrrrrr",
            "Regex preview of the experience requirement (share of each class; median over postings with an explicit requirement).",
            "tab:years")

put("EntryN", fmt_int(len(df[df["level4"] == "Entry"])))
put("EntryExplicitPct", fmt_pct(stats["Entry"][0]))
put("EntryGeTwoPct", fmt_pct(stats["Entry"][1]))
put("EntryGeThreePct", fmt_pct(stats["Entry"][2]))
put("EntryGeFivePct", fmt_pct(stats["Entry"][3]))
put("PremiseVerdict", "a substantial share" if stats["Entry"][2] >= 10 else
    "a noticeable share" if stats["Entry"][2] >= 3 else "only a small share")

plt.figure(figsize=(6.5, 3.4))
x = np.arange(len(CLASS_ORDER))
for i, (label, idx, color) in enumerate([("Explicit requirement", 0, "#4C72B0"),
                                         ("$\\geq$3 years", 2, "#DD8452"),
                                         ("$\\geq$5 years", 3, "#C44E52")]):
    plt.bar(x + (i - 1) * 0.27, [stats[c][idx] for c in CLASS_ORDER], width=0.27, label=label, color=color)
plt.xticks(x, CLASS_ORDER)
plt.ylabel("% of postings in the class")
plt.title("Years of experience mentioned in the description (regex preview)")
plt.legend(fontsize=8)
save_fig("years_by_class.png")

# three concrete examples: Entry-class postings asking for 5+ years (fixed seed -> reproducible)
ex = df[(df["level4"] == "Entry") & (df["years"] >= 5)]
ex = ex.sample(min(3, len(ex)), random_state=42) if len(ex) else ex
items = []
for _, r in ex.iterrows():
    items.append(r"\item \textbf{" + tex_escape(r["formatted_experience_level"]) + r"} -- ``"
                 + tex_escape(r["years_sentence"][:220]) + r"''")
with open(os.path.join("tables", "examples.tex"), "w", encoding="utf-8") as f:
    f.write(r"\begin{itemize}" + "\n" + "\n".join(items if items else [r"\item (no example found)"])
            + "\n" + r"\end{itemize}" + "\n")

# ----------------------------------------------------------------------------
# 6) QUALITY: title vs label conflicts, quality summary table
# ----------------------------------------------------------------------------
print("6/7 Quality checks ...")
SENIOR_TITLE = r"\b(?:senior|sr|lead|principal|staff|head|director|vp|chief)\b"
JUNIOR_TITLE = r"\b(?:intern|internship|junior|jr|entry[- ]level|graduate|trainee|apprentice)\b"
title = df["title"].fillna("").str.lower()
is_entry = df["level4"] == "Entry"
is_senior_class = df["level4"].isin(["Mid-Senior", "Director+"])
p_entry_senior = title[is_entry].str.contains(SENIOR_TITLE, regex=True).mean() * 100
p_senior_junior = title[is_senior_class].str.contains(JUNIOR_TITLE, regex=True).mean() * 100
put("EntrySeniorTitlePct", fmt_pct(p_entry_senior))
put("SeniorJuniorTitlePct", fmt_pct(p_senior_junior))

rows = [
    ["Duplicate \\texttt{job\\_id}", fmt_int(n_dup_id), fmt_pct(n_dup_id / n_raw * 100), "raw postings"],
    ["Missing description", fmt_int(raw["description"].isna().sum()), fmt_pct(miss_pct["description"]), "raw postings"],
    ["Missing seniority label", fmt_int(raw["formatted_experience_level"].isna().sum()),
     fmt_pct(miss_pct["formatted_experience_level"]), "raw postings"],
    ["Missing title", fmt_int(raw["title"].isna().sum()), fmt_pct(miss_pct["title"]), "raw postings"],
    ["Exact duplicate descriptions (extra copies)", fmt_int(n_dup_rows),
     fmt_pct(n_dup_rows / funnel[2][1] * 100), "labelled postings"],
    ["Identical texts with conflicting labels (groups)", fmt_int(n_conflict),
     fmt_pct(n_conflict / max(len(labels_per_text), 1) * 100), "distinct texts"],
    ["Non-English-looking descriptions", fmt_int(n_non_en), fmt_pct(n_non_en / n_before_lang * 100),
     "deduplicated postings"],
    ["Very short descriptions ($<$50 words)", fmt_int(n_short), fmt_pct(n_short / len(df) * 100), "final corpus"],
]
write_table("quality.tex", ["Check", "Count", "Share", "Computed on"], rows, "lrrl",
            "Data quality checks.", "tab:quality")

# ----------------------------------------------------------------------------
# 7) WRITE OUTPUT FILES
# ----------------------------------------------------------------------------
print("7/7 Writing analysis outputs ...")
with open("numbers.tex", "w", encoding="utf-8") as f:
    for name, value in numbers.items():
        f.write("\\newcommand{\\" + name + "}{" + str(value) + "}\n")

say("=" * 60)
say("WEEK 2 SUMMARY")
say("=" * 60)
for name, n in funnel:
    say(f"{name}: {n:,}")
say(f"Columns in file: {len(header)} | read: {len(usecols)}")
say(f"Missing label: {numbers['MissLabelPct']} | description: {numbers['MissDescPct']} | skills_desc: {numbers['MissSkillsPct']}")
say(f"Duplicate descriptions: {n_dup_rows:,} | conflicting-label groups: {n_conflict:,} | non-English: {n_non_en:,}")
say("Raw 6-level labels (labelled rows): " + ", ".join(f"{l}={int(labelled_counts.get(l, 0)):,}" for l in LEVEL_ORDER))
say("4 classes (final): " + ", ".join(f"{c}={counts4[c]:,}" for c in CLASS_ORDER) + f" | imbalance x{ratio:.1f}")
say(f"Words per description: median {df['n_words'].median():.0f}, p5 {df['n_words'].quantile(0.05):.0f}, p95 {df['n_words'].quantile(0.95):.0f}")
say(f"Tokens {total_tokens:,} | vocabulary {len(counter):,} | hapax {numbers['HapaxPct']}")
for c in CLASS_ORDER:
    e, g2, g3, g5 = stats[c]
    say(f"Years preview [{c}]: explicit {e:.1f}% | >=2y {g2:.1f}% | >=3y {g3:.1f}% | >=5y {g5:.1f}%")
say(f"PREMISE CHECK -> Entry postings asking >=3 years: {stats['Entry'][2]:.1f}%  ({numbers['PremiseVerdict']})")
say(f"Title/label conflicts: Entry with senior title {p_entry_senior:.1f}% | Mid-Senior/Director+ with junior title {p_senior_junior:.1f}%")
say(f"Period: {numbers['DateFrom']} to {numbers['DateTo']} | companies {numbers['NCompanies']} | top-10 share {numbers['TopTenShare']}")
say("Mapping used: " + "; ".join(f"{k}->{v}" for k, v in FOUR_CLASS_MAP.items()))

with open("summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(summary) + "\n")

print("Analysis complete.")
