# LevelCheck

LevelCheck analyzes English job descriptions to identify differences between advertised seniority and the experience, qualifications, and responsibilities described in the text.

## Features

- Text cleaning, normalization, and linguistic analysis.
- BoW, TF-IDF, Word2Vec, GloVe, and MiniLM representations.
- Extraction of experience, degree, and leadership cues.
- Classification across Entry, Associate, Mid-Senior, and Director+ levels.

## Setup

Use Python 3.10 and Git LFS.

After cloning, download the dataset files:

~~~powershell
git lfs install --local
git lfs pull
~~~

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

## Data

The project uses the [LinkedIn Job Postings dataset](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings).

Prepare the dataset and pretrained embeddings:

~~~powershell
.\.venv\Scripts\python.exe prepare.py --raw "datasets\raw\postings.csv" --external
~~~

The saved datasets are organized as follows:

- datasets/raw/postings.csv contains the source postings.
- datasets/processed/corpus_processed.csv.gz contains the cleaned and normalized corpus.
- datasets/splits contains the train, validation, and test assignments and development IDs.

datasets/manifest.json lists file sizes and SHA-256 checksums.

Pipeline runs write their inputs to local/data and their generated outputs to local/results.

## Usage

Run the stages in order:

~~~powershell
.\.venv\Scripts\python.exe run.py run --week 2
.\.venv\Scripts\python.exe run.py run --week 3
.\.venv\Scripts\python.exe run.py run --week 4
~~~

Run all stages with run.py run, or validate existing outputs with run.py check.

## Project structure

~~~
scripts/week2/    Dataset analysis
scripts/week3/    Preprocessing and linguistic analysis
scripts/week4/    Feature extraction and evaluation
reference/       Expected statistics and input checksums
prepare.py       Data preparation
run.py           Pipeline entry point
validation.py    Output validation
~~~
