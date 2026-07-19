# AI Fake News Detection Pro

A Streamlit application that classifies news articles as real or fake, then goes a step
further: it explains *why*, checks the claim against live web sources, and surfaces the
signals a human fact-checker would look for.

Most fake-news demos stop at a single accuracy number. The interesting problem is what
happens after the prediction — a classifier that says "FAKE, 91% confident" is not useful
on its own, because the user has no way to judge whether to trust it. This project treats
the classifier as one signal among several.

---

## Features

**Classification**
- TF-IDF + Logistic Regression classifier trained on the ISOT real/fake news corpus
- Confidence score with probability breakdown

**Beyond the prediction**
- **Red-flag detection** — scans for sensationalist patterns, all-caps shouting, excessive
  punctuation, clickbait phrasing, and unverifiable attributions
- **Sentiment & emotion analysis** (TextBlob) — heavily loaded emotional language is a
  known fake-news signal
- **Bias indicators** — flags loaded and partisan phrasing
- **Readability scoring** — reading-difficulty metrics as a stylistic signal
- **Credibility score** — combines the model prediction, red flags, sentiment, bias, and
  readability into a single interpretable score rather than relying on the classifier alone

**Live verification (Gemini + web search)**
- **Natural-language inference** — retrieves related articles from the web and asks Gemini
  whether they *support*, *contradict*, or are *neutral* toward the user's claim
- **Trusted-source checking** — weights results by source reputation
- **Article summarisation** and a **Q&A chatbot** grounded in the submitted article
- Graceful fallback to local heuristics when the API is unavailable or rate-limited

**Interface**
Seven tabs: Advanced Analyze, Detailed Metrics, Emotion & Bias, Explainability, Dashboard,
Batch processing, and Browse Topics. Includes URL validation, prediction history (SQLite),
CSV batch upload, and API rate-limiting/caching to stay within free-tier quotas.

---

## Tech Stack

| Layer | Tools |
|---|---|
| ML | scikit-learn (TF-IDF, Logistic Regression), joblib |
| NLP | TextBlob, custom heuristics |
| LLM | Google Gemini API |
| Web retrieval | Serper, NewsAPI, DuckDuckGo Search |
| UI | Streamlit, Plotly, Matplotlib, Seaborn |
| Storage | SQLite |

---

## Getting Started

**Prerequisites:** Python 3.9+

```bash
git clone https://github.com/Bilal191919/Fake-News-Detection.git
cd Fake-News-Detection

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**Add your API keys:**

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Then open `.streamlit/secrets.toml` and fill in your keys. Only `GEMINI_API_KEY` is
required; the Serper and NewsAPI keys unlock live web verification and topic browsing.

> `secrets.toml` is gitignored. Never commit real API keys.

**Run:**

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`.

---

## Model

The classifier is a TF-IDF vectoriser paired with Logistic Regression, trained on the
[ISOT Fake News Dataset](https://www.uvic.ca/ecs/ece/isot/datasets/fake-news/index.php)
(`Fake.csv` and `True.csv`). Those files are not committed — they are large and freely
available at the link above.

Pre-trained artifacts are included so the app runs without retraining:

- `vectorizer.jb` — fitted TF-IDF vectoriser
- `lr_model.jb` — trained Logistic Regression classifier

**A note on the accuracy figure:** the model scores very highly on a held-out split of
ISOT, but that number overstates real-world performance. The real and fake articles in
ISOT come from different sources with different house styles, so the classifier can pick
up on formatting and stylistic cues rather than on truthfulness. This is exactly why the
app layers red-flag detection and live source verification on top of the prediction
instead of presenting the classifier's confidence as a verdict.

---

## Limitations

- Trained on English-language news from a single dataset; performance on other domains,
  languages, or time periods is untested
- Prediction history is stored in a local SQLite file. On ephemeral hosts such as
  Streamlit Community Cloud, this resets when the app restarts
- Live verification depends on third-party APIs and their free-tier rate limits

---

## License

MIT
