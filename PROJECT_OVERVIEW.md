# FakeShield AI — Project Overview

> **Fake News Detection System** · Django · Python 3.11 · scikit-learn · EasyOCR

---

## Table of Contents

1. [Project Summary](#1-project-summary)
2. [Tech Stack](#2-tech-stack)
3. [Project Structure](#3-project-structure)
4. [End-to-End System Flow](#4-end-to-end-system-flow)
5. [ML Pipeline — Algorithm Details](#5-ml-pipeline--algorithm-details)
6. [OCR Pipeline](#6-ocr-pipeline)
7. [Language Detection & Translation](#7-language-detection--translation)
8. [Rule-Based Scoring](#8-rule-based-scoring)
9. [Hybrid Ensemble Decision](#9-hybrid-ensemble-decision)
10. [Database Models](#10-database-models)
11. [API Endpoints](#11-api-endpoints)
12. [Model Performance](#12-model-performance)

---

## 1. Project Summary

FakeShield AI is a full-stack web application that classifies news content as **FAKE**, **REAL**, or **UNCERTAIN** using a multi-stage pipeline combining:

- **OCR** (EasyOCR / Tesseract) to extract text from uploaded images or webcam captures
- **Multilingual support** with automatic language detection and Google Translate
- **ML classification** using a calibrated LinearSVC on dual TF-IDF features
- **Rule-based heuristics** for keyword and structural scoring
- **Hybrid ensemble** blending ML + rules into a final confidence-weighted verdict

Target users: Journalists, researchers, educators, and the general public.

---

## 2. Tech Stack

| Layer | Technology |
|---|---|
| **Web Framework** | Django 4.2+ |
| **Database** | SQLite (via Django ORM) |
| **ML / NLP** | scikit-learn 1.3+, NLTK 3.8+, NumPy |
| **OCR** | EasyOCR 1.7+ (primary), Tesseract (fallback) |
| **Image Processing** | Pillow 10+ |
| **Translation** | deep-translator (Google Translate API) |
| **Language Detection** | langdetect |
| **PDF Reports** | ReportLab 4+ |
| **Frontend** | HTML5, Vanilla CSS, Chart.js, Material Icons |

---

## 3. Project Structure

```
FakeNewsLatest/
├── detection/
│   ├── ml_engine.py      # Core AI pipeline (OCR + NLP + ML)
│   ├── models.py         # Django models: NewsScan, UserProfile
│   ├── views.py          # All HTTP views and API endpoints
│   ├── urls.py           # URL routing
│   ├── forms.py          # Django forms
│   └── admin.py          # Django admin config
├── ml_models/
│   ├── fake_news_model.pkl   # Trained LinearSVC model (serialized)
│   └── vectorizer.pkl        # Dual TF-IDF vectorizer (serialized)
├── templates/detection/      # Jinja2/Django HTML templates
├── static/                   # CSS, JS, images
├── tessdata/                 # Tesseract language data (Tamil, English, Hindi)
├── fakenews/                 # Django project settings
└── manage.py
```

---

## 4. End-to-End System Flow

```
User Input
    │
    ├─── Text Input ──────────────────────────────────────────────┐
    │                                                             │
    └─── Image / Camera ──► [OCR Pipeline]                       │
                                    │                            │
                                    ▼                            │
                            Extracted Text ◄──────────────────────┘
                                    │
                                    ▼
                        [Language Detection]
                         (script-aware + langdetect)
                                    │
                     ┌──────────────┴──────────────┐
                   English                    Non-English
                     │                             │
                     │                    [Google Translate]
                     │                             │
                     └──────────────┬──────────────┘
                                    │
                              Translated Text
                                    │
                    ┌───────────────┴────────────────┐
                    │                                │
            [Text Preprocessing]              [Rule-Based Scorer]
         (lemmatize, stopwords,            (fake/real keywords,
          URL/email removal)               punctuation, structure)
                    │                                │
                    ▼                                │
           [Dual TF-IDF Transform]                   │
         (word n-grams + char n-grams)               │
                    │                                │
                    ▼                                │
         [LinearSVC + Calibration]                   │
          → fake_prob, real_prob                     │
                    │                                │
                    └──────────────┬─────────────────┘
                                   │
                        [Hybrid Ensemble Blend]
                          60% ML + 40% Rules
                                   │
                                   ▼
                         Final Verdict + Confidence
                          (FAKE / REAL / UNCERTAIN)
                                   │
                                   ▼
                         Saved to DB (NewsScan)
                                   │
                                   ▼
                         Result Page + PDF Report
```

---

## 5. ML Pipeline — Algorithm Details

### 5.1 Training Corpus

The model is trained on an **in-built, hand-curated corpus** of 300 sentences:

| Class | Count | Style |
|---|---|---|
| FAKE | 150 | Sensational headlines, conspiracy language, all-caps, buzzwords |
| REAL | 150 | Journalistic prose, source attribution, statistics, official statements |

Corpus covers a wide range of fake news patterns including health misinformation, political conspiracy theories, pseudoscience, and social media viral posts.

### 5.2 Text Preprocessing (`preprocess_text`)

1. **UTF-8 normalisation** — handles byte strings, mojibake, and encoding noise
2. **Lowercase** — applied to Latin characters only (preserves Indic script casing)
3. **URL & email removal** — regex strip
4. **Special character removal** — keeps Unicode ranges for Tamil (U+0B80–U+0BFF), Hindi (U+0900–U+097F), and other Indic scripts
5. **NLTK lemmatisation** — `WordNetLemmatizer` for English tokens
6. **Stopword removal** — custom English + Tamil stopword lists
7. **Script detection** — if `>50%` of characters are non-ASCII, Indic tokenisation is used instead of NLTK

### 5.3 Dual TF-IDF Vectorization

Two separate TF-IDF vectorizers are fitted and their output matrices are **horizontally stacked (hstack)** into a single combined feature matrix:

| Vectorizer | Analyzer | N-gram Range | Max Features | Purpose |
|---|---|---|---|---|
| `word_vec` | `word` | (1, 3) | 10,000 | Captures word-level patterns and phrases |
| `char_vec` | `char_wb` | (2, 5) | 5,000 | Captures sub-word character patterns, typos, stylistic cues |

Both use `sublinear_tf=True` (log-normalised term frequencies) to reduce the dominance of very frequent terms.

**Combined feature vector size: up to 15,000 dimensions per input.**

### 5.4 Classifier: LinearSVC with Calibrated Probabilities

```
LinearSVC(C=0.8, max_iter=3000, random_state=42)
    wrapped in
CalibratedClassifierCV(cv=5)
```

- **LinearSVC** is the best-performing algorithm for high-dimensional sparse text matrices. It optimises a linear hinge loss which is ideal for TF-IDF features.
- **C=0.8** — slight regularisation to prevent overfitting on the training corpus.
- **CalibratedClassifierCV(cv=5)** — wraps LinearSVC (which doesn't natively output probabilities) with Platt scaling via 5-fold cross-validation, enabling `predict_proba()` to return calibrated `[real_prob, fake_prob]` values.

### 5.5 Model Persistence

The trained model and vectorizers are serialized to:
- `ml_models/fake_news_model.pkl` — the calibrated LinearSVC
- `ml_models/vectorizer.pkl` — a Python `dict` containing `{'word': word_vec, 'char': char_vec}`

On Django startup, `_get_model()` loads these from disk into an in-memory cache (`_model_cache`) to avoid re-loading on every request.

---

## 6. OCR Pipeline

### Primary: EasyOCR (Deep Learning)

EasyOCR is initialised with languages `['en', 'ta', 'hi']` at module import time.

**Two-pass strategy:**
1. **Pass 1 — Raw image** → `reader.readtext(image_path, detail=1)` → filters results with confidence `> 0.15`
2. **Pass 2 — Preprocessed image** (only if Pass 1 found no Tamil or returned < 10 chars)

**Image preprocessing** (`preprocess_image_for_ocr`):
1. Convert to **grayscale**
2. **Auto-invert** if mean brightness < 80 (handles dark-background news screenshots)
3. **Upscale** to minimum 3000px width using LANCZOS resampling
4. **Contrast enhancement** at 3.5× (aids faded newspaper text)
5. **Brightness** at 1.1× (slight brightening)
6. **Double SHARPEN filter** (Pillow `ImageFilter.SHARPEN` applied twice)

### Fallback: Tesseract (subprocess-based)

If EasyOCR fails or returns no text, Tesseract is invoked via `subprocess.run()` trying three combinations:

| Languages | PSM Mode | Purpose |
|---|---|---|
| `tam+eng` | 3 (auto) | Tamil + English mixed content |
| `tam+eng` | 11 (sparse) | Scattered text layouts |
| `eng` | 3 (auto) | English-only fallback |

Custom `tessdata` directory is used when Tamil training data is found locally.

---

## 7. Language Detection & Translation

### Language Detection (`detect_language`)

Three-tier detection strategy (in order of priority):

1. **Script-based** — Count Tamil (U+0B80–U+0BFF) and Hindi (U+0900–U+097F) Unicode characters. If `> 2` Tamil chars found → immediately classify as Tamil (confidence 0.95).
2. **Library detection** — `langdetect.detect()` for Latin-script languages (English, French, Spanish, etc.)
3. **ASCII ratio fallback** — if `> 70%` of characters are ASCII → English; otherwise → Unknown Script

Supported languages: English (`en`), Tamil (`ta`), Hindi (`hi`), Telugu (`te`), Kannada (`kn`), Malayalam (`ml`), Marathi (`mr`), Gujarati (`gu`), Bengali (`bn`).

### Automatic Translation (`translate_to_english`)

If the detected language is not English:
- Uses `deep_translator.GoogleTranslator(source='auto', target='en')`
- The translated English text is passed through the ML model
- The original text is still used for rule-based scoring of Indic-language indicators
- Skipped if `> 85%` of characters are ASCII (effectively already English)

---

## 8. Rule-Based Scoring

The `rule_based_score()` function scores text independently of ML using keyword lists and structural analysis.

### Fake News Indicators (keyword list, ~50 phrases)

Examples: `BREAKING`, `SHOCKING`, `doctors HATE`, `share before deleted`, `deep state`, `wake up`, `exposed`, `they don't want you to know`, Tamil: `கட்டாயம் பாருங்கள்`, `வாட்ஸ்அப் செய்தி`

### Real News Indicators (keyword list, ~40 phrases)

Examples: `according to`, `peer reviewed`, `reuters`, `official statement`, `press release`, `data shows`, Tamil: `அறிவிப்பு`, `அதிகாரப்பூர்வ தகவல்`, `ஏஎன்ஐ`

### Structural Analysis

| Signal | Fake Score Impact | Real Score Impact |
|---|---|---|
| Exclamation marks | `+0.7` per `!` (max 5) | — |
| ALL-CAPS words ≥3 chars | `+0.4` per word (max 5) | — |
| Formal sentence structure (`^[A-Z].*[.]$`) | — | `+1.0` |
| Word count > 20 | — | `+1.5` |
| Word count < 5 | Returns 50/50 (too short) | — |

For **non-Latin (Indic) text**, exclamation marks and `।` (Devanagari danda) are used as structural signals since keyword matching is limited.

---

## 9. Hybrid Ensemble Decision

The final classification blends both the ML model output and the rule-based score:

```python
# When ML model succeeds:
final_fake = (ml_fake_prob × 0.60) + (rule_fake_prob × 0.40)
final_real = (ml_real_prob × 0.60) + (rule_real_prob × 0.40)

# When ML unavailable (fallback):
final_fake = rule_fake_prob
final_real = rule_real_prob
```

### Verdict Threshold

```
VERDICT_THRESHOLD = 0.53

if final_fake >= 0.53  → result = "FAKE",      confidence = final_fake
if final_real >= 0.53  → result = "REAL",      confidence = final_real
else                   → result = "UNCERTAIN",  confidence = max(final_fake, final_real)
```

The 0.53 threshold (slightly above 0.5) avoids borderline flip-flopping while remaining sensitive.

---

## 10. Database Models

### `NewsScan`

| Field | Type | Description |
|---|---|---|
| `user` | FK → User | Owning user |
| `uploaded_image` | ImageField | Optional uploaded image |
| `input_text` | TextField | Raw text input (text mode) |
| `extracted_text` | TextField | OCR output or processed text |
| `detected_language` | CharField | `en`, `ta`, `hi`, `unknown` |
| `classification_result` | CharField | `FAKE`, `REAL`, `UNCERTAIN` |
| `confidence_score` | FloatField | 0.0–1.0 blended confidence |
| `fake_prob` | FloatField | Raw fake probability |
| `real_prob` | FloatField | Raw real probability |
| `scan_source` | CharField | `image`, `camera`, `text` |
| `processing_time` | FloatField | Seconds elapsed |
| `date_time` | DateTimeField | Auto-set on creation |

### `UserProfile`

Extends Django's `User` with scan statistics (`total_scans`, `fake_detected`, `real_detected`) updated via `update_stats()` after every scan.

---

## 11. API Endpoints

| URL | Method | Auth | Description |
|---|---|---|---|
| `/` | GET | No | Landing page with live stats |
| `/register/` | GET/POST | No | User registration |
| `/login/` | GET/POST | No | Login |
| `/dashboard/` | GET | Yes | User dashboard with charts |
| `/scan/` | GET | Yes | Scan form (text / image / camera) |
| `/scan/text/` | POST | Yes | Process text input |
| `/scan/image/` | POST | Yes | Process uploaded image |
| `/scan/camera/` | POST | Yes | Process base64 webcam capture |
| `/result/<id>/` | GET | Yes | View scan result |
| `/history/` | GET | Yes | Paginated scan history with filters |
| `/report/<id>/` | GET | Yes | Download PDF report |
| `/admin-overview/` | GET | Superuser | ML metrics, all scans |
| `/api/stats/` | GET | Yes | JSON: 30-day trend data |
| `/api/classify/` | POST | Yes | JSON: quick text classify |

---

## 12. Model Performance

Evaluated on a **held-out test set** of 25 fake + 25 real samples not seen during training:

| Metric | FAKE | REAL | Overall |
|---|---|---|---|
| **Precision** | 100.0% | 92.6% | — |
| **Recall** | 92.0% | 100.0% | — |
| **F1-Score** | 96.0% | 96.2% | — |
| **Accuracy** | — | — | **96.0%** |

**Confusion Matrix (25 + 25 held-out samples):**

```
                Predicted REAL   Predicted FAKE
Actual REAL  [     23,               2      ]   ← 2 false fakes
Actual FAKE  [      0,              25      ]   ← 0 missed fakes
```

> **Note:** Performance on real-world, diverse news content will vary. The model performs best on clearly sensational fake news and clearly journalistic real news. Ambiguous opinion articles may yield `UNCERTAIN` results.
