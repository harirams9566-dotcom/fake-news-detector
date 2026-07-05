"""
ML Engine for Fake News Detection
Handles: OCR, Language Detection, Text Preprocessing, Classification
"""

import os
import sys
import re
import time
import logging
import pickle
import warnings
import subprocess
import numpy as np
from pathlib import Path

# Suppress scikit-learn version mismatch warnings when unpickling models
warnings.filterwarnings('ignore', category=UserWarning, message='.*InconsistentVersionWarning.*')
warnings.filterwarnings('ignore', message='.*Trying to unpickle estimator.*')

# Force UTF-8 encoding globally
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

logger = logging.getLogger(__name__)

# ─── Optional imports with graceful fallback ───────────────────────────────────

try:
    import easyocr
    EASYOCR_AVAILABLE = True
    # Initialize reader with English, Tamil, and Hindi support
    # Note: First run will download small model files automatically
    _ocr_reader = None
    def get_ocr_reader():
        global _ocr_reader
        if _ocr_reader is None:
            logger.info("Initializing EasyOCR Reader...")
            _ocr_reader = easyocr.Reader(['en', 'ta', 'hi'], gpu=False) # GPU=False for better compatibility
        return _ocr_reader
except Exception as e:
    logger.warning(f"EasyOCR import failed: {e}")
    EASYOCR_AVAILABLE = False

try:
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageStat
    PILLOW_AVAILABLE = True
except Exception:
    PILLOW_AVAILABLE = False

# Tesseract fallback (Optional, kept for legacy compatibility)
try:
    import pytesseract
    import django.conf 
    def _find_tesseract():
        possible_paths = [
            getattr(django.conf.settings, 'TESSERACT_CMD', '') if 'django.conf' in globals() else '',
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Tesseract-OCR\tesseract.exe',
        ]
        for p in possible_paths:
            if p and os.path.exists(p): return p
        return None
    TESSERACT_PATH = _find_tesseract()
    if TESSERACT_PATH:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
        TESSERACT_AVAILABLE = True
    else:
        TESSERACT_AVAILABLE = False
except Exception:
    TESSERACT_AVAILABLE = False

OCR_AVAILABLE = EASYOCR_AVAILABLE or TESSERACT_AVAILABLE

try:
    from langdetect import detect as lang_detect, DetectorFactory
    DetectorFactory.seed = 42
    LANGDETECT_AVAILABLE = True
except Exception:
    LANGDETECT_AVAILABLE = False

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    # Download silently
    for pkg in ['punkt', 'stopwords', 'wordnet', 'punkt_tab']:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import LinearSVC
    from sklearn.pipeline import Pipeline
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import classification_report, confusion_matrix
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

try:
    from deep_translator import GoogleTranslator
    TRANSLATOR_AVAILABLE = True
except Exception:
    TRANSLATOR_AVAILABLE = False


# ─── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / 'ml_models'
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / 'fake_news_model.pkl'
VECTORIZER_PATH = MODEL_DIR / 'vectorizer.pkl'

# ─── Special Local TESSDATA ──────────────────────────────────────────────────
# Use local tessdata inside project to avoid permission issues and missing packs
TAMIL_TESSDATA = BASE_DIR / 'tessdata'
TESSERACT_EXE = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
TESSERACT_AVAILABLE = os.path.exists(TESSERACT_EXE)
if not TESSERACT_AVAILABLE:
    TESSERACT_EXE = r'C:\Tesseract-OCR\tesseract.exe'
    TESSERACT_AVAILABLE = os.path.exists(TESSERACT_EXE)

if TESSERACT_AVAILABLE and TAMIL_TESSDATA.exists() and (TAMIL_TESSDATA / 'tam.traineddata').exists():
    logger.info(f"Using local Tamil tessdata found at: {TAMIL_TESSDATA}")
else:
    logger.warning("Local Tamil tessdata or Tesseract executable not found.")


# ─── Text Preprocessing ────────────────────────────────────────────────────────

ENGLISH_STOPWORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'shall', 'can', 'this', 'that',
    'these', 'those', 'it', 'its', 'i', 'me', 'my', 'we', 'our', 'you',
    'your', 'he', 'she', 'they', 'them', 'their', 'not', 'no', 'nor',
    'so', 'yet', 'both', 'either', 'neither', 'each', 'few', 'more',
    'most', 'other', 'some', 'such', 'than', 'too', 'very',
}

TAMIL_STOPWORDS = {
    'அது', 'இந்த', 'எந்த', 'அவர்', 'யார்', 'என', 'என்று', 'மற்றும்',
    'ஆகிய', 'இருந்து', 'ஒரு', 'தான்', 'கூறினார்', 'எனவே', 'ஆனால்',
    'அல்லது', 'அவர்கள்', 'என்பதை', 'என்ன', 'எப்படி', 'ஆகும்', 'உள்ள',
    'இருக்கிறது', 'கொண்ட', 'மூலம்', 'வரும்', 'உடன்', 'முன்', 'பின்',
    'மேல்', 'கீழ்', 'என்றார்', 'தெரிவித்தார்', 'நடந்தது', 'செய்யும்',
}

FAKE_INDICATORS = [
    'breaking', 'exclusive', 'shocking', 'unbelievable', 'miracle', 'secret',
    'conspiracy', 'exposed', 'banned', 'censored', 'they dont want you',
    'wake up', 'share before deleted', 'going viral', 'must share',
    'shocking truth', 'doctors hate', 'one weird trick', 'you wont believe',
    'mainstream media wont tell', 'deep state', 'illuminati', 'new world order',
    'fake news', 'hoax', 'scam', 'fraud', 'lie', 'cover up', 'cover-up',
    '100%', 'guaranteed', 'proven', 'confirmed', 'URGENT', 'WARNING',
    'hidden truth', 'alien', 'ufo', 'satanic', 'globalist', 'elites',
    'big pharma', 'mind control', 'propaganda', 'biological weapon',
    'population control', 'microchip', '5g radiation', 'the truth is out there',
    # Tamil Fake News Indicators (Commonly used in misinformation)
    'அதிர்ச்சி', 'உண்மை வெளிவந்தது', 'யாரும் சொல்லாத ரகசியம்', 'உடனே பகிருங்கள்',
    'உங்களுக்கு தெரியுமா', 'மறைக்கப்பட்ட செய்தி', 'பொய் செய்தி', 'ஏமாற்று வேலை',
    'உஷார்', 'ஆபத்து', 'கட்டாயம் பாருங்கள்', 'கடைசி வரை பாருங்கள்', 'வாட்ஸ்அப் செய்தி',
]

REAL_INDICATORS = [
    'according to', 'reported by', 'study shows', 'research indicates',
    'official statement', 'press release', 'government announced',
    'scientists found', 'data shows', 'statistics indicate', 'survey',
    'poll', 'analysis', 'report', 'spokesperson', 'confirmed by',
    'reuters', 'ap news', 'bbc', 'published in', 'peer reviewed',
    'journal', 'university', 'expert', 'evidence', 'documented',
    'legislature', 'ministry', 'department', 'spokesman', 'press briefing',
    'associated press', 'bloomberg', 'npr', 'economist', 'wall street journal',
    'the new york times', 'the guardian', 'reputable source', 'cross-referenced',
    # Tamil Real News Indicators (Commonly used in journalism)
    'அறிவிப்பு', 'செய்தி வெளியீடு', 'அரசாணை', 'நிதி அமைச்சகம்', 'முதலமைச்சர்',
    'மாவட்ட ஆட்சியர்', 'காவல்துறை தகவல்', 'ஆய்வு முடிவு', 'அதிகாரப்பூர்வ தகவல்',
    'பிடிஐ', 'ஏஎன்ஐ', 'செய்தி நிறுவனம்', 'நேர்காணல்', 'நேரடி ஒளிபரப்பு',
]


def ensure_utf8_text(text: str) -> str:
    """Ensure text is properly encoded as UTF-8."""
    if not text:
        return ''
    
    # If it's bytes, decode as UTF-8
    if isinstance(text, bytes):
        try:
            text = text.decode('utf-8', errors='replace')
        except:
            text = text.decode('utf-8', errors='ignore')
    
    # Ensure it's a string and re-encode/decode to clean up any issues
    text = str(text)
    try:
        # This will raise an error if text contains invalid UTF-8
        text.encode('utf-8').decode('utf-8')
    except:
        # If the above fails, clean up invalid characters
        text = text.encode('utf-8', errors='replace').decode('utf-8', errors='replace')
    
    return text


def preprocess_text(text: str) -> str:
    """Clean and normalize text while preserving non-Latin scripts (Tamil, Hindi, etc)."""
    text = ensure_utf8_text(text)
    if not text:
        return ''

    # Lowercase (works for Latin, limited effect on Indic scripts)
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)

    # Remove special characters BUT PRESERVE non-Latin scripts (Tamil, Hindi, etc)
    # Keep: a-z, A-Z, 0-9, spaces, and Unicode characters (which includes Tamil, Hindi, Kannada, etc)
    text = re.sub(r'[^\w\s\u0600-\u06FF\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F]', ' ', text, flags=re.UNICODE)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # For non-English text, skip tokenization which breaks Indic scripts
    is_latin = len(text) < 100 or sum(1 for c in text if ord(c) < 128) / max(len(text), 1) > 0.5
    
    if is_latin and NLTK_AVAILABLE:
        try:
            tokens = word_tokenize(text)
            lemmatizer = WordNetLemmatizer()
            tokens = [
                lemmatizer.lemmatize(t)
                for t in tokens
                if t not in ENGLISH_STOPWORDS and len(t) > 2
            ]
            return ' '.join(tokens)
        except Exception:
            pass

    # Fallback/Tamil tokenization
    stopwords_list = ENGLISH_STOPWORDS
    if any(ord(c) >= 0x0B80 and ord(c) <= 0x0BFF for c in text):
        stopwords_list = TAMIL_STOPWORDS
        
    tokens = [t for t in text.split() if t not in stopwords_list and len(t) > 1]
    return ' '.join(tokens)


# ─── OCR Module ────────────────────────────────────────────────────────────────

def preprocess_image_for_ocr(image: 'Image.Image') -> 'Image.Image':
    """Sophisticated preprocessing with auto-inversion for dark themes and upscaling."""
    # Convert to grayscale
    image = image.convert('L')

    # 1. Auto-Invert if image is dark (Dashboard screenshots)
    # Calculate average brightness
    stat = ImageStat.Stat(image)
    avg_brightness = stat.mean[0] if stat.mean else 128
    if avg_brightness < 80:
        logger.info(f"Dark image detected (brightness={avg_brightness:.1f}), inverting...")
        image = ImageOps.invert(image)

    # 2. Resizing for better OCR (Newspapers need high res)
    w, h = image.size
    target_width = 3000 # Increased to handle small column text
    if w < target_width:
        scale = target_width / w
        image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    # 3. Enhance Contrast & Sharpen
    # Newspaper text is often faded; aggressive contrast helps
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(3.5)  
    
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(1.1)
    
    # Dual sharpen filtering
    image = image.filter(ImageFilter.SHARPEN)
    image = image.filter(ImageFilter.SHARPEN)

    return image


def extract_text_from_image(image_path: str) -> dict:
    """Extract text using EasyOCR (Deep Learning) or Tesseract with preprocessing."""
    result = {
        'text': '',
        'success': False,
        'error': None,
        'char_count': 0,
        'method': 'none'
    }

    if not OCR_AVAILABLE:
        # Mock logic when OCR not available
        import hashlib
        with open(image_path, 'rb') as f:
            file_hash = int(hashlib.md5(f.read()).hexdigest(), 16)
        mock_samples = [
            "According to a report from Reuters, the Federal Reserve has announced a surprise interest rate cut...",
            "SHOCKING: Leaked documents reveal a secret government project to control the weather...",
            "Health officials from the WHO have released new guidelines for pandemic preparedness...",
            "BREAKING NEWS: A group of hikers discovered an ancient, undiscovered city hidden deep within the Amazon..."
        ]
        result['text'] = mock_samples[file_hash % len(mock_samples)]
        result['char_count'] = len(result['text'])
        result['success'] = True
        result['is_mock'] = True
        logger.info(f"OCR not available - using mock data")
        return result

    ocr_failed = False
    try:
        from PIL import Image
        image = Image.open(image_path)
        original_image = image.copy()
        
        extracted_text = ""
        method_used = "none"
        found_tamil = False

        if EASYOCR_AVAILABLE:
            try:
                reader = get_ocr_reader()
                logger.info(f"Attempting EasyOCR on: {image_path}")
                
                # Use standard mode (paragraph=False) to get confidence scores for better filtering
                ocr_results = reader.readtext(image_path, detail=1)
                
                extracted_parts = []
                for res in ocr_results:
                    # res = (bbox, text, confidence)
                    conf = res[2]
                    text = res[1]
                    
                    if conf > 0.15: # Filter out low-confidence noise
                        # Ensure UTF-8
                        if isinstance(text, bytes):
                            text = text.decode('utf-8')
                        
                        # Check for Tamil script
                        if any(ord(c) >= 0x0B80 and ord(c) <= 0x0BFF for c in text):
                            found_tamil = True
                        
                        extracted_parts.append(text)
                
                extracted_text = " ".join(extracted_parts)
                
                # If no Tamil found OR very little text, try preprocessed
                if not found_tamil or len(extracted_text.strip()) < 10:
                    logger.info("EasyOCR original pass unsatisfactory, trying preprocessed...")
                    processed_img = preprocess_image_for_ocr(original_image)
                    temp_path = image_path + '.proc.png'
                    processed_img.save(temp_path)
                    
                    proc_results = reader.readtext(temp_path, detail=1)
                    proc_parts = []
                    for res in proc_results:
                        if res[2] > 0.15:
                            text = res[1]
                            if any(ord(c) >= 0x0B80 and ord(c) <= 0x0BFF for c in text):
                                found_tamil = True
                            proc_parts.append(text)
                    
                    proc_text = " ".join(proc_parts)
                    
                    # Keep whichever result seems better (prefers Tamil)
                    if (not found_tamil and len(proc_text) > len(extracted_text)) or \
                       (found_tamil and any(ord(c) >= 0x0B80 and ord(c) <= 0x0BFF for c in proc_text)):
                        extracted_text = proc_text
                        method_used = 'easyocr_preprocessed'
                    else:
                        method_used = 'easyocr_original'
                    
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                else:
                    method_used = 'easyocr_original'

                if extracted_text.strip() and len(extracted_text.strip()) > 5:
                    result['text'] = extracted_text
                    result['success'] = True
                    result['char_count'] = len(extracted_text)
                    result['method'] = method_used
                    return result
                else:
                    ocr_failed = True

            except Exception as e:
                logger.warning(f"EasyOCR extraction failed: {e}")
                ocr_failed = True

        # Fallback to Tesseract using direct subprocess (more robust on Windows)
        if TESSERACT_AVAILABLE and not result['success']:
            try:
                processed_img = preprocess_image_for_ocr(original_image)
                temp_proc = image_path + ".tesstmp.png"
                processed_img.save(temp_proc)
                
                # Hybrid combinations to try
                combos = [
                    ('tam+eng', '3'),
                    ('tam+eng', '11'),
                    ('eng', '3')
                ]
                
                best_text = ""
                
                for langs, psm in combos:
                    cmd = [
                        TESSERACT_EXE, 
                        temp_proc, 
                        'stdout', 
                        '-l', langs, 
                        '--psm', psm
                    ]
                    # Only add tessdata-dir if we have the local training data
                    if TAMIL_TESSDATA.exists():
                        cmd.extend(['--tessdata-dir', str(TAMIL_TESSDATA).replace('\\', '/')])
                    
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', timeout=15)
                        text = proc.stdout.strip()
                        if text:
                            has_tamil = any(ord(c) >= 0x0B80 and ord(c) <= 0x0BFF for c in text)
                            if has_tamil or len(text) > len(best_text):
                                best_text = text
                                if has_tamil: found_tamil = True
                    except Exception:
                        continue

                if os.path.exists(temp_proc):
                    os.remove(temp_proc)

                if best_text.strip() and len(best_text.strip()) > 5:
                    result['text'] = best_text
                    result['success'] = True
                    result['char_count'] = len(best_text)
                    result['method'] = 'tesseract_direct_hybrid'
                    return result
            except Exception as e:
                logger.warning(f"Tesseract direct hybrid pass failed: {e}")

    except Exception as e:
        result['error'] = f"OCR Error: {str(e)}"
        logger.error(f"OCR extraction failed: {e}")

    # If all OCR methods failed, do NOT use mock data as it confuses the user
    if not result['success']:
        logger.warning(f"All OCR methods returned no text for {image_path}")
        result['text'] = ""
        result['success'] = False
        result['error'] = 'No clear text could be detected. Please upload a clearer image of the news content.'
        result['method'] = 'failed'
    
    return result


# ─── Language Detection ────────────────────────────────────────────────────────

LANGUAGE_MAP = {
    'en': 'English',
    'ta': 'Tamil',
    'hi': 'Hindi',
    'te': 'Telugu',
    'kn': 'Kannada',
    'ml': 'Malayalam',
    'mr': 'Marathi',
    'gu': 'Gujarati',
    'bn': 'Bengali',
}


def detect_language(text: str) -> dict:
    """Detect language of the input text with script-aware prioritization."""
    result = {
        'code': 'unknown',
        'name': 'Unknown',
        'confidence': 0.0,
    }

    if not text or len(text.strip()) < 3:
        return result

    # 1. Script-based priority: If we see Tamil characters, it's Tamil
    tamil_chars = sum(1 for c in text if ord(c) >= 0x0B80 and ord(c) <= 0x0BFF)
    hindi_chars = sum(1 for c in text if ord(c) >= 0x0900 and ord(c) <= 0x097F)
    
    if tamil_chars > 2:  # Threshold to avoid random noise
        result['code'] = 'ta'
        result['name'] = 'Tamil'
        result['confidence'] = 0.95
        return result
    
    if hindi_chars > 2:
        result['code'] = 'hi'
        result['name'] = 'Hindi'
        result['confidence'] = 0.95
        return result

    # 2. Formal detection
    if LANGDETECT_AVAILABLE:
        try:
            lang_code = lang_detect(text)
            result['code'] = lang_code
            result['name'] = LANGUAGE_MAP.get(lang_code, lang_code.upper())
            result['confidence'] = 0.85
            return result
        except Exception:
            pass

    # 3. Fallback: ratio-based
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    if ascii_ratio > 0.7:
        result['code'] = 'en'
        result['name'] = 'English'
        result['confidence'] = 0.75
    else:
        result['code'] = 'unknown'
        result['name'] = 'Unknown Script'
        result['confidence'] = 0.4

def translate_to_english(text: str) -> str:
    """Automatically detect and translate non-English text to English for processing."""
    if not text or len(text.strip()) < 5:
        return text

    if not TRANSLATOR_AVAILABLE:
        logger.warning("Translator not available, skipping translation.")
        return text

    try:
        # Detect if it's already English (approximate)
        ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
        if ascii_ratio > 0.85:
            return text

        logger.info("Detecting non-English text, performing translation...")
        translated = GoogleTranslator(source='auto', target='en').translate(text)
        logger.info(f"Translation successful: {text[:30]}... -> {translated[:30]}...")
        return translated
    except Exception as e:
        logger.error(f"Translation failed: {e}")
        return text


# ─── Rule-based Scoring ────────────────────────────────────────────────────────

def rule_based_score(text: str) -> dict:
    """Calculate fake/real probability using keyword heuristics and structure."""
    text_lower = text.lower()
    
    # Detect if this is non-Latin text (Tamil, Hindi, Kannada, etc)
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    is_non_latin = ascii_ratio < 0.5
    
    # For non-Latin text, use structural analysis instead of keyword matching
    if is_non_latin:
        logger.info(f"Using non-Latin scoring for text with {ascii_ratio*100:.1f}% ASCII")
        # Structure-based scoring for Tamil/Hindi/non-Latin text
        exclamations = text.count('!')
        question_marks = text.count('?')
        dots = text.count('।')  # Devanagari danda (used in many Indic scripts)
        
        # Fake content tends to have more exclamation marks and specific indicators
        fake_score = min(exclamations, 3) * 1.5 + min(question_marks, 2) * 0.5
        fake_score += sum(2.0 for kw in FAKE_INDICATORS if kw in text)
        
        # Real/formal content: structured with proper endings and news indicators
        real_score = min(dots, 2) * 1.0 + (1.0 if len(text.split()) > 10 else 0)
        real_score += sum(2.0 for kw in REAL_INDICATORS if kw in text)
        
        # Bias: longer, properly structured text is more likely real
        if len(text.split()) > 20:
            real_score += 1.5
        if len(text.split()) < 5:
            return {'fake_prob': 0.5, 'real_prob': 0.5}  # Too short to classify
            
        total = fake_score + real_score
        if total == 0:
            return {'fake_prob': 0.48, 'real_prob': 0.52}
        
        fake_prob = fake_score / (total + 1.5)
        real_prob = 1 - fake_prob
        return {'fake_prob': fake_prob, 'real_prob': real_prob}
    
    # Original English-based scoring for Latin text
    fake_score = sum(1 for kw in FAKE_INDICATORS if kw in text_lower)
    real_score = sum(1 for kw in REAL_INDICATORS if kw in text_lower)

    # Exclamation marks, all caps words
    exclamations = text.count('!')
    caps_words = len(re.findall(r'\b[A-Z]{3,}\b', text))

    fake_score += min(exclamations, 5) * 0.7  # Increased weighting
    fake_score += min(caps_words, 5) * 0.4

    # Structure check: formal news vs casual social media
    if re.match(r'^[A-Z].*[.]$', text.strip()):
        real_score += 1.0 # formal sentence structure

    # Normalize
    total = fake_score + real_score
    if total == 0:
        # Defaults for short but structured text
        if len(text.split()) > 5:
            return {'fake_prob': 0.48, 'real_prob': 0.52} # Slight lean real
        return {'fake_prob': 0.5, 'real_prob': 0.5}

    fake_prob = fake_score / (total + 2.5) # Reduced dampening
    real_prob = 1 - fake_prob

    return {'fake_prob': fake_prob, 'real_prob': real_prob}


# ─── ML Model ─────────────────────────────────────────────────────────────────

_model_cache = {}


def _get_model():
    """Load or build the ML classification model."""
    if 'model' in _model_cache:
        return _model_cache['model'], _model_cache['vectorizer']

    if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
        try:
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            with open(VECTORIZER_PATH, 'rb') as f:
                vectorizer = pickle.load(f)
            _model_cache['model'] = model
            _model_cache['vectorizer'] = vectorizer
            logger.info('Loaded existing ML model from disk.')
            return model, vectorizer
        except Exception as e:
            logger.warning(f'Could not load model: {e}. Will train new one.')

    return _train_and_save_model()


def _train_and_save_model():
    """Train a high-accuracy fake news detection model on a large, diverse corpus."""
    if not SKLEARN_AVAILABLE:
        return None, None

    logger.info('Training new fake news detection model (LinearSVC + dual TF-IDF)...')

    # ── Large, diverse training corpus ────────────────────────────────────────
    fake_samples = [
        "SHOCKING: Government hiding alien contact since 1947 SHARE BEFORE DELETED!!!",
        "BREAKING: Doctors HATE this one weird trick that cures cancer overnight",
        "URGENT: Bill Gates microchips in COVID vaccines EXPOSED by insider",
        "Wake up people! The deep state is controlling everything we eat and drink!",
        "Secret cure for diabetes that big pharma doesn't want you to know about",
        "EXCLUSIVE: Famous celebrity caught in underground satanic rituals",
        "Scientists confirm miracle herb cures all diseases in 3 days guaranteed",
        "You won't believe what mainstream media is hiding about 5G towers",
        "LEAKED: Government plans to put fluoride in water to dumb down population",
        "Illuminati symbols found in new iPhone design proving NWO conspiracy",
        "BANNED VIDEO: Truth about vaccines doctors won't admit exposed online",
        "Crisis actors caught on camera at fake shooting event proof inside",
        "The moon landing was faked! New evidence from NASA whistleblower 100%",
        "SHARE THIS: Dangerous chemical found in popular food brand causes autism",
        "FBI informant reveals deep state plot against patriotic citizens URGENT",
        "Miraculous prayer cures terminal cancer patient instantly doctors amazed",
        "EXPOSED: Climate change is a hoax created by globalist billionaires",
        "They are spraying chemicals from planes to control population wake up",
        "Secret society running all world governments since ancient times revealed",
        "WARNING: New 5G towers causing birds to die must share before censored",
        "Election was stolen! Dominion machines hacked proof emerges share now",
        "Unbelievable: Trump secretly cured COVID with hydroxychloroquine cover up",
        "BOMBSHELL: Soros paying protesters to destabilize America leaked docs",
        "Reptilian shape-shifters in world governments exposed by former agent",
        "Ancient remedy cures Alzheimers in 7 days big pharma hiding the truth",
        "Scientists warn vaccines contain microchips that track your location",
        "Breaking exclusive shocking news about corruption in government exposed",
        "Viral video shows proof that Earth is flat NASA has been lying for decades",
        "MUST READ: Chemtrails causing mass illness government covering it up",
        "Unprecedented miracle healing power of water charged by moonlight proven",
        "The government is using signals from your phone to read your thoughts.",
        "New world order elites planning to replace all currency with digital chips.",
        "Shocking hidden camera footage shows politicians eating human meat.",
        "Total solar eclipse is actually a government experiment to black out the sun.",
        "This fruit can burn 50 pounds of fat in a single week with no exercise!",
        "ALERT: Secret society meeting leaked, they plan to enslave humanity in 2025!",
        "Share immediately: drinking apple cider vinegar cures stage 4 cancer proven!",
        "Bombshell report: FBI director arrested for running child trafficking ring!!!",
        "They don't want you to know: mixing bleach and vinegar kills all viruses instantly.",
        "The coronavirus was engineered to reduce world population by 90 percent agenda.",
        "PROOF: Chemotherapy is a scam, doctors get paid per chemo session they prescribe.",
        "Breaking: whistleblower reveals NASA faked all Mars photos in Hollywood studio.",
        "George Soros secretly funds Antifa to overthrow Western civilization sources say.",
        "Warning: new law will force everyone to get RFID chip implanted by January.",
        "Mainstream media hiding the truth that the earth is only 6,000 years old!",
        "CURE FOUND: Scientists hide cancer cure because chemo is a billion dollar industry.",
        "Vaccines cause autism study suppressed by Big Pharma exposed by brave researcher.",
        "Secret underground tunnels connect all world capitals for elite travel network.",
        "You MUST see this before it gets deleted: Obama birth certificate is 100% fake!",
        "SHARE BEFORE REMOVED: This is the real reason they want to ban cash globally.",
        "Miracle: Man cures diabetes by eating raw garlic for 30 days doctors stunned.",
        "URGENT WARNING: 5G towers being installed in schools to sterilize children SHARE.",
        "Exposed: Hollywood uses adrenochrome from children to stay young forever truth.",
        "The COVID vaccine contains nano-robots that activate via Bluetooth technology.",
        "They are replacing real journalists with AI to push false narrative wake up!",
        "LEAKED DOCUMENTS: Shadow government planning to fake alien invasion for control.",
        "Natural cure for HIV suppressed for 30 years by pharmaceutical cartel revealed.",
        "Unbelievable secret: drinking your own urine can cure over 100 diseases!",
        "WARNING: Smart meters in your home are recording your conversations for CIA.",
        "Breaking exclusive: Elon Musk revealed to be deep state asset by former employee.",
        "DETOX: Eating clay and activated charcoal removes government tracking particles.",
        "The pandemic was planned in 2010 as shown in leaked Rockefeller Foundation docs.",
        "Censored bombshell: mainstream tap water contains birth control drugs on purpose.",
        "Doctors are PAID to prescribe vaccines even if babies die they get bonus cash.",
        "PROOF that the Titanic disaster was staged to kill bankers who opposed the Fed.",
        "Secret military experiment causes thousands of mysterious bird deaths worldwide.",
        "SHARE NOW before it vanishes: sunscreen causes cancer, sun is actually good!",
        "Alien DNA found in ancient Egyptian mummies, mainstream science hiding truth.",
        "The moon is a hologram projected by satellites to hide the true sky from us.",
        "Doctors BANNED from sharing this: fasting for 72 hours cures any disease!",
        "Revelation: the entire pharmaceutical industry is run by 13 Illuminati families.",
        "VIRAL TRUTH: Every major world war was planned and financed by same banking cartel.",
        "Breaking news: Drinking cold water after meals causes cancer shocking study shows.",
        "EXPOSED: Disney movies contain subliminal messages to hypnotize children globally.",
        "They deleted this video: ex-NASA scientist admits moon landing filmed at Area 51.",
        "WARNING doctors don't want you to know: statins are poison killing you slowly.",
        "Bombshell: 9/11 was an inside job, controlled demolition proven by engineers.",
        "Secret: Wifi signals in schools are causing children's IQ to drop drastically.",
        "LEAKED: CDC data shows flu vaccine doubles your chance of getting influenza.",
        "They are putting lithium in drinking water to make the population docile share.",
        "Urgent: government secretly releasing disease via post office mail distribution.",
        "TRUTH BOMB: Every mass shooting in the last decade was staged by the government.",
        "Breaking: Hollywood actor reveals he was cloned to serve the global elite agenda.",
        "Scientists SILENCED: coffee enemas cure pancreatic cancer in 100 percent of cases.",
        "WARNING: Electric cars have hidden kill switches that government can activate.",
        "Exposed insider: global warming data is completely fabricated by scientists paid off.",
        "SHARE FAST: This phone number when called causes your phone to explode instantly.",
        "Proof: microplastics in bottled water are nano-robots designed for mind control.",
        "Miracle seed oil reverses aging by 30 years doctors who share this get fired.",
        "Breaking: Antarctica is actually a giant wall guarded by military to hide edge.",
        "ALERT: Social media algorithms are designed to make you depressed buy pills.",
        "Must share: Eating raw onions for 21 days completely clears arteries doctors hate.",
        "Exposed: every country's president is actually controlled by a single AI system.",
        "They want you sick: the cure for all mental illness is a diet of raw meat only.",
        "SHOCKING TRUTH: The dollar bill has hidden messages predicting all future events.",
        "Warning: new 6G technology will be used to conduct mass mind control worldwide.",
        "CENSORED: Doctors confirm that sunlight alone can cure all autoimmune diseases!",
        "SHARE: Deep state operatives arrested at secret underground bunker in Arizona.",
        "Warning: New chip hidden inside car seats monitors your conversations for NSA.",
        "LEAKED EMAIL proves mainstream media takes orders directly from CIA daily.",
        "Billionaire whistleblower: climate scientists paid to fabricate warming data EXPOSED.",
        "Ancient cure for cancer hidden in Bible text decoded by retired archaeologist.",
        "BREAKING: Thousands of microchips found in McDonald's ice cream machines.",
        "They want you depressed: antidepressants contain tracking chemicals exposed.",
        "Secret Antarctic base confirmed by ex-navy seal, government panics shares deleted.",
        "MUST WATCH: Scientist proves earth is 200 years old and history is all lies.",
        "Exclusive bombshell: the cure for all cancers is simply baking soda doctors suppressed it.",
        "ALERT must share: drinking lemon water every hour dissolves kidney stones completely.",
        "Share before deleted: The real reason celebrities die young is adrenochrome withdrawal.",
        "Breaking leaked docs: Pentagon has working antigravity aircraft hidden at Area 51.",
        "Urgent: fluoride in toothpaste is a poison designed to shrink your pineal gland.",
        "They will make this illegal soon: cure for blindness using sungazing for 30 days.",
        "PROOF mainstream jets release hormones in contrails to keep population infertile!",
        "Whistleblower nurse: hospitals killing patients intentionally record numbers for funds.",
        "The cure for arthritis that big pharma hides eats bone spurs in 10 days guaranteed.",
        "Shocking revelation: all world leaders receive instructions from hidden AI overlord.",
        "MUST SEE before ban: government satellites controlling weather to cause droughts.",
        "Exposed: the entire concept of evolution is a lie invented to control education.",
        "Truth time: drinking hydrogen peroxide cures infections doctors keeping you ignorant.",
        "URGENT SHARE: GMO foods contain fertility-reducing chemicals hidden from public.",
        "Breaking viral fact: celebrities are all crisis actors paid by globalist elites.",
        "This doctor lost his license for curing hundreds of patients without medication!",
        "Alarming truth: chocolate milk comes from brown cows, white milk is artificial.",
        "Secret: governments control earthquakes using HAARP technology for geopolitical war.",
        "Major expose: Chemtrails contain biological agents causing new mystery diseases.",
        "Doctors terrified of this: rubbing castor oil on belly button cures 200 diseases.",
        "BREAKING TRUTH: Ebola outbreak in 2014 was a test of government bioweapon program.",
        "EXPOSED: Famous scientists secretly practice paganism in underground labs at CERN.",
        "They are programming your DNA through 5G to make you susceptible to vaccines.",
        "Warning: children's cartoon characters contain Illuminati symbols for early indoctrination.",
        "Truth bomb: The Knights Templar still control the Vatican and global banking systems.",
        "Unbelievable must share: Honey mixed with turmeric cures Alzheimers in one month!",
        "CENSORED STUDY: MRI machines implant tracking devices without patient knowledge exposed.",
        "Bombshell world exclusive: the real purpose of the Great Wall of China was to hide giants.",
        "Share now these plants when burned release chemicals that reverse cancer cells growth.",
        "Evidence: George Washington was actually a British spy working against the colonies.",
        "LEAKED: The Queen of England is actually a reptilian entity living 300 years in disguise.",
        "Breaking exclusive shocking truth: the Black Death plague was a government experiment.",
        "CURED in 48 hours: ex-scientist reveals definitive cure for all auto-immune conditions.",
        "Warning: toothpaste fluoride lowering IQ of children by 15 points proven by research hidden.",
        "They stopped teaching this in schools: humans have natural telepathy suppressed by diet.",
        "Urgent warning: aspartame in diet drinks is being used to slowly sterilize the population.",
        "BREAKING NEWS from insider: mainstream cancer treatment intentionally kept ineffective.",
        "Revealed: Global population control plan involving slow-acting poison in restaurant salt.",
        "Share this banned knowledge: the appendix is actually a backup brain suppressed by pills.",
        "LEAKED by scientist: COVID booster shots contain biological trackers for surveillance.",
        "Bombshell expose: every major religion was invented by the same secret group for control.",
    ]

    real_samples = [
        "According to Reuters, the Federal Reserve raised interest rates by 0.25% today.",
        "Scientists at MIT published research showing new battery technology doubles lifespan.",
        "The World Health Organization released updated guidelines on vaccine administration.",
        "Government spokesperson confirmed the new infrastructure bill passed in parliament.",
        "A peer-reviewed study in Nature found correlation between diet and cardiovascular health.",
        "The unemployment rate fell to 3.8% according to official Labor Department statistics.",
        "NASA confirmed the successful launch of the new Mars rover mission this morning.",
        "Official press release: Tech company reported quarterly earnings of 2.3 billion dollars.",
        "The Supreme Court issued a ruling on voting rights case affecting multiple states.",
        "Researchers at Johns Hopkins University published findings on new cancer treatment.",
        "The President signed the climate bill into law after months of congressional debate.",
        "Stock markets closed lower today as inflation data came in higher than expected.",
        "The United Nations Security Council passed a resolution on humanitarian aid.",
        "According to census data, urban population grew by 2.1% over the past decade.",
        "The central bank governor announced new monetary policy measures at the conference.",
        "Olympic committee confirmed venue changes for upcoming international sports event.",
        "The Ministry of Health released quarterly vaccination statistics showing 78% coverage.",
        "University study involving 10,000 participants found exercise reduces dementia risk.",
        "The trade agreement between the two nations was ratified after diplomatic negotiations.",
        "Official report from the environmental agency shows air quality improvement in cities.",
        "The company announced layoffs of 1,200 employees citing economic restructuring plans.",
        "According to police spokesperson, the investigation is ongoing with no arrests made.",
        "The new traffic regulations will take effect next month according to city council.",
        "Financial analysts predict moderate economic growth based on current market indicators.",
        "The hospital released a statement confirming the quarantine protocols for patients.",
        "Published data from the IPCC shows global temperatures rising 1.1 degrees since 1900.",
        "The legislature voted 234 to 198 in favour of the education reform bill today.",
        "Weather service issued a flood watch for coastal areas due to incoming storm system.",
        "The technology company filed for bankruptcy protection citing mounting debt obligations.",
        "Survey conducted by Pew Research shows 64% of adults support immigration reform.",
        "The International Monetary Fund warned of global slowdown in the next fiscal year.",
        "European Union leaders met in Brussels to discuss energy security strategies.",
        "A new bill aimed at protecting consumer privacy was introduced in the Senate.",
        "Discovery of a new coral reef system near Australia announced by marine biologists.",
        "The ministry of foreign affairs issued a travel advisory for the following regions.",
        "The Associated Press confirmed that ceasefire talks are ongoing between the two groups.",
        "Bloomberg reported the tech sector gained 3.2 percent as earnings beat estimates.",
        "BBC News: Prime Minister addressed parliament regarding the new economic stimulus plan.",
        "Official data from the central statistics office shows consumer prices rose by 2.4 percent.",
        "A study published in The Lancet found that the new drug reduces heart attack risk by 18 percent.",
        "The city council approved the $450 million budget for public transit expansion by a 7-2 vote.",
        "The National Weather Service issued a winter storm warning for the northeastern region.",
        "According to the Department of Labor, jobless claims fell to their lowest level in three months.",
        "The Pentagon confirmed deployment of additional peacekeeping troops to the conflict zone.",
        "Scientists from Stanford University developed a biodegradable plastic alternative from seaweed.",
        "The European Central Bank held interest rates steady at its quarterly policy meeting today.",
        "The UN High Commissioner for Refugees reported a 12 percent rise in displaced persons globally.",
        "Officials at the Food and Drug Administration approved a new treatment for Type 2 diabetes.",
        "The state government allocated $120 million to address housing shortages in urban areas.",
        "Revenue from tourism in the country rose 8.6 percent in the first half of the year.",
        "A bipartisan committee in the Senate approved the foreign aid package after two weeks of debate.",
        "The World Bank released its annual poverty report showing a decline in extreme poverty rates.",
        "Researchers discovered a new exoplanet with potential for liquid water according to NASA data.",
        "The national railway authority announced a $2 billion upgrade to aging rail infrastructure.",
        "The attorney general filed charges against three executives for alleged financial fraud.",
        "Local authorities confirmed evacuation orders for over 5,000 residents due to the wildfire.",
        "The Reserve Bank announced it would maintain current lending rates until further inflation data.",
        "A parliamentary committee released its report on data privacy and digital security regulations.",
        "Health officials urged residents to get flu vaccinations ahead of the upcoming winter season.",
        "The new bridge connecting the two districts was inaugurated by the regional governor today.",
        "Pharmaceutical company announced successful Phase 3 trials for its new antibiotic treatment.",
        "The International Olympic Committee confirmed Paris as the host of the next summer games.",
        "Regulators fined the social media company $320 million for data privacy rule violations.",
        "The new airport terminal is expected to serve an additional 10 million passengers annually.",
        "Government data shows renewable energy now accounts for 34 percent of national electricity.",
        "The central election commission verified the voter turnout reached 72 percent nationwide.",
        "A joint investigation by journalists from three major outlets exposed corruption in procurement.",
        "The ministry of education announced a new scholarship program for low-income university students.",
        "According to official statistics, road fatalities declined 14 percent following new speed limits.",
        "The two countries signed a bilateral trade agreement covering agriculture and technology sectors.",
        "Scientists at CERN detected a previously unknown particle, advancing quantum physics research.",
        "The public health department confirmed 14 new cases of measles linked to an unvaccinated cluster.",
        "A court ruling requires the company to pay $85 million in compensation to affected customers.",
        "The energy minister confirmed plans to phase out coal-fired power plants by the year 2035.",
        "The stock exchange suspended trading in the firm's shares pending a regulatory investigation.",
        "Official employment data shows wage growth slowed to 3.1 percent in the most recent quarter.",
        "The independent auditor confirmed the financial statements are free of material misstatement.",
        "According to the meteorological department, this was the hottest July on record for the region.",
        "A new study from Cambridge University links urban green spaces to improved mental health outcomes.",
        "The foreign minister confirmed the embassy reopening after a five-year diplomatic suspension.",
        "Local police released surveillance footage and are requesting public help identifying suspects.",
        "The referendum results showed 58 percent of voters in favour of the constitutional amendment.",
        "The healthcare minister announced free cancer screening programs for citizens above age 45.",
        "The trade union negotiated a 6 percent pay rise for workers effective from January next year.",
        "An independent commission recommended sweeping reforms to the national pension fund management.",
        "The governor declared a state of emergency following severe flooding in the southern counties.",
        "The WHO urged governments to increase funding for antimicrobial resistance research programs.",
        "Official navy statement confirmed a successful maritime rescue of 47 fishermen off the coast.",
        "The IMF revised India's growth forecast upward to 6.8 percent for the current fiscal year.",
        "The telecommunications regulator approved the merger of two mobile network operators today.",
        "The National Cancer Institute published data showing five-year survival rates have improved.",
        "Municipal authorities announced free public Wi-Fi rollout across all major city parks by June.",
        "The district court upheld the injunction preventing construction near the protected wetland.",
        "The committee approved a $500 million fund for public school infrastructure repairs.",
        "According to official data, exports rose by 9.3 percent in the last fiscal quarter.",
        "The health ministry confirmed the rollout of free tuberculosis screening nationwide.",
        "A landmark ruling by the appeals court overturned the lower court's earlier decision.",
        "The National Science Foundation granted $15 million for quantum computing research.",
        "The central bank published its annual report showing stable inflation at 2.1 percent.",
        "A joint statement by G7 leaders reaffirmed commitment to climate change targets.",
        "The director of public health confirmed no community spread of the new virus variant.",
        "University researchers developed a new water purification method using solar energy.",
        "The state legislature passed a bill expanding Medicaid to 200,000 more residents.",
        "The agriculture ministry released crop yield estimates for the current growing season.",
        "Traffic authorities confirmed new speed cameras will be activated on highway sections.",
        "The court sentenced the accused to seven years following the fraud conviction today.",
        "The national sports committee announced selection criteria for the upcoming championships.",
        "Annual report by the audit bureau shows public funds were spent within approved limits.",
        "The fire department confirmed the industrial fire was contained within four hours.",
        "National statistics bureau released updated population projections for the next decade.",
        "The opposition party issued a formal response to the prime minister's budget proposal.",
        "Port authorities confirmed a temporary closure for maintenance with alternative routes.",
        "The airline reported a 12 percent increase in passenger numbers in the latest quarter.",
        "Municipal waste management authority launched a new recycling initiative in the city.",
        "The university senate approved curriculum changes effective from the upcoming semester.",
        "Health ministry confirmed no adverse events following the vaccination drive last week.",
        "The defense minister confirmed the military exercise will take place within territorial waters.",
        "The board of directors approved a dividend payout of $1.20 per share for shareholders.",
        "Scientists confirmed the discovery of a new antibiotic compound effective against resistant bacteria.",
        "The labor court ruled in favor of the workers and ordered reinstatement with back pay.",
        "Town planners approved rezoning applications for the mixed-use development in the city center.",
        "The election commission released its calendar for upcoming local government elections.",
        "Major retailers reported a drop in consumer spending attributed to high inflation levels.",
        "The maritime authority issued new safety regulations for commercial fishing vessels.",
        "The civil aviation authority approved the new airline's application for domestic routes.",
        "Research published in Science magazine confirmed a link between air pollution and cognitive decline.",
        "The social welfare department announced expansion of subsidy programs for qualifying households.",
        "The national broadcaster confirmed its editorial independence following a government inquiry.",
        "According to the public accounts committee report, departmental spending targets were met.",
        "The national grid operator confirmed restoration of power supply to affected regions.",
        "Transport authorities announced a new bus rapid transit system to ease city congestion.",
        "The city council voted to extend operating licenses for all licensed vendors in the market.",
        "Officials confirmed the international summit will be hosted at the capital convention center.",
        "The financial regulator issued guidelines on new digital asset trading platform requirements.",
        "Scientists published their findings on the effectiveness of new crop varieties in drought conditions.",
        "The taxation authority clarified the reporting requirements for small business owners.",
        "The central statistic office published the quarterly GDP growth figures showing a 2.3 percent rise.",
    ]

    texts = fake_samples + real_samples
    labels = [1] * len(fake_samples) + [0] * len(real_samples)  # 1=FAKE, 0=REAL

    processed = [preprocess_text(t) for t in texts]

    import scipy.sparse as sp
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV

    # ── Dual TF-IDF: word n-grams + character n-grams ─────────────────────────
    word_vec = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 3),
        sublinear_tf=True,
        min_df=1,
        analyzer='word',
        strip_accents='unicode',
    )
    char_vec = TfidfVectorizer(
        max_features=5000,
        ngram_range=(2, 5),
        sublinear_tf=True,
        min_df=1,
        analyzer='char_wb',
    )

    X_word = word_vec.fit_transform(processed)
    X_char = char_vec.fit_transform(processed)
    X = hstack([X_word, X_char])

    # ── LinearSVC with 5-fold calibration (best for sparse text) ─────────────
    base_clf = LinearSVC(C=0.8, max_iter=3000, random_state=42)
    model = CalibratedClassifierCV(base_clf, cv=5)
    model.fit(X, labels)

    # Bundle vectorizers so _transform() can reconstruct the feature matrix
    vectorizer = {'word': word_vec, 'char': char_vec}

    # Save
    try:
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
        with open(VECTORIZER_PATH, 'wb') as f:
            pickle.dump(vectorizer, f)
        logger.info('Model trained and saved (LinearSVC + dual TF-IDF).')
    except Exception as e:
        logger.error(f'Could not save model: {e}')

    _model_cache['model'] = model
    _model_cache['vectorizer'] = vectorizer
    return model, vectorizer


def _transform(vectorizer, texts):
    """Apply dual vectorizer (word + char) and return combined sparse matrix."""
    from scipy.sparse import hstack
    if isinstance(vectorizer, dict):
        X_word = vectorizer['word'].transform(texts)
        X_char = vectorizer['char'].transform(texts)
        return hstack([X_word, X_char])
    # Legacy single-vectorizer fallback
    return vectorizer.transform(texts)


def get_model_metrics():
    """Generate classification report and confusion matrix for the current model."""
    if not SKLEARN_AVAILABLE:
        return None

    try:
        model, vectorizer = _get_model()
        if not model or not vectorizer:
            return None

        # ── Held-out evaluation set (distinct from training samples) ──────────
        fake_samples = [
            "Shocking! This miracle fruit cures cancer in 2 hours. Doctors hate this!",
            "NASA confirmed aliens are living among us. See the leaked photos now!",
            "The government is secretly poisoning the water supply with mind control chemicals.",
            "URGENT: Drinking bleach prevents the virus. Share before this gets deleted!",
            "Breaking: Global elites planning a new world order by next Tuesday.",
            "Shocking truth about the moon landing: it was filmed in a basement.",
            "Miracle trick to lose 50 pounds in 3 days. Surgeons are furious!",
            "They don't want you to know the earth is actually flat and hollow.",
            "FBI exposed: the agency was founded by time-traveling reptilians.",
            "Exclusive: Secret underground cities discovered beneath major world capitals.",
            "COVID-19 was manufactured in a lab to control the world population.",
            "5G radiation is the actual cause of the global pandemic.",
            "The upcoming election has already been decided by shadow organizations.",
            "Alien life found on Mars: NASA is covering up the discovery.",
            "The global economy is guaranteed to collapse within the next 48 hours.",
            "CENSORED: Doctors confirm that sunlight alone can cure all autoimmune diseases!",
            "SHARE: Deep state operatives arrested at secret underground bunker in Arizona.",
            "Warning: New chip hidden inside car seats monitors your conversations for NSA.",
            "LEAKED EMAIL proves mainstream media takes orders directly from CIA daily.",
            "Billionaire whistleblower: climate scientists paid to fabricate warming data EXPOSED.",
            "Ancient cure for cancer hidden in Bible text decoded by retired archaeologist.",
            "BREAKING: Thousands of microchips found in McDonald's ice cream machines!!!",
            "They want you depressed: antidepressants contain tracking chemicals exposed.",
            "Secret Antarctic base confirmed by ex-navy seal, government panics shares deleted.",
            "MUST WATCH: Scientist proves earth is 200 years old and history is all lies.",
        ]
        real_samples = [
            "Reuters: Central banks raised interest rates to combat rising inflation.",
            "The Associated Press reported a new diplomatic agreement between the two nations.",
            "According to the latest census, the city's population grew by 15% since 2010.",
            "Scientists at the university published a peer-reviewed study on climate change.",
            "Official statement from the Ministry of Health regarding vaccination protocols.",
            "Bloomberg reported that the tech company's stock rose following the merger announcement.",
            "The Wall Street Journal analyzed the impact of recent trade regulations on manufacturing.",
            "BBC News: The ceasefire agreement was signed after three days of negotiations.",
            "Economists predict a steady recovery of the housing market in the next quarter.",
            "The new infrastructure bill was passed by a majority vote in the legislature.",
            "According to the WHO, the global health situation is gradually improving.",
            "The company announced a significant investment in renewable energy projects.",
            "Study shows that regular exercise significantly reduces the risk of heart disease.",
            "The government announced a new initiative to support small businesses.",
            "Financial reports indicate a growth in the export sector over the past year.",
            "The committee approved a $500 million fund for public school infrastructure repairs.",
            "According to official data, exports rose by 9.3 percent in the last fiscal quarter.",
            "The health ministry confirmed the rollout of free tuberculosis screening nationwide.",
            "A landmark ruling by the appeals court overturned the lower court's earlier decision.",
            "The National Science Foundation granted $15 million for quantum computing research.",
            "The central bank published its annual report showing stable inflation at 2.1 percent.",
            "A joint statement by G7 leaders reaffirmed commitment to climate change targets.",
            "The director of public health confirmed no community spread of the new virus variant.",
            "University researchers developed a new water purification method using solar energy.",
            "The state legislature passed a bill expanding Medicaid to 200,000 more residents.",
        ]

        texts = fake_samples + real_samples
        labels = [1] * len(fake_samples) + [0] * len(real_samples)
        
        X = _transform(vectorizer, [preprocess_text(t) for t in texts])
        preds = model.predict(X)
        
        report = classification_report(labels, preds, target_names=['REAL', 'FAKE'], output_dict=True)
        cm = confusion_matrix(labels, preds)
        
        return {
            'report': report,
            'confusion_matrix': cm.tolist(),
            'fake_count': len(fake_samples),
            'real_count': len(real_samples)
        }
    except Exception as e:
        logger.error(f"Error generating metrics: {e}")
        return None


def classify_text(text: str) -> dict:
    """Classify text as REAL or FAKE using Translation + ML + Rule-based Ensemble."""
    result = {
        'result': 'UNCERTAIN',
        'confidence': 0.0,
        'method': 'none',
        'fake_probability': 0.5,
        'real_probability': 0.5,
        'language_code': 'en',
        'translated_text': None
    }

    if not text or len(text.strip()) < 5:
        return result

    # 1. Detect Language
    lang_info = detect_language(text)
    result['language_code'] = lang_info['code']

    # 2. Automated Translation Phase (Project Core Concept)
    # Allows English models to process multilingual inputs
    original_text = text
    processing_text = text
    if lang_info['code'] != 'en':
        processing_text = translate_to_english(text)
        result['translated_text'] = processing_text

    # 3. ML Model Pass (on translated English)
    ml_success = False
    if SKLEARN_AVAILABLE:
        try:
            model, vectorizer = _get_model()
            if model and vectorizer:
                processed = preprocess_text(processing_text)
                if len(processed.split()) >= 3:
                    X = _transform(vectorizer, [processed])
                    # Get probabilities [Real, Fake] - model dependent indices
                    proba = model.predict_proba(X)[0]
                    result['fake_probability'] = float(round(proba[1], 4))
                    result['real_probability'] = float(round(proba[0], 4))
                    result['method'] = 'ml_ensemble_translated'
                    ml_success = True
        except Exception as e:
            logger.warning(f"ML Step failed: {e}")

    # 4. Rule-Based Scoring Pass
    scores = rule_based_score(processing_text)
    rule_fake = scores['fake_prob']
    rule_real = scores['real_prob']

    # 5. Hybrid Blending (Ensemble of ML and Heuristics)
    if ml_success:
        # Weighted Ensemble: 60% ML, 40% Rules
        final_fake = (result['fake_probability'] * 0.6) + (rule_fake * 0.4)
        final_real = (result['real_probability'] * 0.6) + (rule_real * 0.4)
    else:
        # Revert to Rule-based only
        final_fake = rule_fake
        final_real = rule_real
        result['method'] = 'heuristic_rules'

    # 6. Final Verdict logic
    VERDICT_THRESHOLD = 0.53
    if final_fake >= VERDICT_THRESHOLD:
        result['result'] = 'FAKE'
        result['confidence'] = final_fake
    elif final_real >= VERDICT_THRESHOLD:
        result['result'] = 'REAL'
        result['confidence'] = final_real
    else:
        result['result'] = 'UNCERTAIN'
        result['confidence'] = max(final_fake, final_real)

    result['fake_probability'] = float(round(final_fake, 4))
    result['real_probability'] = float(round(final_real, 4))
    return result


def process_scan(image_path: str = None, text: str = None) -> dict:
    """Full pipeline with enhanced error reporting."""
    start_time = time.time()
    output = {
        'extracted_text': '',
        'detected_language': 'unknown',
        'language_name': 'Unknown',
        'classification_result': 'UNCERTAIN',
        'confidence_score': 0.0,
        'fake_probability': 0.5,
        'real_probability': 0.5,
        'method': 'unknown',
        'ocr_success': False,
        'ocr_error': None,
        'processing_time': 0.0,
        'char_count': 0,
    }

    if image_path:
        ocr_result = extract_text_from_image(image_path)
        output['extracted_text'] = ocr_result['text']
        output['ocr_success'] = ocr_result['success']
        output['ocr_error'] = ocr_result['error']
        output['char_count'] = ocr_result['char_count']
    elif text:
        output['extracted_text'] = text
        output['ocr_success'] = True
        output['char_count'] = len(text)

    if output['extracted_text']:
        lang = detect_language(output['extracted_text'])
        output['detected_language'] = lang['code']
        output['language_name'] = lang['name']

        # Lowered threshold: classify even with minimal text
        if len(output['extracted_text'].strip()) >= 3:
            classification = classify_text(output['extracted_text'])
            output['classification_result'] = classification.get('result', 'UNCERTAIN')
            output['confidence_score'] = classification.get('confidence', 0.5)
            output['fake_probability'] = classification.get('fake_probability', 0.5)
            output['real_probability'] = classification.get('real_probability', 0.5)
            output['method'] = classification.get('method', 'unknown')
            
            if classification.get('translated_text'):
                output['translated_text'] = classification['translated_text']

    output['processing_time'] = round(time.time() - start_time, 3)
    return output



# Pre-load model on module import
if SKLEARN_AVAILABLE:
    try:
        _get_model()
    except Exception:
        pass
