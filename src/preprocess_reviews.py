import os
import re
import html
import string
import warnings
from pathlib import Path

import pandas as pd
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings('ignore')

# Load data
input_path = Path(r'C:\Users\Acer\Downloads\laptop_online_review (1).csv')
df = pd.read_csv(input_path)

# Ensure review column exists
if 'Review' not in df.columns:
    raise ValueError('Kolom Review tidak ditemukan')

# Fill missing review with empty string
reviews = df['Review'].fillna('').astype(str)

# Initialize tools
factory = StemmerFactory()
stemmer = factory.create_stemmer()
lemmatizer = WordNetLemmatizer()

# Stopwords lists
try:
    stop_words_id = set(stopwords.words('indonesian'))
except Exception:
    stop_words_id = {
        'yang','dan','di','ke','dari','adalah','ini','itu','untuk','dengan','sudah','pada','sebagai',
        'akan','agar','atau','karena','sangat','saya','aku','kamu','dia','mereka','kami','tersebut','ada',
        'tidak','baik','juga','lebih','bisa','oleh','dalam','kepada','saja','satu','dua','tiga','empat',
        'lima','enam','tujuh','delapan','sembilan','sepuluh','ini','itu','sini','situ','disini','disitu'
    }

try:
    stop_words_en = set(stopwords.words('english'))
except Exception:
    stop_words_en = {
        'i','me','my','myself','we','our','ours','ourselves','you','your','yours','yourself','yourselves',
        'he','him','his','himself','she','her','hers','herself','it','its','itself','they','them','their',
        'theirs','themselves','what','which','who','whom','this','that','these','those','am','is','are','was',
        'were','be','been','being','have','has','had','having','do','does','did','doing','a','an','the','and',
        'but','if','or','because','as','until','while','of','at','by','for','with','about','against','between',
        'into','through','during','before','after','above','below','to','from','up','down','in','out','on','off',
        'over','under','again','further','then','once','here','there','when','where','why','how','all','any',
        'both','each','few','more','most','other','some','such','no','nor','not','only','own','same','so','than',
        'too','very','s','t','can','will','just','don','should','now','good','great'
    }

combined_stopwords = stop_words_id | stop_words_en

# Patterns for emoji / URLs / HTML / punctuation / numbers / special chars
url_pattern = re.compile(r'https?://\S+|www\.\S+', re.IGNORECASE)
emoji_pattern = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
html_tag_pattern = re.compile(r'<[^>]+>')
non_alnum_pattern = re.compile(r'[^a-zA-Z0-9\s]')
number_pattern = re.compile(r'\d+')


def preprocess_text(text: str) -> str:
    if pd.isna(text):
        return ''

    text = str(text)

    # lowercase
    text = text.lower()

    # remove HTML
    text = html.unescape(text)
    text = BeautifulSoup(text, 'html.parser').get_text()
    text = html_tag_pattern.sub(' ', text)

    # remove URL
    text = url_pattern.sub(' ', text)

    # remove emoji
    text = emoji_pattern.sub(' ', text)

    # remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # remove numbers
    text = number_pattern.sub(' ', text)

    # remove multiple spaces / special chars
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    # tokenization
    tokens = re.findall(r'[a-z]+', text)
    # stopword removal (Indonesia + Inggris)
    tokens = [token for token in tokens if token not in combined_stopwords]

    # stemming Bahasa Indonesia using Sastrawi
    tokens = [stemmer.stem(token) for token in tokens]

    # lemmatization Bahasa Inggris
    tokens = [lemmatizer.lemmatize(token) for token in tokens]

    # join back
    clean_text = ' '.join(tokens)
    return clean_text

# Apply preprocessing
clean_reviews = reviews.apply(preprocess_text)

df['clean_review'] = clean_reviews

# Save output
output_path = Path(r'C:\Users\Acer\Downloads\laptop_online_review_preprocessed.csv')
df.to_csv(output_path, index=False)

print('Preprocessing selesai')
print(df[['Review', 'clean_review']].head(10).to_string(index=False))
print('Output saved to', output_path)
