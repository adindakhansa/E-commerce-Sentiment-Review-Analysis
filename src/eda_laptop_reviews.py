import os
import re
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
from nltk import FreqDist
from nltk.tokenize import word_tokenize
from nltk.util import ngrams

warnings.filterwarnings('ignore')

nltk.download('punkt', quiet=True)

input_path = Path(r'C:\Users\Acer\Downloads\laptop_online_review (1).csv')
out_dir = Path(r'C:\Users\Acer\Downloads\output')
out_dir.mkdir(parents=True, exist_ok=True)

# Load data
try:
    df = pd.read_csv(input_path)
except UnicodeDecodeError:
    df = pd.read_csv(input_path, encoding='utf-8-sig')

# Basic cleaning
if 'Review' in df.columns:
    df['Review'] = df['Review'].fillna('').astype(str)
else:
    df['Review'] = ''

if 'Rating' in df.columns:
    df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')

# Derive columns
# Review length in characters
if 'review_length' not in df.columns:
    df['review_length'] = df['Review'].str.len()

# Missing / blank / emoji / URL indicators
emoji_pattern = re.compile(r'[\U0001F300-\U0001FAFF\u2600-\u27BF]')
df['has_emoji'] = df['Review'].apply(lambda x: bool(emoji_pattern.search(x)))
df['has_url'] = df['Review'].str.contains(r'http\S+|www\.\S+', na=False, regex=True)
df['is_blank'] = df['Review'].str.strip() == ''

# Clean text for tokenization

def clean_text(text: str) -> str:
    text = re.sub(r'http\S+|www\.\S+', ' URL ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    return text


def tokenize(text: str):
    cleaned = clean_text(text)
    return word_tokenize(cleaned) if cleaned else []

# Tokenize and collect n-grams
reviews_tokens = [tokenize(review) for review in df['Review']]
all_tokens = [token for tokens in reviews_tokens for token in tokens if len(token) > 1]
unigrams = [token for tokens in reviews_tokens for token in tokens if len(token) > 1]
bigrams = [gram for tokens in reviews_tokens for gram in ngrams(tokens, 2)]
trigrams = [gram for tokens in reviews_tokens for gram in ngrams(tokens, 3)]

fd_unigram = FreqDist(unigrams)
fd_bigram = FreqDist(bigrams)
fd_trigram = FreqDist(trigrams)

word_freq = pd.DataFrame(fd_unigram.items(), columns=['word', 'count']).sort_values('count', ascending=False)

# Save CSVs
word_freq.head(50).to_csv(out_dir / 'word_frequency.csv', index=False)
pd.DataFrame([(str(k), v) for k, v in fd_bigram.most_common(20)], columns=['term', 'count']).to_csv(out_dir / 'top_bigrams.csv', index=False)
pd.DataFrame([(str(k), v) for k, v in fd_trigram.most_common(20)], columns=['term', 'count']).to_csv(out_dir / 'top_trigrams.csv', index=False)

# Style
plt.style.use('seaborn-v0_8')
sns.set_theme(style='whitegrid')

# 1. Rating distribution
fig, ax = plt.subplots(figsize=(8, 5))
order = sorted(df['Rating'].dropna().astype(int).unique())
sns.countplot(data=df, x='Rating', order=order, palette='viridis', ax=ax)
ax.set_title('Distribusi Rating')
ax.set_xlabel('Rating')
ax.set_ylabel('Jumlah Review')
for container in ax.containers:
    ax.bar_label(container, fmt='%d', padding=3)
fig.tight_layout()
fig.savefig(out_dir / 'rating_distribution.png', dpi=300)
plt.close(fig)

# 2. Review length distribution
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(df['review_length'], bins=30, kde=True, color='steelblue', ax=ax)
ax.set_title('Distribusi Panjang Review')
ax.set_xlabel('Jumlah Karakter')
ax.set_ylabel('Frekuensi')
fig.tight_layout()
fig.savefig(out_dir / 'review_length_distribution.png', dpi=300)
plt.close(fig)

# 3. Review length by rating
fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=df, x='Rating', y='review_length', palette='viridis', ax=ax)
ax.set_title('Panjang Review per Rating')
ax.set_xlabel('Rating')
ax.set_ylabel('Panjang Review (karakter)')
fig.tight_layout()
fig.savefig(out_dir / 'review_length_by_rating.png', dpi=300)
plt.close(fig)

# 4. Top unigrams
fig, ax = plt.subplots(figsize=(12, 6))
top_unigrams = word_freq.head(20)
sns.barplot(data=top_unigrams, x='count', y='word', palette='viridis', ax=ax)
ax.set_title('Top Unigram')
ax.set_xlabel('Jumlah Kemunculan')
ax.set_ylabel('Kata')
fig.tight_layout()
fig.savefig(out_dir / 'top_unigram.png', dpi=300)
plt.close(fig)

# 5. Top bigrams
fig, ax = plt.subplots(figsize=(12, 6))
terms_bigram = pd.DataFrame([(str(k), v) for k, v in fd_bigram.most_common(20)], columns=['term', 'count'])
sns.barplot(data=terms_bigram, x='count', y='term', palette='mako', ax=ax)
ax.set_title('Top Bigram')
ax.set_xlabel('Jumlah Kemunculan')
ax.set_ylabel('Bigram')
fig.tight_layout()
fig.savefig(out_dir / 'top_bigram.png', dpi=300)
plt.close(fig)

# 6. Top trigrams
fig, ax = plt.subplots(figsize=(12, 6))
terms_trigram = pd.DataFrame([(str(k), v) for k, v in fd_trigram.most_common(20)], columns=['term', 'count'])
sns.barplot(data=terms_trigram, x='count', y='term', palette='rocket', ax=ax)
ax.set_title('Top Trigram')
ax.set_xlabel('Jumlah Kemunculan')
ax.set_ylabel('Trigram')
fig.tight_layout()
fig.savefig(out_dir / 'top_trigram.png', dpi=300)
plt.close(fig)

# Summary metrics
review_terpanjang = df.loc[df['review_length'].idxmax(), 'Review'] if not df.empty else ''
review_terpendek = df.loc[df['review_length'].idxmin(), 'Review'] if not df.empty else ''
summary = {
    'jumlah_review': int(len(df)),
    'jumlah_rating': int(df['Rating'].notna().sum()),
    'distribusi_rating': dict(Counter(df['Rating'].dropna().astype(int).astype(str))),
    'panjang_review_min': int(df['review_length'].min()),
    'panjang_review_max': int(df['review_length'].max()),
    'panjang_review_rata_rata': round(float(df['review_length'].mean()), 2),
    'review_terpanjang': review_terpanjang,
    'review_terpendek': review_terpendek,
    'jumlah_review_kosong': int(df['is_blank'].sum()),
    'jumlah_review_dengan_emoji': int(df['has_emoji'].sum()),
    'jumlah_review_dengan_url': int(df['has_url'].sum()),
    'review_duplikat': int(df.duplicated(subset=['Review']).sum()),
}

# Save markdown report
report_lines = []
report_lines.append('# EDA Laporan Review Laptop')
report_lines.append('')
report_lines.append('## Ringkasan')
report_lines.append(f'- Jumlah review: {summary["jumlah_review"]}')
report_lines.append(f'- Jumlah review dengan rating: {summary["jumlah_rating"]}')
report_lines.append(f'- Review kosong: {summary["jumlah_review_kosong"]}')
report_lines.append(f'- Review dengan emoji: {summary["jumlah_review_dengan_emoji"]}')
report_lines.append(f'- Review dengan URL: {summary["jumlah_review_dengan_url"]}')
report_lines.append(f'- Review duplikat: {summary["review_duplikat"]}')
report_lines.append(f'- Panjang review terpanjang: {summary["panjang_review_max"]} karakter')
report_lines.append(f'- Panjang review terpendek: {summary["panjang_review_min"]} karakter')
report_lines.append(f'- Rata-rata panjang review: {summary["panjang_review_rata_rata"]} karakter')
report_lines.append('')
report_lines.append('## Distribusi Rating')
report_lines.append('')
for rating, count in sorted(summary['distribusi_rating'].items()):
    report_lines.append(f'- Rating {rating}: {count}')
report_lines.append('')
report_lines.append('## Review Terpanjang')
report_lines.append('')
report_lines.append(review_terpanjang)
report_lines.append('')
report_lines.append('## Review Terpendek')
report_lines.append('')
report_lines.append(review_terpendek)
report_lines.append('')
report_lines.append('## Top Unigram')
report_lines.append('')
for _, row in word_freq.head(10).iterrows():
    report_lines.append(f'- {row["word"]}: {row["count"]}')
report_lines.append('')
report_lines.append('## Top Bigram')
report_lines.append('')
for _, row in pd.DataFrame([(str(k), v) for k, v in fd_bigram.most_common(10)], columns=['term', 'count']).iterrows():
    report_lines.append(f'- {row["term"]}: {row["count"]}')
report_lines.append('')
report_lines.append('## Top Trigram')
report_lines.append('')
for _, row in pd.DataFrame([(str(k), v) for k, v in fd_trigram.most_common(10)], columns=['term', 'count']).iterrows():
    report_lines.append(f'- {row["term"]}: {row["count"]}')
report_lines.append('')
report_lines.append('## Visualisasi')
report_lines.append('')
for filename in [
    'rating_distribution.png',
    'review_length_distribution.png',
    'review_length_by_rating.png',
    'top_unigram.png',
    'top_bigram.png',
    'top_trigram.png'
]:
    report_lines.append(f'- ![{filename}]({filename})')
report_lines.append('')
report_lines.append('## Kode Python')
report_lines.append('')
report_lines.append('```python')
report_lines.append('import pandas as pd')
report_lines.append('import matplotlib.pyplot as plt')
report_lines.append('import seaborn as sns')
report_lines.append('from nltk.tokenize import word_tokenize')
report_lines.append('from nltk.util import ngrams')
report_lines.append('from nltk import FreqDist')
report_lines.append('')
report_lines.append("df = pd.read_csv('laptop_online_review (1).csv')")
report_lines.append("df['Review'] = df['Review'].fillna('').astype(str)")
report_lines.append("df['review_length'] = df['Review'].str.len()")
report_lines.append("# ... (analisis lanjutan sesuai skrip ini)")
report_lines.append('```')

(out_dir / 'eda_report.md').write_text('\n'.join(report_lines), encoding='utf-8')

print('EDA completed.')
print(summary)
