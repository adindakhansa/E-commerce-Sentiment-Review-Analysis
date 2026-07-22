import re
import pandas as pd
from pathlib import Path

input_path = Path(r'C:\Users\Acer\Downloads\laptop_online_review_preprocessed.csv')
output_path = Path(r'C:\Users\Acer\Downloads\laptop_reviews_sentiment.csv')

if not input_path.exists():
    raise FileNotFoundError(f'Input file not found: {input_path}')

# Load data
df = pd.read_csv(input_path)
if 'clean_review' not in df.columns:
    if 'Review' in df.columns:
        df['clean_review'] = df['Review'].fillna('').astype(str)
    else:
        raise ValueError('clean_review or Review column not found')

subset = df[['Review', 'clean_review', 'Rating']].copy()
subset['Review'] = subset['Review'].fillna('').astype(str)
subset['clean_review'] = subset['clean_review'].fillna('').astype(str)
subset['Rating'] = pd.to_numeric(subset['Rating'], errors='coerce')

# Text-based sentiment lexicon
positive_words = {
    'good','great','best','excellent','awesome','amazing','love','happy','nice','fast','smooth','satisfied',
    'value','worth','recommend','perfect','solid','reliable','classy','sleek','premium','super','impressive',
    'cool','beautiful','easy','helpful','fantastic','improve','fun','bright','clear','strong','durable'
}
negative_words = {
    'bad','poor','worst','terrible','slow','issue','issues','problem','problems','disappoint','disappointed',
    'hate','awful','weak','low','cheap','fragile','broken','defect','defective','overheat','overheating',
    'boring','lag','laggy','heavy','noisy','annoying','pain','expensive','hard','not','poorly','faulty','late',
    'battery','backup','drain','draining','heat','warm','hot'
}
negators = {'not','no','never','hardly','barely','without','cannot','cant','dont','doesnt','isnt','wasnt','wont'}
intensifiers = {'very','really','so','too','much','super','extremely','highly'}


def classify_review(review_text, cleaned_text):
    text = (cleaned_text or review_text).strip()
    if not text:
        return {'sentiment': 'Neutral', 'confidence': 0.0, 'reason': 'Empty review'}

    tokens = re.findall(r'[a-z]+', text.lower())
    score = 0
    matched_terms = []
    negated = False

    for idx, token in enumerate(tokens):
        if token in negators:
            negated = True
            continue
        if token in intensifiers:
            continue

        if token in positive_words:
            weight = 2 if token in {'good','great','best','excellent','awesome','amazing','love','happy'} else 1
            if negated:
                score -= weight
                matched_terms.append(f'not {token}')
            else:
                score += weight
                matched_terms.append(token)
            negated = False
        elif token in negative_words:
            weight = 2 if token in {'bad','poor','worst','terrible','issue','issues','problem','problems','disappoint','disappointed','awful','faulty','weak'} else 1
            if negated:
                score += weight
                matched_terms.append(f'not {token}')
            else:
                score -= weight
                matched_terms.append(token)
            negated = False
        else:
            negated = False

    if score > 2:
        sentiment = 'Positive'
    elif score < -2:
        sentiment = 'Negative'
    else:
        sentiment = 'Neutral'

    # Confidence based on strength of signal
    confidence = min(0.99, max(0.1, abs(score) / 8.0))
    if sentiment == 'Neutral':
        confidence = max(0.2, min(0.8, confidence))

    reason_terms = [term for term in matched_terms if term not in {'not', ''}]
    if reason_terms:
        reason = ' '.join(reason_terms[:3])
        reason = re.sub(r'\s+', ' ', reason)[:80]
    else:
        reason = 'review text lacks clear sentiment cues'

    return {'sentiment': sentiment, 'confidence': round(confidence, 2), 'reason': reason}


results = []
for _, row in subset.iterrows():
    results.append(classify_review(row['Review'], row['clean_review']))

subset['sentiment'] = [r['sentiment'] for r in results]
subset['confidence'] = [r['confidence'] for r in results]
subset['reason'] = [r['reason'] for r in results]

subset.to_csv(output_path, index=False)
print(f'Completed. Output saved to {output_path}')
print(subset[['sentiment', 'confidence', 'reason']].head(10).to_string(index=False))
