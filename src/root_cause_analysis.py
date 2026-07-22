import re
import pandas as pd
from collections import Counter
from pathlib import Path

input_path = Path(r'C:\Users\Acer\Downloads\laptop_reviews_sentiment_complaints.csv')
output_path = Path(r'C:\Users\Acer\Downloads\root_cause_analysis.csv')

if not input_path.exists():
    raise FileNotFoundError(f'Input not found: {input_path}')

df = pd.read_csv(input_path)

# Focus on Neutral and Negative reviews only
neutral_negative = df[df['sentiment'].isin(['Neutral', 'Negative'])].copy()

# Root cause keywords grouped by theme
root_cause_map = {
    'Battery life / power backup': ['battery', 'backup', 'drain', 'charging', 'power'],
    'Performance / speed issues': ['slow', 'performance', 'lag', 'speed', 'processor', 'heavy', 'laggy'],
    'Heating / thermal issues': ['heat', 'hot', 'overheat', 'warm', 'thermal'],
    'Display / audio / hardware quality': ['display', 'screen', 'sound', 'speaker', 'camera', 'keyboard', 'touchpad', 'webcam'],
    'Price / value concerns': ['price', 'expensive', 'cost', 'budget', 'worth', 'value', 'cheap'],
    'Delivery / shipping delay': ['delivery', 'shipping', 'arrive', 'arrived', 'late', 'delay', 'courier'],
    'Packaging / handling damage': ['package', 'packaging', 'box', 'damage', 'damaged', 'wrapping', 'protect'],
    'Software / application problems': ['app', 'software', 'application', 'system', 'driver', 'update', 'bug', 'glitch', 'os'],
    'Customer support / service issues': ['service', 'support', 'care', 'response', 'assist', 'contact', 'agent'],
    'Warranty / refund / returns': ['warranty', 'refund', 'return', 'replacement', 'repair', 'money back'],
    'Wrong / missing items': ['wrong', 'missing', 'not included', 'different item', 'missing item', 'no charger', 'adapter'],
    'Other complaints': []
}


def assign_root_cause(text):
    text = str(text).lower()
    if not text.strip():
        return 'Other complaints'

    scores = Counter()
    for cause, keywords in root_cause_map.items():
        if not keywords:
            continue
        for kw in keywords:
            if kw in text:
                scores[cause] += 1

    if not scores:
        return 'Other complaints'

    best_cause, best_count = scores.most_common(1)[0]
    if best_count == 0:
        return 'Other complaints'
    return best_cause

neutral_negative['root_cause'] = neutral_negative['Review'].fillna('').astype(str).apply(assign_root_cause)

# Count frequencies
cause_counts = Counter(neutral_negative['root_cause'])
summary_df = pd.DataFrame(cause_counts.items(), columns=['root_cause', 'count']).sort_values('count', ascending=False)
summary_df.to_csv(output_path, index=False)

print('Root cause analysis completed')
print(summary_df.to_string(index=False))
