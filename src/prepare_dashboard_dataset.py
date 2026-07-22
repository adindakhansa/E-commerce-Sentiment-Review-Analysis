import pandas as pd
from pathlib import Path

input_path = Path(r'C:\Users\Acer\Downloads\laptop_reviews_sentiment_complaints.csv')
output_path = Path(r'C:\Users\Acer\Downloads\final_dashboard_dataset.csv')

if not input_path.exists():
    raise FileNotFoundError(f'Input not found: {input_path}')

df = pd.read_csv(input_path)

# Ensure required source columns exist
if 'Review' not in df.columns:
    raise ValueError('Review column not found')

# Base columns
result = df.copy()
result['Review'] = result['Review'].fillna('').astype(str)
result['clean_review'] = result['clean_review'].fillna('').astype(str) if 'clean_review' in result.columns else result['Review']
result['sentiment'] = result['sentiment'].fillna('Neutral') if 'sentiment' in result.columns else 'Neutral'
result['confidence'] = pd.to_numeric(result['confidence'], errors='coerce').fillna(0.0)
result['complaint_category'] = result['complaint_category'].fillna('Others') if 'complaint_category' in result.columns else 'Others'

# Topic assignment using simple keyword rules
# Keep topic in a consistent dashboard-ready format

def assign_topic(text):
    t = str(text).lower()
    if not t.strip():
        return 'Other'
    if any(k in t for k in ['battery', 'backup', 'charge', 'charging', 'power', 'drain']):
        return 'Battery & Power Backup'
    if any(k in t for k in ['slow', 'speed', 'performance', 'lag', 'processor']):
        return 'Performance & Speed'
    if any(k in t for k in ['display', 'screen', 'sound', 'speaker', 'camera', 'webcam', 'keyboard', 'touchpad']):
        return 'Display & Audio Quality'
    if any(k in t for k in ['heat', 'hot', 'overheat', 'warm', 'thermal']):
        return 'Heating & Thermals'
    if any(k in t for k in ['price', 'expensive', 'cost', 'budget', 'worth', 'value', 'cheap']):
        return 'Price & Value'
    if any(k in t for k in ['delivery', 'shipping', 'arrive', 'arrived', 'late', 'delay', 'courier']):
        return 'Delivery & Shipping'
    if any(k in t for k in ['app', 'software', 'application', 'system', 'driver', 'update', 'bug', 'glitch', 'os']):
        return 'Software & Application'
    if any(k in t for k in ['package', 'packaging', 'box', 'damage', 'damaged', 'wrapping', 'protect']):
        return 'Packaging & Handling'
    if any(k in t for k in ['service', 'support', 'warranty', 'repair', 'replacement', 'refund', 'return', 'care', 'agent']):
        return 'Customer Support & Warranty'
    if any(k in t for k in ['wrong', 'missing', 'different', 'adapter', 'charger']):
        return 'Product Fit & Item Accuracy'
    if any(k in t for k in ['promo', 'promotion', 'discount', 'offer', 'coupon', 'voucher', 'sale']):
        return 'Promotion & Offers'
    if any(k in t for k in ['good', 'great', 'nice', 'best', 'awesome', 'amazing', 'love', 'happy', 'excellent']):
        return 'General Satisfaction'
    return 'Other'

result['topic'] = result['clean_review'].apply(assign_topic)

# Review length
result['review_length'] = result['Review'].str.len()

# Risk level based on sentiment and complaint category

def assign_risk_level(sentiment, confidence, complaint_category):
    s = str(sentiment).strip().lower()
    if s == 'negative':
        return 'High'
    if s == 'neutral':
        if str(complaint_category).strip().lower() in {'product quality', 'shipping', 'packaging', 'customer service', 'refund', 'payment', 'warranty'}:
            return 'Medium'
        return 'Low'
    if s == 'positive':
        return 'Low'
    return 'Medium'

result['risk_level'] = result.apply(lambda r: assign_risk_level(r['sentiment'], r['confidence'], r['complaint_category']), axis=1)

# Urgency from risk level and complaint category

def assign_urgency(sentiment, complaint_category):
    s = str(sentiment).strip().lower()
    c = str(complaint_category).strip().lower()
    if s == 'negative' or c in {'product quality', 'shipping', 'customer service', 'refund', 'warranty', 'payment'}:
        return 'High'
    if s == 'neutral' or c in {'price', 'application', 'packaging', 'missing item', 'wrong item'}:
        return 'Medium'
    return 'Low'

result['urgency'] = result.apply(lambda r: assign_urgency(r['sentiment'], r['complaint_category']), axis=1)

# Customer satisfaction score from sentiment and confidence

def assign_css(sentiment, confidence):
    s = str(sentiment).strip().lower()
    if s == 'positive':
        return round(80 + min(20, confidence * 20), 1)
    if s == 'negative':
        return round(20 + max(0, (1 - confidence) * 20), 1)
    return round(50 + (0.5 - confidence) * 20, 1)

result['customer_satisfaction_score'] = result.apply(lambda r: assign_css(r['sentiment'], r['confidence']), axis=1)

# Keep dashboard-friendly columns
keep_cols = [
    'Review', 'clean_review', 'Rating', 'sentiment', 'confidence', 'complaint_category', 'topic',
    'review_length', 'risk_level', 'urgency', 'customer_satisfaction_score'
]
# Add any original columns that are useful
for col in ['Product_name', 'Unnamed: 0']:
    if col in df.columns:
        result[col] = df[col]
        keep_cols.append(col)

result = result[keep_cols]
result.to_csv(output_path, index=False)

print(f'Final dashboard dataset saved to {output_path}')
print(result.head(5).to_string(index=False))
