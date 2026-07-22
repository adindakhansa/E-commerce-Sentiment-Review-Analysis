import re
import pandas as pd
from pathlib import Path

input_path = Path(r'C:\Users\Acer\Downloads\laptop_reviews_sentiment.csv')
output_path = Path(r'C:\Users\Acer\Downloads\laptop_reviews_sentiment_complaints.csv')

if not input_path.exists():
    raise FileNotFoundError(f'Input not found: {input_path}')

df = pd.read_csv(input_path)

# Only classify Neutral or Negative reviews
mask = df['sentiment'].isin(['Neutral', 'Negative'])
subset = df.loc[mask].copy()

# Category mapping rules
category_rules = {
    'Product Quality': [
        'battery','performance','slow','lag','heating','hot','issue','issues','problem','problems',
        'quality','defect','defective','faulty','weak','bad','poor','worst','broken','damage','damaged',
        'sound','display','screen','camera','speaker','keyboard','touchpad','build','material','stuck'
    ],
    'Shipping': [
        'delay','delayed','shipping','delivery','arrive','arrived','late','received','shipment','courier','transport'
    ],
    'Packaging': [
        'package','packaging','box','damaged box','broken box','plastic','wrapping','bubble','protect'
    ],
    'Customer Service': [
        'service','support','customer care','response','help','assist','agent','representative','contact'
    ],
    'Wrong Item': [
        'wrong item','wrong product','different item','different product','not the item','not the laptop'
    ],
    'Missing Item': [
        'missing','not included','missing item','missing accessory','missing charger','no charger','no adapter'
    ],
    'Warranty': [
        'warranty','guarantee','replacement','repair','service center','after sales'
    ],
    'Refund': [
        'refund','return','money back','reimbursement','cancel','cancellation'
    ],
    'Payment': [
        'payment','pay','charged','transaction','invoice','receipt','refund not','refund issue'
    ],
    'Price': [
        'price','expensive','cost','overpriced','cheap','budget','value for money','worth'
    ],
    'Application': [
        'app','software','application','browser','system','os','window','driver','update','bug','glitch'
    ],
    'Promotion': [
        'promo','promotion','discount','offer','coupon','voucher','sale'
    ],
    'Others': []
}

# Use the cleaned review text if available, otherwise the original review
text_col = 'clean_review' if 'clean_review' in subset.columns else 'Review'


def classify_complaint(text):
    text = str(text).lower()
    if not text.strip():
        return 'Others'

    tokens = re.findall(r'[a-z]+', text)
    # check exact phrases first
    for category in ['Wrong Item','Missing Item','Shipping','Packaging','Customer Service','Warranty','Refund','Payment','Price','Application','Promotion','Product Quality']:
        keywords = category_rules[category]
        if any(keyword in text for keyword in keywords):
            return category

    # fallback by token overlap
    scores = {category: 0 for category in category_rules}
    for category, keywords in category_rules.items():
        if category == 'Others':
            continue
        for kw in keywords:
            if kw in text:
                scores[category] += 1

    if not any(scores.values()):
        return 'Others'

    best_category = max(scores, key=scores.get)
    if scores[best_category] == 0:
        return 'Others'
    return best_category

subset['complaint_category'] = subset[text_col].apply(classify_complaint)

# Merge back to all rows
result = df.copy()
result['complaint_category'] = ''
result.loc[mask, 'complaint_category'] = subset['complaint_category'].values

result.to_csv(output_path, index=False)
print(f'Completed. Output saved to {output_path}')
print(result[mask][['Review', 'complaint_category']].head(20).to_string(index=False))
