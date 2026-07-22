import re
import pandas as pd
from collections import Counter
from pathlib import Path

input_path = Path(r'C:\Users\Acer\Downloads\laptop_reviews_sentiment_complaints.csv')
output_path = Path(r'C:\Users\Acer\Downloads\topic_extraction.csv')

if not input_path.exists():
    raise FileNotFoundError(f'Input not found: {input_path}')

df = pd.read_csv(input_path)

# Use reviews from all rows, prioritizing cleaned text when available
text_col = 'clean_review' if 'clean_review' in df.columns else 'Review'
reviews = df[text_col].fillna('').astype(str)

# Define topic keywords and labels
topic_keywords = {
    'Battery & Power Backup': ['battery', 'backup', 'charge', 'charging', 'power', 'drain'],
    'Performance & Speed': ['slow', 'speed', 'performance', 'lag', 'processor', 'fast', 'smooth'],
    'Display & Audio Quality': ['display', 'screen', 'sound', 'speaker', 'camera', 'webcam', 'keyboard', 'touchpad'],
    'Heating & Thermals': ['heat', 'hot', 'overheat', 'warm', 'thermal'],
    'Price & Value': ['price', 'expensive', 'cost', 'budget', 'worth', 'value', 'cheap'],
    'Delivery & Shipping': ['delivery', 'shipping', 'arrive', 'arrived', 'late', 'delay', 'courier'],
    'Software & Application': ['app', 'software', 'application', 'system', 'driver', 'update', 'bug', 'glitch', 'os'],
    'Packaging & Handling': ['package', 'packaging', 'box', 'damage', 'damaged', 'wrapping', 'protect'],
    'Customer Support & Warranty': ['service', 'support', 'warranty', 'repair', 'replacement', 'refund', 'return', 'care', 'agent'],
    'Product Fit & Item Accuracy': ['wrong', 'missing', 'different', 'not included', 'adapter', 'charger'],
    'Promotion & Offers': ['promo', 'promotion', 'discount', 'offer', 'coupon', 'voucher', 'sale'],
    'General Satisfaction': ['good', 'great', 'nice', 'best', 'awesome', 'amazing', 'love', 'happy', 'excellent']
}


def assign_topic(text):
    text = str(text).lower()
    if not text.strip():
        return 'Other'

    scores = Counter()
    for topic, keywords in topic_keywords.items():
        for kw in keywords:
            if kw in text:
                scores[topic] += 1

    if not scores:
        return 'Other'

    best_topic, best_count = scores.most_common(1)[0]
    if best_count == 0:
        return 'Other'
    return best_topic

# Assign topics
all_topics = reviews.apply(assign_topic)

# Count topics
counts = Counter(all_topics)
summary = pd.DataFrame(counts.items(), columns=['topic_name', 'frequency']).sort_values('frequency', ascending=False)

# Add example reviews and business insights
insights = {
    'Battery & Power Backup': 'Perlu perbaikan komunikasi daya tahan baterai dan kualitas power adapter agar ekspektasi pengguna lebih sesuai.',
    'Performance & Speed': 'Fokus pada optimasi performa, terutama untuk beban kerja ringan hingga menengah.',
    'Display & Audio Quality': 'Perlu evaluasi kualitas layar, speaker, dan komponen input/output yang paling sering disebut pelanggan.',
    'Heating & Thermals': 'Tinjau desain pendinginan untuk mengurangi keluhan panas saat penggunaan lama.',
    'Price & Value': 'Pertimbangkan penyesuaian harga atau value proposition agar terasa lebih seimbang dengan kualitas.',
    'Delivery & Shipping': 'Perbaiki logistik dan estimasi pengiriman untuk mengurangi ketidakpuasan karena keterlambatan.',
    'Software & Application': 'Perkuat kualitas software, update, dan stabilitas aplikasi agar pengalaman pengguna lebih lancar.',
    'Packaging & Handling': 'Tingkatkan perlindungan kemasan untuk mengurangi kerusakan saat pengiriman.',
    'Customer Support & Warranty': 'Perkuat layanan purna jual, garansi, dan penanganan retur agar pelanggan merasa didukung.',
    'Product Fit & Item Accuracy': 'Pastikan akurasi produk yang dikirim sesuai pesanan dan kelengkapan aksesori.',
    'Promotion & Offers': 'Optimalkan promosi agar penawaran lebih relevan dan mudah dipahami pelanggan.',
    'General Satisfaction': 'Pertahankan aspek yang sudah dinilai baik, seperti performa, desain, atau nilai yang dirasakan.'
}

# Use first matching example review per topic
result_rows = []
for topic in summary['topic_name']:
    if topic == 'Other':
        continue
    idx = reviews[all_topics == topic].index[0]
    example_review = df.loc[idx, 'Review'] if 'Review' in df.columns else df.loc[idx, text_col]
    result_rows.append({
        'topic_name': topic,
        'frequency': int(summary.loc[summary['topic_name'] == topic, 'frequency'].iloc[0]),
        'example_review': example_review,
        'business_insight': insights.get(topic, 'Perlu pemantauan lebih lanjut terhadap tema ini.')
    })

result_df = pd.DataFrame(result_rows).head(10)
result_df.to_csv(output_path, index=False)

print(result_df.to_string(index=False))
