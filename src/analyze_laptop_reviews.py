import csv
import os
import math
import re
from collections import Counter

path = r'c:\Users\Acer\Downloads\laptop_online_review (1).csv'

with open(path, 'rb') as f:
    rows = list(csv.reader(f))

header = rows[0]
records = rows[1:]

columns = []
for i, name in enumerate(header):
    if name == '':
        columns.append('Unnamed: %d' % i)
    else:
        columns.append(name)

processed = []
for row in records:
    item = {}
    for i, col in enumerate(columns):
        if i < len(row):
            item[col] = row[i].strip()
        else:
            item[col] = ''
    processed.append(item)

print('rows', len(processed))
print('columns', len(columns))
print('column_names', columns)

# Data types
print('data_types')
for col in columns:
    non_blank = [item[col] for item in processed if item[col] != '']
    if not non_blank:
        dtype = 'empty'
    else:
        numeric = True
        for value in non_blank:
            try:
                int(value)
            except Exception:
                numeric = False
                break
        if numeric:
            dtype = 'int'
        else:
            dtype = 'string'
    print(col, dtype)

# Missing values
print('missing_values')
for col in columns:
    missing = sum(1 for item in processed if item[col] == '')
    print(col, missing)

# Duplicates by full row
seen = {}
dup_count = 0
for item in processed:
    key = tuple(item[col] for col in columns)
    if key in seen:
        dup_count += 1
    else:
        seen[key] = 1
print('duplicate_rows', dup_count)

# Duplicate reviews
review_counts = Counter(item['Review'] for item in processed if item.get('Review', '') != '')
dup_reviews = sum(count - 1 for count in review_counts.values() if count > 1)
print('duplicate_reviews', dup_reviews)

# Example rows
print('sample_rows')
for i in range(min(5, len(processed))):
    print(processed[i])

# Rating stats
ratings = []
for item in processed:
    try:
        ratings.append(int(item['Rating']))
    except Exception:
        pass

if ratings:
    ratings_sorted = sorted(ratings)
    n = len(ratings_sorted)
    mean = sum(ratings_sorted) / float(n)
    if n % 2 == 1:
        median = ratings_sorted[n // 2]
    else:
        median = (ratings_sorted[n // 2 - 1] + ratings_sorted[n // 2]) / 2.0
    variance = sum((x - mean) ** 2 for x in ratings_sorted) / float(n)
    std = math.sqrt(variance)
    print('rating_stats', {'count': n, 'mean': mean, 'median': median, 'min': min(ratings_sorted), 'max': max(ratings_sorted), 'std': std})

# Review length stats
lengths = []
word_counts = []
for item in processed:
    review = item.get('Review', '')
    lengths.append(len(review))
    words = re.findall(r'\w+', review)
    word_counts.append(len(words))

if lengths:
    lengths_sorted = sorted(lengths)
    wc_sorted = sorted(word_counts)
    def summarize(values):
        n = len(values)
        mean = sum(values) / float(n)
        if n % 2 == 1:
            median = values[n // 2]
        else:
            median = (values[n // 2 - 1] + values[n // 2]) / 2.0
        variance = sum((x - mean) ** 2 for x in values) / float(n)
        std = math.sqrt(variance)
        return {'count': n, 'mean': mean, 'median': median, 'min': min(values), 'max': max(values), 'std': std}
    print('review_length_stats', summarize(lengths))
    print('review_word_count_stats', summarize(word_counts))

# Blank review count
blank_reviews = sum(1 for item in processed if item.get('Review', '').strip() == '')
print('blank_reviews', blank_reviews)

# Rating distribution
rating_counter = Counter(ratings)
print('rating_distribution', sorted(rating_counter.items()))

# Top products
product_counter = Counter(item['Product_name'] for item in processed)
print('top_products')
for product, count in product_counter.most_common(10):
    print(count, product)
