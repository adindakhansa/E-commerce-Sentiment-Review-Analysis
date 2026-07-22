# EDA Laporan Review Laptop

## Ringkasan
- Jumlah review: 1001
- Jumlah review dengan rating: 1001
- Review kosong: 0
- Review dengan emoji: 153
- Review dengan URL: 0
- Review duplikat: 328
- Panjang review terpanjang: 500 karakter
- Panjang review terpendek: 2 karakter
- Rata-rata panjang review: 200.91 karakter

## Distribusi Rating

- Rating 1: 57
- Rating 2: 8
- Rating 3: 58
- Rating 4: 238
- Rating 5: 640

## Review Terpanjang

Performance is good as I expect in this price segment they giving intel i5 10gen with 4gb nvidia 1650  there are no issue with normal use like surfing  web and it can handle some heavy application like matlab etc it's good for coding etc. If you are a heavy gamer this will not satisfy you but it suits for entry level and lite gamers. Worst battery back up it stands for 2 hours in normal usage and in heavy usage it will stands max 1 hours. But it's a value for money laptop and in this price se...

## Review Terpendek

Ok

## Top Unigram

- is: 1514
- and: 994
- good: 866
- the: 821
- this: 765
- it: 750
- for: 731
- in: 475
- very: 471
- to: 467

## Top Bigram

- ('is', 'good'): 184
- ('very', 'good'): 177
- ('is', 'very'): 156
- ('in', 'this'): 150
- ('quality', 'is'): 149
- ('this', 'price'): 145
- ('it', 'is'): 136
- ('it', 's'): 133
- ('for', 'money'): 113
- ('value', 'for'): 106

## Top Trigram

- ('value', 'for', 'money'): 100
- ('in', 'this', 'price'): 83
- ('this', 'price', 'range'): 71
- ('is', 'very', 'good'): 69
- ('go', 'for', 'it'): 49
- ('at', 'this', 'price'): 45
- ('thank', 'you', 'flipkart'): 39
- ('if', 'you', 'are'): 38
- ('sound', 'quality', 'is'): 38
- ('quality', 'is', 'good'): 35

## Visualisasi

- ![rating_distribution.png](rating_distribution.png)
- ![review_length_distribution.png](review_length_distribution.png)
- ![review_length_by_rating.png](review_length_by_rating.png)
- ![top_unigram.png](top_unigram.png)
- ![top_bigram.png](top_bigram.png)
- ![top_trigram.png](top_trigram.png)

## Kode Python

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.tokenize import word_tokenize
from nltk.util import ngrams
from nltk import FreqDist

df = pd.read_csv('laptop_online_review (1).csv')
df['Review'] = df['Review'].fillna('').astype(str)
df['review_length'] = df['Review'].str.len()
# ... (analisis lanjutan sesuai skrip ini)
```