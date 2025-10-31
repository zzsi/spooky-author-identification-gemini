import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
import re

# Ensure NLTK resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Load the training data
train_df = pd.read_csv('./data/train.csv')

# --- 1. Text Length Analysis ---
print("Performing Text Length Analysis...")
train_df['text_length_chars'] = train_df['text'].apply(len)
train_df['text_length_words'] = train_df['text'].apply(lambda x: len(x.split()))

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
sns.histplot(data=train_df, x='text_length_chars', hue='author', kde=True, palette='viridis')
plt.title('Distribution of Text Lengths (Characters) by Author')
plt.xlabel('Number of Characters')
plt.ylabel('Frequency')

plt.subplot(1, 2, 2)
sns.histplot(data=train_df, x='text_length_words', hue='author', kde=True, palette='viridis')
plt.title('Distribution of Text Lengths (Words) by Author')
plt.xlabel('Number of Words')
plt.ylabel('Frequency')

plt.tight_layout()
plt.savefig('./logs/text_length_distribution.png')
plt.close()
print("Text length distributions saved to ./logs/text_length_distribution.png")

# --- 2. Word and Character Frequency Analysis & Word Clouds ---
print("Performing Word and Character Frequency Analysis...")
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) # Remove punctuation and numbers
    return text

def generate_wordcloud(text_series, title, filename):
    long_string = ' '.join(text_series.apply(clean_text))
    wordcloud = WordCloud(width=800, height=400, background_color='white', stopwords=stop_words).generate(long_string)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title)
    plt.savefig(f'./logs/{filename}')
    plt.close()

authors = train_df['author'].unique()
for author in authors:
    author_text = train_df[train_df['author'] == author]['text']
    generate_wordcloud(author_text, f'Word Cloud for {author}', f'wordcloud_{author}.png')
    print(f"Word cloud for {author} saved to ./logs/wordcloud_{author}.png")

# Top N words by author
print("Top 10 words by author:")
for author in authors:
    author_text = train_df[train_df['author'] == author]['text'].apply(clean_text)
    words = ' '.join(author_text).split()
    words = [word for word in words if word not in stop_words and len(word) > 1]
    word_counts = Counter(words)
    print(f"--- {author} ---")
    for word, count in word_counts.most_common(10):
        print(f"{word}: {count}")
    print("\n")

# --- 3. N-gram Analysis (Example for bigrams) ---
print("Performing N-gram Analysis (Bigrams)...")
def generate_ngrams(text, n):
    tokens = [word for word in nltk.word_tokenize(clean_text(text)) if word not in stop_words and len(word) > 1]
    ngrams = list(nltk.ngrams(tokens, n))
    return [' '.join(ngram) for ngram in ngrams]

print("Top 10 bigrams by author:")
for author in authors:
    author_text = train_df[train_df['author'] == author]['text']
    all_bigrams = []
    for text in author_text:
        all_bigrams.extend(generate_ngrams(text, 2))
    bigram_counts = Counter(all_bigrams)
    print(f"--- {author} ---")
    for bigram, count in bigram_counts.most_common(10):
        print(f"{bigram}: {count}")
    print("\n")

# --- 4. Missing Values and Data Types ---
print("Checking for Missing Values and Data Types...")
print(train_df.info())
print("\nMissing values per column:")
print(train_df.isnull().sum())

# --- 5. Class Distribution ---
print("\nChecking Class Distribution...")
plt.figure(figsize=(8, 6))
sns.countplot(data=train_df, x='author', palette='viridis')
plt.title('Distribution of Authors in Training Data')
plt.xlabel('Author')
plt.ylabel('Count')
plt.savefig('./logs/author_distribution.png')
plt.close()
print("Author distribution saved to ./logs/author_distribution.png")

print("\nEDA Complete. Check the 'logs' directory for visualizations.")
