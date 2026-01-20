import pandas as pd
import re

# Load the original CSV with all columns
df = pd.read_csv('labeled_data.csv')

# Function to clean tweets
def clean_text(text):
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)  # remove URLs
    text = re.sub(r'@\w+', '', text)  # remove mentions
    text = re.sub(r'[^\w\s]', '', text)  # remove punctuation and special chars
    text = re.sub(r'\s+', ' ', text).strip()  # remove extra whitespace
    return text.lower()

# Apply cleaning in a new column 'cleaned_tweet'
df['cleaned_tweet'] = df['tweet'].astype(str).apply(clean_text)

# Save the expanded dataset with all original columns + cleaned_tweet
df.to_csv('labeled_data_cleaned.csv', index=False)

print("Cleaning done. Saved to labeled_data_cleaned.csv")
