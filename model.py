import pandas as pd
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast, BertForSequenceClassification, get_scheduler
from torch.optim import AdamW  # Import AdamW from torch.optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from datasets import Dataset
from tqdm import tqdm  # For progress bar
import numpy as np

df = pd.read_csv('labeled_data_cleaned.csv')
df = df[['cleaned_tweet', 'class']].rename(columns={'cleaned_tweet': 'text', 'class': 'label'})

# Add data augmentation for better understanding of subtle offensive language
def augment_data(df):
    """Add synthetic examples to help model understand subtle offensive language"""
    augmented_data = []
    
    # Add examples of subtle offensive language that should be classified as offensive
    subtle_offensive = [
        ("i dont like you", 1),  # offensive language
        ("i don't like you", 1),
        ("you are annoying", 1),
        ("i cant stand you", 1),
        ("you're stupid", 1),
        ("shut up", 1),
        ("go away", 1),
        ("i hate you", 1),
        ("you suck", 1),
        ("you're ugly", 1),
        ("i despise you", 1),
        ("you're worthless", 1),
        ("nobody likes you", 1),
        ("you're pathetic", 1),
        ("get lost", 1),
        ("you disgust me", 1),
        ("i have a problem with you", 1),
        ("you make me sick", 1),
        ("you're trash", 1),
        ("you're garbage", 1)
    ]
    
    # Add neutral examples
    neutral_examples = [
        ("hello how are you", 2),  # neither
        ("have a nice day", 2),
        ("thanks for helping", 2),
        ("good morning", 2),
        ("see you later", 2),
        ("how was your day", 2),
        ("nice to meet you", 2),
        ("take care", 2),
        ("good luck", 2),
        ("congratulations", 2)
    ]
    
    # Add all augmented examples
    for text, label in subtle_offensive + neutral_examples:
        augmented_data.append({'text': text, 'label': label})
    
    # Convert to dataframe and combine with original
    aug_df = pd.DataFrame(augmented_data)
    combined_df = pd.concat([df, aug_df], ignore_index=True)
    
    return combined_df

# Apply data augmentation
df = augment_data(df)
print(f"Dataset size after augmentation: {len(df)}")
print(f"Class distribution:\n{df['label'].value_counts()}")

train_df, val_df = train_test_split(df, test_size=0.1, stratify=df['label'], random_state=42)
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

MODEL_NAME = 'bert-base-uncased'
tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

# Enhanced tokenization function with better context understanding
def tokenize(batch):
    # Use longer max_length to capture more context
    # Add special tokens to help model understand context better
    texts = batch['text']
    
    # Preprocess text to normalize common variations
    processed_texts = []
    for text in texts:
        # Normalize common contractions and variations
        text = text.lower()
        text = re.sub(r"don't", "do not", text)
        text = re.sub(r"can't", "can not", text)
        text = re.sub(r"won't", "will not", text)
        text = re.sub(r"n't", " not", text)
        text = re.sub(r"'re", " are", text)
        text = re.sub(r"'ve", " have", text)
        text = re.sub(r"'ll", " will", text)
        text = re.sub(r"'d", " would", text)
        text = re.sub(r"'m", " am", text)
        text = re.sub(r"ur", "your", text)
        text = re.sub(r"\bu\b", "you", text)  # replace standalone 'u' with 'you'
        
        processed_texts.append(text)
    
    return tokenizer(processed_texts, padding='max_length', truncation=True, max_length=256)

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)
train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
val_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)  # Reduced batch size for longer sequences
val_loader = DataLoader(val_dataset, batch_size=8)

device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
print(f"Using device: {device}")
model.to(device)

optimizer = AdamW(model.parameters(), lr=1e-5)  # Lower learning rate for better fine-tuning
num_epochs = 5  # More epochs for better learning of subtle patterns
num_training_steps = num_epochs * len(train_loader)
lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=100, num_training_steps=num_training_steps)

# Use label smoothing to help with subtle differences
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        
    def forward(self, pred, target):
        n_class = pred.size(1)
        one_hot = torch.zeros_like(pred).scatter(1, target.view(-1, 1), 1)
        one_hot = one_hot * (1 - self.smoothing) + (1 - one_hot) * self.smoothing / (n_class - 1)
        log_prob = torch.log_softmax(pred, dim=1)
        return torch.mean(torch.sum(-one_hot * log_prob, dim=1))

criterion = LabelSmoothingCrossEntropy(smoothing=0.1)

# Training loop with tqdm progress bar
model.train()
for epoch in range(num_epochs):
    print(f"Epoch {epoch + 1} of {num_epochs}")
    loop = tqdm(enumerate(train_loader), total=len(train_loader))
    for i, batch in loop:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
        logits = outputs.logits
        loss = criterion(logits, batch['label'])
        loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        loop.set_description(f"Epoch [{epoch+1}/{num_epochs}]")
        loop.set_postfix(loss=loss.item())

# Evaluation
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
        preds = outputs.logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch['label'].cpu().numpy())

print(classification_report(all_labels, all_preds, target_names=['hate speech', 'offensive language', 'neither']))

# Save model/tokenizer
model.save_pretrained('./hate_speech_model')
tokenizer.save_pretrained('./hate_speech_model')
print("Model and tokenizer saved in './hate_speech_model'")
