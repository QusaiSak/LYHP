import pandas as pd
import numpy as np
import torch
import re
import json
from transformers import BertTokenizerFast, BertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score,
    precision_recall_fscore_support
)
from torch.utils.data import DataLoader
from datasets import Dataset
from tqdm import tqdm
import time

def preprocess_text(text):
    """Enhanced preprocessing to match training preprocessing"""
    if not isinstance(text, str):
        text = str(text)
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
    text = re.sub(r"\bur\b", "your", text)
    text = re.sub(r"\bu\b", "you", text)
    return text

def evaluate_model():
    print("=" * 60)
    print("HATE SPEECH DETECTION MODEL EVALUATION")
    print("=" * 60)
    
    # Load model and tokenizer
    print("\n📦 Loading model and tokenizer...")
    try:
        model = BertForSequenceClassification.from_pretrained('./hate_speech_model')
        tokenizer = BertTokenizerFast.from_pretrained('./hate_speech_model')
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Please run model.py first to train the model.")
        return
    
    # Set device
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
    print(f"🖥️ Using device: {device}")
    model.to(device)
    model.eval()
    
    # Load dataset
    print("\n📊 Loading dataset...")
    try:
        df = pd.read_csv('labeled_data_cleaned.csv')
        df = df[['cleaned_tweet', 'class']].rename(columns={'cleaned_tweet': 'text', 'class': 'label'})
        df = df.dropna()
        df = df[df['text'].str.strip() != '']
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    print(f"📈 Total samples: {len(df)}")
    print(f"📊 Class distribution:\n{df['label'].value_counts().sort_index()}")
    
    # Split data (use same random state as training for consistency)
    _, val_df = train_test_split(df, test_size=0.4, stratify=df['label'], random_state=42)
    print(f"\n🔍 Validation set size: {len(val_df)}")
    
    # Preprocess texts
    print("\n🔧 Preprocessing texts...")
    val_df['processed_text'] = val_df['text'].apply(preprocess_text)
    
    # Tokenize
    def tokenize(batch):
        return tokenizer(batch['processed_text'], padding='max_length', truncation=True, max_length=256)
    
    val_dataset = Dataset.from_pandas(val_df[['processed_text', 'label']])
    val_dataset = val_dataset.map(tokenize, batched=True)
    val_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    
    val_loader = DataLoader(val_dataset, batch_size=16)
    
    # Evaluate
    print("\n⏱️ Running evaluation...")
    all_preds = []
    all_labels = []
    all_probs = []
    inference_times = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            batch = {k: v.to(device) for k, v in batch.items()}
            
            start_time = time.time()
            outputs = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'])
            inference_time = (time.time() - start_time) * 1000  # Convert to ms
            inference_times.append(inference_time / len(batch['input_ids']))  # Per sample
            
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = outputs.logits.argmax(dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch['label'].cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    class_names = ['hate speech', 'offensive language', 'neither']
    
    # Overall accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"\n🎯 Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(all_labels, all_preds, average=None)
    
    print("\n📊 Per-Class Metrics:")
    print("-" * 50)
    for i, name in enumerate(class_names):
        print(f"{name.title()}:")
        print(f"  Precision: {precision[i]:.4f}")
        print(f"  Recall:    {recall[i]:.4f}")
        print(f"  F1-Score:  {f1[i]:.4f}")
        print(f"  Support:   {support[i]}")
        print()
    
    # Macro and weighted averages
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro')
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    
    print(f"📈 Macro Average:")
    print(f"  Precision: {macro_precision:.4f}")
    print(f"  Recall:    {macro_recall:.4f}")
    print(f"  F1-Score:  {macro_f1:.4f}")
    
    print(f"\n📈 Weighted Average:")
    print(f"  Precision: {weighted_precision:.4f}")
    print(f"  Recall:    {weighted_recall:.4f}")
    print(f"  F1-Score:  {weighted_f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("\n🔢 Confusion Matrix:")
    print(cm)
    
    # Inference time
    avg_inference_time = np.mean(inference_times)
    print(f"\n⚡ Average Inference Time: {avg_inference_time:.2f} ms per sample")
    
    # Confidence analysis
    max_probs = np.max(all_probs, axis=1)
    correct_mask = all_preds == all_labels
    
    correct_confidence = np.mean(max_probs[correct_mask])
    incorrect_confidence = np.mean(max_probs[~correct_mask]) if np.sum(~correct_mask) > 0 else 0
    
    print(f"\n📊 Confidence Analysis:")
    print(f"  Avg confidence (correct predictions): {correct_confidence:.4f}")
    print(f"  Avg confidence (incorrect predictions): {incorrect_confidence:.4f}")
    
    # Test subtle offensive examples
    print("\n" + "=" * 60)
    print("SUBTLE OFFENSIVE LANGUAGE TEST")
    print("=" * 60)
    
    subtle_tests = [
        ("i dont like you", 1),
        ("i don't like you", 1),
        ("you are annoying", 1),
        ("shut up", 1),
        ("go away", 1),
        ("you're stupid", 1),
        ("hello how are you", 2),
        ("have a nice day", 2),
        ("thanks for helping", 2),
    ]
    
    subtle_correct = 0
    subtle_results = []
    
    for text, expected_label in subtle_tests:
        processed = preprocess_text(text)
        inputs = tokenizer(processed, padding='max_length', truncation=True, max_length=256, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred = outputs.logits.argmax(dim=-1).item()
            confidence = probs[0][pred].item()
        
        is_correct = pred == expected_label
        if is_correct:
            subtle_correct += 1
        
        status = "✅" if is_correct else "❌"
        print(f"{status} \"{text}\" -> {class_names[pred]} (expected: {class_names[expected_label]}, conf: {confidence:.2f})")
        
        subtle_results.append({
            'text': text,
            'expected': expected_label,
            'predicted': pred,
            'confidence': confidence,
            'correct': is_correct
        })
    
    subtle_accuracy = subtle_correct / len(subtle_tests)
    print(f"\n🎯 Subtle Offensive Detection Accuracy: {subtle_accuracy:.2%}")
    
    # Save metrics to JSON
    metrics = {
        'overall': {
            'accuracy': float(accuracy),
            'macro_precision': float(macro_precision),
            'macro_recall': float(macro_recall),
            'macro_f1': float(macro_f1),
            'weighted_precision': float(weighted_precision),
            'weighted_recall': float(weighted_recall),
            'weighted_f1': float(weighted_f1),
        },
        'per_class': {
            'hate_speech': {
                'precision': float(precision[0]),
                'recall': float(recall[0]),
                'f1': float(f1[0]),
                'support': int(support[0])
            },
            'offensive_language': {
                'precision': float(precision[1]),
                'recall': float(recall[1]),
                'f1': float(f1[1]),
                'support': int(support[1])
            },
            'neither': {
                'precision': float(precision[2]),
                'recall': float(recall[2]),
                'f1': float(f1[2]),
                'support': int(support[2])
            }
        },
        'confusion_matrix': cm.tolist(),
        'inference': {
            'avg_time_ms': float(avg_inference_time),
            'total_samples': len(all_preds)
        },
        'confidence': {
            'correct_predictions': float(correct_confidence),
            'incorrect_predictions': float(incorrect_confidence)
        },
        'subtle_detection': {
            'accuracy': float(subtle_accuracy),
            'results': subtle_results
        },
        'validation_size': len(val_df),
        'class_distribution': df['label'].value_counts().to_dict()
    }
    
    # Save to file
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✅ Metrics saved to 'model_metrics.json'")
    
    # Generate classification report
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print("\n📋 Full Classification Report:")
    print(report)
    
    with open('classification_report.txt', 'w') as f:
        f.write(report)
    
    print(f"✅ Classification report saved to 'classification_report.txt'")
    
    return metrics

if __name__ == "__main__":
    metrics = evaluate_model()