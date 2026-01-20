import torch
import pandas as pd
import numpy as np
import json
import re
import time
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix
)
from transformers import BertTokenizerFast, BertForSequenceClassification
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set tokenizer parallelism
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# ==================== DEVICE & CONFIG ====================
def get_device():
    """Get optimal device for computation"""
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("✅ Using MPS (Metal Performance Shaders)")
    elif torch.cuda.is_available():
        device = torch.device('cuda')
        print("✅ Using CUDA")
    else:
        device = torch.device('cpu')
        print("⚠️  Using CPU (slower)")
    
    return device

# ==================== DATASET ====================
class HateSpeechDataset(Dataset):
    """Optimized dataset for MPS"""
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        # Pre-tokenize for faster loading
        self.encodings = self._tokenize_all()
    
    def _tokenize_all(self):
        """Pre-tokenize all texts"""
        encodings = self.tokenizer(
            self.texts.tolist(),
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return encodings
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ==================== PREPROCESSING ====================
def preprocess_text(text):
    """Fast text preprocessing"""
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    replacements = {
        r"don't": "do not",
        r"can't": "can not",
        r"won't": "will not",
        r"n't": " not",
        r"'re": " are",
        r"'ve": " have",
        r"'ll": " will",
        r"'d": " would",
        r"'m": " am",
        r"ur": "your",
        r"\bu\b": "you"
    }
    
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text)
    
    return text

# ==================== EVALUATION ====================
def evaluate_fold(model, test_loader, device, fold_num):
    """Optimized fold evaluation with MPS"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    fold_start_time = time.time()
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc=f"Fold {fold_num} Evaluation", leave=False)
        
        for batch in pbar:
            batch_start = time.time()
            
            # Move to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            # Use autocast for mixed precision on MPS
            with autocast(device_type='mps' if device.type == 'mps' else 'cpu'):
                outputs = model(
                    input_ids=input_ids, 
                    attention_mask=attention_mask
                )
                logits = outputs.logits
            
            # Compute predictions and probabilities
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            
            # Move to CPU for collection
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            batch_time = time.time() - batch_start
            pbar.set_postfix({'batch_time': f'{batch_time*1000:.2f}ms'})
    
    fold_time = time.time() - fold_start_time
    
    # Convert to numpy arrays
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    per_class_metrics = {}
    class_names = ['hate_speech', 'offensive_language', 'neither']
    
    for class_id in range(3):
        mask = all_labels == class_id
        support_count = int(mask.sum())
        
        if support_count > 0:
            class_preds = all_preds[mask]
            class_acc = (class_preds == class_id).sum() / len(class_preds)
            
            class_precision, class_recall, class_f1, _ = precision_recall_fscore_support(
                all_labels[mask], class_preds, average='weighted', zero_division=0
            )
            
            per_class_metrics[class_names[class_id]] = {
                'accuracy': float(class_acc),
                'precision': float(class_precision),
                'recall': float(class_recall),
                'f1': float(class_f1),
                'support': support_count
            }
        else:
            per_class_metrics[class_names[class_id]] = {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'support': 0
            }
    
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])
    
    return {
        'fold': fold_num,
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'confusion_matrix': cm.tolist(),
        'per_class': per_class_metrics,
        'all_preds': all_preds.tolist(),
        'all_labels': all_labels.tolist(),
        'all_probs': all_probs.tolist(),
        'fold_time': fold_time
    }

# ==================== CROSS-VALIDATION ====================
def cross_validate(model_path, data_path, n_splits=5, batch_size=64):
    """Optimized k-fold cross-validation for MPS"""
    
    device = get_device()
    
    print("\n" + "="*60)
    print("🔄 CROSS-VALIDATION WITH MPS OPTIMIZATION")
    print("="*60)
    
    # ========== DATA LOADING ==========
    print("\n📥 Loading data...")
    data_start = time.time()
    df = pd.read_csv(data_path)
    print(f"   Loaded {len(df):,} samples in {time.time() - data_start:.2f}s")
    
    # ========== PREPROCESSING ==========
    print("\n🔧 Preprocessing texts...")
    preprocess_start = time.time()
    df['cleaned_tweet'] = df['cleaned_tweet'].apply(preprocess_text)
    texts = df['cleaned_tweet'].values
    labels = df['class'].values
    print(f"   Preprocessed in {time.time() - preprocess_start:.2f}s")
    
    # ========== MODEL LOADING ==========
    print("\n🤖 Loading model...")
    model_start = time.time()
    tokenizer = BertTokenizerFast.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    print(f"   Model loaded in {time.time() - model_start:.2f}s")
    print(f"   Device: {device}")
    print(f"   Batch size: {batch_size}")
    
    # ========== CROSS-VALIDATION SETUP ==========
    print(f"\n🔀 Setting up {n_splits}-Fold Stratified Cross-Validation...")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    fold_results = []
    all_fold_accuracies = []
    all_fold_precisions = []
    all_fold_recalls = []
    all_fold_f1s = []
    fold_times = []
    
    cv_start_time = time.time()
    
    # ========== FOLD EVALUATION ==========
    print(f"\n{'='*60}")
    print("📊 Evaluating Folds")
    print(f"{'='*60}")
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(texts, labels)):
        fold_num = fold + 1
        
        print(f"\n{'─'*60}")
        print(f"🔹 Fold {fold_num}/{n_splits}")
        print(f"{'─'*60}")
        print(f"   Test samples: {len(test_idx):,}")
        
        # Get fold data
        test_texts = texts[test_idx]
        test_labels = labels[test_idx]
        
        # Create dataset and loader
        print("   Creating dataloader...")
        test_dataset = HateSpeechDataset(test_texts, test_labels, tokenizer)
        test_loader = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        
        # Evaluate
        fold_result = evaluate_fold(model, test_loader, device, fold_num)
        fold_results.append(fold_result)
        
        # Collect metrics
        all_fold_accuracies.append(fold_result['accuracy'])
        all_fold_precisions.append(fold_result['precision'])
        all_fold_recalls.append(fold_result['recall'])
        all_fold_f1s.append(fold_result['f1'])
        fold_times.append(fold_result['fold_time'])
        
        # Print results
        print(f"\n   📈 Results:")
        print(f"      Accuracy:  {fold_result['accuracy']:.4f}")
        print(f"      Precision: {fold_result['precision']:.4f}")
        print(f"      Recall:    {fold_result['recall']:.4f}")
        print(f"      F1-Score:  {fold_result['f1']:.4f}")
        print(f"      ⏱️  Time:    {fold_result['fold_time']:.2f}s")
    
    # ========== STATISTICS ==========
    cv_total_time = time.time() - cv_start_time
    
    cv_stats = {
        'n_splits': n_splits,
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
        'batch_size': batch_size,
        'total_time': cv_total_time,
        'average_fold_time': float(np.mean(fold_times)),
        'total_samples': len(df),
        'accuracy': {
            'mean': float(np.mean(all_fold_accuracies)),
            'std': float(np.std(all_fold_accuracies)),
            'min': float(np.min(all_fold_accuracies)),
            'max': float(np.max(all_fold_accuracies)),
            'folds': [float(x) for x in all_fold_accuracies]
        },
        'precision': {
            'mean': float(np.mean(all_fold_precisions)),
            'std': float(np.std(all_fold_precisions)),
            'min': float(np.min(all_fold_precisions)),
            'max': float(np.max(all_fold_precisions)),
            'folds': [float(x) for x in all_fold_precisions]
        },
        'recall': {
            'mean': float(np.mean(all_fold_recalls)),
            'std': float(np.std(all_fold_recalls)),
            'min': float(np.min(all_fold_recalls)),
            'max': float(np.max(all_fold_recalls)),
            'folds': [float(x) for x in all_fold_recalls]
        },
        'f1': {
            'mean': float(np.mean(all_fold_f1s)),
            'std': float(np.std(all_fold_f1s)),
            'min': float(np.min(all_fold_f1s)),
            'max': float(np.max(all_fold_f1s)),
            'folds': [float(x) for x in all_fold_f1s]
        },
        'fold_times': [float(x) for x in fold_times],
        'fold_results': fold_results
    }
    
    # ========== SUMMARY PRINT ==========
    print(f"\n{'='*60}")
    print("📊 CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    print(f"\n🎯 Overall Performance:")
    print(f"   Accuracy:  {cv_stats['accuracy']['mean']:.4f} ± {cv_stats['accuracy']['std']:.4f}")
    print(f"   Precision: {cv_stats['precision']['mean']:.4f} ± {cv_stats['precision']['std']:.4f}")
    print(f"   Recall:    {cv_stats['recall']['mean']:.4f} ± {cv_stats['recall']['std']:.4f}")
    print(f"   F1-Score:  {cv_stats['f1']['mean']:.4f} ± {cv_stats['f1']['std']:.4f}")
    
    print(f"\n⏱️  Timing:")
    print(f"   Total time:         {cv_total_time:.2f}s")
    print(f"   Average per fold:   {cv_stats['average_fold_time']:.2f}s")
    print(f"   Samples/second:     {len(df) / cv_total_time:.0f}")
    
    print(f"\n💾 Saving results...")
    with open('cross_validation_results.json', 'w') as f:
        json.dump(cv_stats, f, indent=2)
    print(f"   ✅ Saved to 'cross_validation_results.json'")
    
    print(f"\n{'='*60}\n")
    
    return cv_stats

# ==================== VISUALIZATION ====================
def generate_cv_visualizations(cv_results):
    """Generate visualization plots"""
    
    n_splits = cv_results['n_splits']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Cross-Validation Results (MPS Optimized)', fontsize=16, fontweight='bold')
    
    folds = range(1, n_splits + 1)
    
    # ========== ACCURACY ==========
    ax = axes[0, 0]
    accuracies = cv_results['accuracy']['folds']
    ax.plot(folds, accuracies, marker='o', linewidth=2.5, markersize=8, color='#3b82f6', label='Accuracy')
    ax.axhline(cv_results['accuracy']['mean'], color='#3b82f6', linestyle='--', linewidth=2, 
               label=f"Mean: {cv_results['accuracy']['mean']:.4f}")
    ax.fill_between(folds, 
                     cv_results['accuracy']['mean'] - cv_results['accuracy']['std'],
                     cv_results['accuracy']['mean'] + cv_results['accuracy']['std'],
                     alpha=0.2, color='#3b82f6')
    ax.set_xlabel('Fold', fontsize=11)
    ax.set_ylabel('Accuracy', fontsize=11)
    ax.set_title('Accuracy per Fold', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(folds)
    if len(accuracies) > 0:
        ax.set_ylim([min(accuracies) - 0.02, max(accuracies) + 0.02])
    
    # ========== PRECISION ==========
    ax = axes[0, 1]
    precisions = cv_results['precision']['folds']
    ax.plot(folds, precisions, marker='s', linewidth=2.5, markersize=8, color='#8b5cf6', label='Precision')
    ax.axhline(cv_results['precision']['mean'], color='#8b5cf6', linestyle='--', linewidth=2,
               label=f"Mean: {cv_results['precision']['mean']:.4f}")
    ax.fill_between(folds,
                     cv_results['precision']['mean'] - cv_results['precision']['std'],
                     cv_results['precision']['mean'] + cv_results['precision']['std'],
                     alpha=0.2, color='#8b5cf6')
    ax.set_xlabel('Fold', fontsize=11)
    ax.set_ylabel('Precision', fontsize=11)
    ax.set_title('Precision per Fold', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(folds)
    if len(precisions) > 0:
        ax.set_ylim([min(precisions) - 0.02, max(precisions) + 0.02])
    
    # ========== RECALL ==========
    ax = axes[1, 0]
    recalls = cv_results['recall']['folds']
    ax.plot(folds, recalls, marker='^', linewidth=2.5, markersize=8, color='#06b6d4', label='Recall')
    ax.axhline(cv_results['recall']['mean'], color='#06b6d4', linestyle='--', linewidth=2,
               label=f"Mean: {cv_results['recall']['mean']:.4f}")
    ax.fill_between(folds,
                     cv_results['recall']['mean'] - cv_results['recall']['std'],
                     cv_results['recall']['mean'] + cv_results['recall']['std'],
                     alpha=0.2, color='#06b6d4')
    ax.set_xlabel('Fold', fontsize=11)
    ax.set_ylabel('Recall', fontsize=11)
    ax.set_title('Recall per Fold', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(folds)
    if len(recalls) > 0:
        ax.set_ylim([min(recalls) - 0.02, max(recalls) + 0.02])
    
    # ========== F1-SCORE ==========
    ax = axes[1, 1]
    f1_scores = cv_results['f1']['folds']
    ax.plot(folds, f1_scores, marker='D', linewidth=2.5, markersize=8, color='#ec4899', label='F1-Score')
    ax.axhline(cv_results['f1']['mean'], color='#ec4899', linestyle='--', linewidth=2,
               label=f"Mean: {cv_results['f1']['mean']:.4f}")
    ax.fill_between(folds,
                     cv_results['f1']['mean'] - cv_results['f1']['std'],
                     cv_results['f1']['mean'] + cv_results['f1']['std'],
                     alpha=0.2, color='#ec4899')
    ax.set_xlabel('Fold', fontsize=11)
    ax.set_ylabel('F1-Score', fontsize=11)
    ax.set_title('F1-Score per Fold', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(folds)
    if len(f1_scores) > 0:
        ax.set_ylim([min(f1_scores) - 0.02, max(f1_scores) + 0.02])
    
    plt.tight_layout()
    plt.savefig('cross_validation_plots.png', dpi=300, bbox_inches='tight')
    print("✅ Cross-validation plots saved to 'cross_validation_plots.png'")
    plt.close()
    
    return fig

if __name__ == "__main__":
    # Run cross-validation
    cv_results = cross_validate(
        model_path='./hate_speech_model',
        data_path='labeled_data_cleaned.csv',
        n_splits=5,
        batch_size=64
    )
    
    # Generate visualizations
    generate_cv_visualizations(cv_results)
    
    print("\n✅ Cross-validation complete!")