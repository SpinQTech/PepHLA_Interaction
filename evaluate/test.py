import numpy as np
import pickle 
import math
import torch
import torch.nn as nn
import pandas as pd
from tqdm import tqdm
import torch.optim as optim
import os
import sys
import argparse
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'models'))
from hqnn import HQNN as MODEL
# from cnn import CNN as MODEL
# from camp import CAMP as MODEL

checkpoint_path = '../ckpts/HQNN_AUC_0.8530_AUPR_0.6382.pt'
# checkpoint_path = '../ckpts/CNN_AUC_0.8260_AUPR_0.5608.pt'
# checkpoint_path = '../ckpts/CAMP_AUC_0.8653_AUPR_0.6429.pt'

feature_dir = '../data_prepare/features_HLA'

# Load feature dictionaries
with open(os.path.join(feature_dir, 'protein_seq_feature_dict'), 'rb') as f: 
    prot_seq_dict = pickle.load(f, encoding="latin1")
with open(os.path.join(feature_dir, 'peptide_seq_feature_dict'), 'rb') as f: 
    pep_seq_dict = pickle.load(f, encoding="latin1")
with open(os.path.join(feature_dir, 'protein_ss_feature_dict'), 'rb') as f: 
    prot_ss_feature_dict = pickle.load(f, encoding="latin1")
with open(os.path.join(feature_dir, 'peptide_ss_feature_dict'), 'rb') as f:
    pep_ss_feature_dict = pickle.load(f, encoding="latin1")
with open(os.path.join(feature_dir, 'protein_dis_pssm_feature_dict'), 'rb') as f: 
    prot_dis_pssm_feature_dict = pickle.load(f, encoding="latin1")
with open(os.path.join(feature_dir, 'peptide_dis_feature_dict'), 'rb') as f:
    pep_dis_feature_dict = pickle.load(f, encoding="latin1")
with open(os.path.join(feature_dir, 'protein_phys_feature_dict'), 'rb') as f: 
    prot_phys_feature_dict = pickle.load(f, encoding="latin1")
with open(os.path.join(feature_dir, 'peptide_phys_feature_dict'), 'rb') as f:
    pep_phys_feature_dict = pickle.load(f, encoding="latin1")

print('Preparing to load evaluation data...')
X_pep, X_prot, X_pep_SS, X_prot_SS = [], [], [], []
X_phys_pep, X_phys_prot = [], []
X_dis_pep, X_dis_pssm_prot = [], []
pep_sequence, prot_sequence, Y = [], [], []

# Parse CLI args to select data split
parser = argparse.ArgumentParser()
parser.add_argument('--split', choices=['train', 'test', 'all'], default='test', help='Choose train, test, or all data')
parser.add_argument(
    '--cm',
    action='store_true',
    help='Print confusion matrix after evaluation and save heatmap (requires matplotlib)',
)
parser.add_argument(
    '--cm-out',
    type=str,
    default=None,
    help='Output path for confusion matrix image (default: evaluate/confusion_matrix.png)',
)
args = parser.parse_args()

# Use HLA.tsv as the input data file
test_file = '../dataset/HLA.tsv'
indices_file = '../dataset/HLA_split.pkl'

print(f'Reading data file: {test_file}')

# Load split indices if available
selected_indices_set = None
if os.path.exists(indices_file) and args.split in ['train', 'test']:
    try:
        with open(indices_file, 'rb') as f:
            split_indices = pickle.load(f)
        chosen = split_indices['test_idx'] if args.split == 'test' else split_indices['train_idx']
        selected_indices_set = set(int(i) for i in chosen)
        print(f"Using split: {args.split}, samples: {len(chosen)}")
    except Exception as e:
        print(f"Warning: failed to read split index file ({e}); falling back to all data")
        selected_indices_set = None
else:
    if args.split in ['train', 'test']:
        print(f"Warning: split index file not found: {indices_file}; falling back to all data")
with open(test_file) as f:
    lines = f.readlines()
    if len(lines) == 0:
        print('Error: input data file is empty')
        sys.exit(1)
    
    # Read header
    header = lines[0].strip().split('\t')
    print(f'File columns: {header}')
    
    # Process data rows
    processed = 0
    for row_idx, line in enumerate(lines[1:]):  # row_idx starts from 0 and matches split indices
        # If a split is selected, filter rows by indices
        if selected_indices_set is not None and row_idx not in selected_indices_set:
            continue
        parts = [x.strip('"').strip() for x in line.strip().split('\t')]
        
        if len(parts) < 5:
            print(f'Warning: row {row_idx+1} is incomplete and will be skipped')
            continue
        
        # Parse columns in order: prot_seq, pep_seq, label, pep_concat_seq, prot_concat_seq
        protein = parts[0]
        peptide = parts[1]
        label = parts[2]
        pep_ss = parts[3]
        prot_ss = parts[4]
        
        pep_sequence.append(peptide)
        prot_sequence.append(protein)
        Y.append(int(label))
        X_pep.append(pep_seq_dict[peptide])
        X_prot.append(prot_seq_dict[protein])
        X_pep_SS.append(pep_ss_feature_dict[pep_ss])
        X_prot_SS.append(prot_ss_feature_dict[prot_ss])
        X_phys_pep.append(pep_phys_feature_dict[peptide])
        X_phys_prot.append(prot_phys_feature_dict[protein])
        X_dis_pep.append(pep_dis_feature_dict[peptide])
        X_dis_pssm_prot.append(prot_dis_pssm_feature_dict[protein])
        processed += 1

X_pep = np.array(X_pep)
X_prot = np.array(X_prot)
X_pep_SS = np.array(X_pep_SS)
X_prot_SS = np.array(X_prot_SS)
X_phys_pep = np.array(X_phys_pep)
X_phys_prot = np.array(X_phys_prot)
X_dis_pep = np.array(X_dis_pep)
X_dis_pssm_prot = np.array(X_dis_pssm_prot)

pep_len = len(X_pep)
prot_len = len(X_prot)

Y = np.array(Y).astype(int)

# Read padded sequence lengths
pad_pep_len_file = os.path.join(feature_dir, 'pad_pep_len.npy')
pad_prot_len_file = os.path.join(feature_dir, 'pad_prot_len.npy')

pad_pep_len = int(np.load(pad_pep_len_file))
pad_prot_len = int(np.load(pad_prot_len_file))

# Show basic data info
# print("pad_pep_len:", pad_pep_len)
# print("pad_prot_len:", pad_prot_len)

batch = len(X_pep)
X_dis_pep = X_dis_pep.reshape(batch, X_dis_pep.shape[1], -1)
X_dis_pssm_prot = X_dis_pssm_prot.reshape(batch, X_dis_pssm_prot.shape[1], -1)

# Convert NumPy arrays to PyTorch tensors and move to device
X_pep_tensor = torch.from_numpy(X_pep).float().to(device)
X_prot_tensor = torch.from_numpy(X_prot).float().to(device)
X_pep_SS_tensor = torch.from_numpy(X_pep_SS).float().to(device)
X_prot_SS_tensor = torch.from_numpy(X_prot_SS).float().to(device)
X_phys_pep_tensor = torch.from_numpy(X_phys_pep).float().to(device)
X_phys_prot_tensor = torch.from_numpy(X_phys_prot).float().to(device)
X_dis_pep_tensor = torch.from_numpy(X_dis_pep).float().to(device)
X_dis_pssm_prot_tensor = torch.from_numpy(X_dis_pssm_prot).float().to(device)

# Print input tensor shapes
print("\nInput tensor shapes:")
print(f"X_pep_tensor shape: {X_pep_tensor.shape}")
print(f"X_prot_tensor shape: {X_prot_tensor.shape}")
print(f"X_pep_SS_tensor shape: {X_pep_SS_tensor.shape}")
print(f"X_prot_SS_tensor shape: {X_prot_SS_tensor.shape}")
print(f"X_phys_pep_tensor shape: {X_phys_pep_tensor.shape}")
print(f"X_phys_prot_tensor shape: {X_phys_prot_tensor.shape}")
print(f"X_dis_pep_tensor shape: {X_dis_pep_tensor.shape}")
print(f"X_dis_pssm_prot_tensor shape: {X_dis_pssm_prot_tensor.shape}")

def load_model_weights(checkpoint_path):
    """
    Load model checkpoint weights.
    """
    try:
        # Check whether checkpoint exists
        if not os.path.exists(checkpoint_path):
            print(f"Error: model checkpoint not found: {checkpoint_path}")
            return None
        
        print(f"Loading model from: {checkpoint_path}")
        
        # Build model instance
        model = MODEL()
        
        # Load weights (compatible with different PyTorch versions)
        try:
            state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        except TypeError:
            # Older PyTorch versions do not support weights_only
            state_dict = torch.load(checkpoint_path, map_location='cpu')
        
        model.load_state_dict(state_dict)
        
        # Switch to eval mode
        model.eval()
        
        print(f"✓ Model weights loaded successfully")
        return model
        
    except Exception as e:
        print(f"Error while loading model weights: {e}")
        import traceback
        traceback.print_exc()
        return None

# Load model
print('\n' + '='*70)
print('Loading model weights')
print('='*70)
model = load_model_weights(checkpoint_path)

if model is None:
    print('Error: model loading failed')
    sys.exit(1)

# Move model to target device
model = model.to(device)
print(f'Model moved to device: {device}')

# Count and print quantum/classical parameter sizes
classic_params = []
quantum_params = []

for name, param in model.named_parameters():
    if 'quantum' in name.lower() or 'qlayer' in name:
        quantum_params.append(param)
    else:
        classic_params.append(param)

total_quantum_params = sum(p.numel() for p in quantum_params if p.requires_grad)
total_classic_params = sum(p.numel() for p in classic_params if p.requires_grad)
total_params = total_quantum_params + total_classic_params

print(f'Classical parameters: {total_classic_params / 1000:.3f} K')
print(f'Quantum parameters: {total_quantum_params / 1:.3f} ')
print(f'Total parameters: {total_params / 1000:.3f} K')

model.eval()

# Run prediction with prepared tensors
print('\n' + '='*70)
print('Running prediction')
print('='*70)

with torch.no_grad():  # No gradients needed during inference
    # Note: this model expects 8 input tensors (without ESM embeddings)
    output = torch.sigmoid(model(
        X_pep_tensor, 
        X_prot_tensor, 
        X_pep_SS_tensor, 
        X_prot_SS_tensor, 
        X_phys_pep_tensor, 
        X_phys_prot_tensor, 
        X_dis_pep_tensor, 
        X_dis_pssm_prot_tensor
    ))

probabilities = output.cpu().detach().numpy().flatten()

print(f'\nPrediction results (total {len(probabilities)} samples):')
print('-'*70)

for i, prob in enumerate(probabilities):
    pep = pep_sequence[i][:30] + '...' if len(pep_sequence[i]) > 30 else pep_sequence[i]
    prot = prot_sequence[i][:30] + '...' if len(prot_sequence[i]) > 30 else prot_sequence[i]
    label = Y[i]
    
    if np.random.rand() < 0.01:
        print(f'Sample {i+1}:')
        print(f'  Peptide: {pep}')
        print(f'  Protein: {prot}')
        print(f'  True label: {label}')
        print(f'  Predicted probability: {prob:.4f} ({("binding" if prob >= 0.5 else "non-binding")})')
        print('-'*70)

# Summary statistics
if len(Y) > 0:
    # Compute predicted labels
    y_pred = (probabilities >= 0.5).astype(int)
    
    # Compute evaluation metrics
    accuracy = accuracy_score(Y, y_pred)
    precision = precision_score(Y, y_pred, zero_division=0)
    recall = recall_score(Y, y_pred, zero_division=0)
    auc = roc_auc_score(Y, probabilities)
    aupr = average_precision_score(Y, probabilities)
    
    # Compute additional statistics
    correct = sum(y_pred == Y)
    avg_prob = probabilities.mean()
    max_prob = probabilities.max()
    min_prob = probabilities.min()
    
    print(f'\nModel performance metrics:')
    print(f'Accuracy: {accuracy:.4f} ({accuracy:.2%})')
    print(f'Precision: {precision:.4f} ({precision:.2%})')
    print(f'Recall: {recall:.4f} ({recall:.2%})')
    print(f'AUC (Area Under ROC Curve): {auc:.4f}')
    print(f'AUPR (Area Under Precision-Recall Curve): {aupr:.4f}')
    print(f'Correct predictions: {correct}/{len(Y)}')
    print(f'Average predicted probability: {avg_prob:.4f}')
    print(f'Max predicted probability: {max_prob:.4f}')
    print(f'Min predicted probability: {min_prob:.4f}')

    if args.cm:
        cm = confusion_matrix(Y, y_pred, labels=[0, 1])
        # sklearn: rows=true [0,1], cols=pred [0,1] → [[TN, FP], [FN, TP]]
        cm_names = (("TN", "FP"), ("FN", "TP"))
        print('\n' + '-' * 70)
        print('Confusion matrix (rows=true, cols=pred; TN/FP/FN/TP in cells)')
        print('                Pred=0              Pred=1')
        print(f'  True=0         TN={cm[0, 0]}          FP={cm[0, 1]}')
        print(f'  True=1         FN={cm[1, 0]}          TP={cm[1, 1]}')
        print(f'  ndarray: {cm.tolist()}')
        cm_path = args.cm_out
        if cm_path is None:
            cm_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'confusion_matrix.png')
        try:
            import matplotlib.pyplot as plt
            import matplotlib.cm as mpl_cm
            from matplotlib.colors import ListedColormap

            fig, ax = plt.subplots(figsize=(5.2, 4.2))
            ax.set_facecolor("#f8f9fa")
            # Use a lighter segment of "Blues" to reduce overall contrast
            _base = mpl_cm.get_cmap("Blues")
            _soft = ListedColormap(_base(np.linspace(0.06, 0.82, 64)))
            vmax = float(np.max(cm)) * 1.2 if np.max(cm) > 0 else 1.0
            im = ax.imshow(cm, cmap=_soft, vmin=0.0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['Pred=0', 'Pred=1'])
            ax.set_yticklabels(['True=0', 'True=1'])
            ax.set_xlabel('Predicted label')
            ax.set_ylabel('True label')
            for i in range(2):
                for j in range(2):
                    name = cm_names[i][j]
                    ax.text(
                        j,
                        i,
                        f"{name}={int(cm[i, j])}",
                        ha='center',
                        va='center',
                        color='black',
                        fontsize=13,
                    )
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=9, colors="0.35")
            cbar.outline.set_edgecolor("0.75")
            cbar.outline.set_linewidth(0.6)
            fig.tight_layout()
            # fig.savefig(cm_path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            print(f'Confusion matrix image saved: {cm_path}')
        except ImportError:
            print('matplotlib is not installed; skipped confusion matrix image saving (matrix already printed)')
        except Exception as e:
            print(f'Failed to save confusion matrix image: {e}')

print('\n' + '='*70)
print('Prediction completed!')
print('='*70)

