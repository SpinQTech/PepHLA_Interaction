import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), "models"))
from hqnn import HQNN as MODEL


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_CHECKPOINT = "./ckpts/HQNN_AUC_0.8530_AUPR_0.6382.pt"
DEFAULT_FEATURE_DIR = "./data_prepare/features_HLA"
DEFAULT_DATASET = "./dataset/HLA.tsv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Demo inference for one peptide-protein pair from existing dataset."
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="0-based row index in HLA.tsv excluding header.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        help="Path to dataset TSV file.",
    )
    parser.add_argument(
        "--feature-dir",
        type=str,
        default=DEFAULT_FEATURE_DIR,
        help="Directory containing precomputed feature dictionaries.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help="Model checkpoint path.",
    )
    return parser.parse_args()


def resolve_path(base_dir, maybe_relative):
    if os.path.isabs(maybe_relative):
        return maybe_relative
    return os.path.normpath(os.path.join(base_dir, maybe_relative))


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def load_feature_dicts(feature_dir):
    return {
        "prot_seq": load_pickle(os.path.join(feature_dir, "protein_seq_feature_dict")),
        "pep_seq": load_pickle(os.path.join(feature_dir, "peptide_seq_feature_dict")),
        "prot_ss": load_pickle(os.path.join(feature_dir, "protein_ss_feature_dict")),
        "pep_ss": load_pickle(os.path.join(feature_dir, "peptide_ss_feature_dict")),
        "prot_dis_pssm": load_pickle(
            os.path.join(feature_dir, "protein_dis_pssm_feature_dict")
        ),
        "pep_dis": load_pickle(os.path.join(feature_dir, "peptide_dis_feature_dict")),
        "prot_phys": load_pickle(os.path.join(feature_dir, "protein_phys_feature_dict")),
        "pep_phys": load_pickle(os.path.join(feature_dir, "peptide_phys_feature_dict")),
    }


def read_one_sample(dataset_path, sample_index):
    with open(dataset_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if len(lines) <= 1:
        raise ValueError(f"Dataset is empty: {dataset_path}")

    data_lines = lines[1:]
    if sample_index < 0 or sample_index >= len(data_lines):
        raise IndexError(
            f"sample-index={sample_index} is out of range, valid range: [0, {len(data_lines) - 1}]"
        )

    parts = [x.strip('"').strip() for x in data_lines[sample_index].strip().split("\t")]
    if len(parts) < 5:
        raise ValueError(f"Row {sample_index} does not contain 5 columns.")

    return {
        "protein": parts[0],
        "peptide": parts[1],
        "label": int(parts[2]),
        "pep_ss_key": parts[3],
        "prot_ss_key": parts[4],
    }


def build_single_input(sample, features):
    protein = sample["protein"]
    peptide = sample["peptide"]
    pep_ss_key = sample["pep_ss_key"]
    prot_ss_key = sample["prot_ss_key"]

    missing = []
    for key_name, table, key in [
        ("protein_seq_feature_dict", features["prot_seq"], protein),
        ("peptide_seq_feature_dict", features["pep_seq"], peptide),
        ("protein_ss_feature_dict", features["prot_ss"], prot_ss_key),
        ("peptide_ss_feature_dict", features["pep_ss"], pep_ss_key),
        ("protein_dis_pssm_feature_dict", features["prot_dis_pssm"], protein),
        ("peptide_dis_feature_dict", features["pep_dis"], peptide),
        ("protein_phys_feature_dict", features["prot_phys"], protein),
        ("peptide_phys_feature_dict", features["pep_phys"], peptide),
    ]:
        if key not in table:
            missing.append(f"{key_name} missing key: {key[:40]}...")

    if missing:
        raise KeyError("\n".join(missing))

    x_pep = np.array([features["pep_seq"][peptide]], dtype=np.float32)
    x_prot = np.array([features["prot_seq"][protein]], dtype=np.float32)
    x_pep_ss = np.array([features["pep_ss"][pep_ss_key]], dtype=np.float32)
    x_prot_ss = np.array([features["prot_ss"][prot_ss_key]], dtype=np.float32)
    x_phys_pep = np.array([features["pep_phys"][peptide]], dtype=np.float32)
    x_phys_prot = np.array([features["prot_phys"][protein]], dtype=np.float32)

    x_dis_pep = np.array([features["pep_dis"][peptide]], dtype=np.float32)
    x_dis_pssm_prot = np.array([features["prot_dis_pssm"][protein]], dtype=np.float32)
    x_dis_pep = x_dis_pep.reshape(1, x_dis_pep.shape[1], -1)
    x_dis_pssm_prot = x_dis_pssm_prot.reshape(1, x_dis_pssm_prot.shape[1], -1)

    return (
        torch.from_numpy(x_pep).float().to(DEVICE),
        torch.from_numpy(x_prot).float().to(DEVICE),
        torch.from_numpy(x_pep_ss).float().to(DEVICE),
        torch.from_numpy(x_prot_ss).float().to(DEVICE),
        torch.from_numpy(x_phys_pep).float().to(DEVICE),
        torch.from_numpy(x_phys_prot).float().to(DEVICE),
        torch.from_numpy(x_dis_pep).float().to(DEVICE),
        torch.from_numpy(x_dis_pssm_prot).float().to(DEVICE),
    )


def load_model(checkpoint_path):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = MODEL()
    try:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    return model


def main():
    args = parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))

    dataset_path = resolve_path(base_dir, args.dataset)
    feature_dir = resolve_path(base_dir, args.feature_dir)
    checkpoint_path = resolve_path(base_dir, args.checkpoint)

    print("=" * 70)
    print("Demo: single sample inference from existing HLA dataset")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Dataset: {dataset_path}")
    print(f"Feature dir: {feature_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Sample index: {args.sample_index}")

    sample = read_one_sample(dataset_path, args.sample_index)
    features = load_feature_dicts(feature_dir)
    model = load_model(checkpoint_path)
    model_inputs = build_single_input(sample, features)

    with torch.no_grad():
        prob = torch.sigmoid(model(*model_inputs)).item()
    pred = int(prob >= 0.5)

    print("-" * 70)
    print("Input pair (from dataset):")
    print(f"Peptide: {sample['peptide']}")
    print(f"Protein length: {len(sample['protein'])}")
    print(f"True label: {sample['label']}")
    print("-" * 70)
    print("Prediction:")
    print(f"Predicted probability: {prob:.4f}")
    print(f"Predicted label: {pred} ({'binding' if pred == 1 else 'non-binding'})")
    print("=" * 70)


if __name__ == "__main__":
    main()
