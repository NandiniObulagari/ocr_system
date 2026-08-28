import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(model, test_loader, model_name, ckpt_dir=None,
                   report_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if ckpt_dir is None:
        ckpt_dir = os.path.dirname(os.path.abspath(__file__))
    if report_dir is None:
        report_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    ckpt_path = os.path.join(ckpt_dir, f"{model_name}.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device).eval()

    all_preds, all_labels, top3_hits, total = [], [], 0, 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)

            _, predicted = torch.max(logits, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            _, top3 = torch.topk(probs, k=3, dim=1)
            top3_hits += (top3 == labels.unsqueeze(1)).any(dim=1).sum().item()
            total += labels.size(0)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = float(np.mean(all_preds == all_labels) * 100)
    top3_acc = 100.0 * top3_hits / total

    print(f"\n[{model_name}] Test Accuracy:       {acc:.2f}%")
    print(f"[{model_name}] Top-3 Test Accuracy: {top3_acc:.2f}%")

    report = classification_report(all_labels, all_preds, output_dict=True,
                                   zero_division=0)
    report_df = pd.DataFrame(report).transpose()

    os.makedirs(report_dir, exist_ok=True)
    rep_csv = os.path.join(report_dir, f"{model_name}_classification_report.csv")
    rep_pq = os.path.join(report_dir, f"{model_name}_classification_report.parquet")
    report_df.to_csv(rep_csv)
    try:
        report_df.to_parquet(rep_pq)
    except Exception as e:
        print(f"  (parquet skipped: {e})")

    cm = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm)
    cm_csv = os.path.join(report_dir, f"{model_name}_confusion_matrix.csv")
    cm_pq = os.path.join(report_dir, f"{model_name}_confusion_matrix.parquet")
    cm_df.to_csv(cm_csv)
    try:
        cm_df.to_parquet(cm_pq)
    except Exception as e:
        print(f"  (parquet skipped: {e})")

    print(f"  saved: {rep_csv}")
    print(f"  saved: {cm_csv}")
    return {"accuracy": acc, "top3_accuracy": top3_acc}