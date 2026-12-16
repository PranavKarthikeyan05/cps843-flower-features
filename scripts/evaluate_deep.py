"""Group 27, Flowers-102. By default, score the saved predictions without running models."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.metrics import f1_score


FROZEN = "Frozen ResNet-18 + SVM (tuned)"
TUNED = "Fine-tuned ResNet-18"
SVM_SHA = "d74611488e49f72aebd2092ab894e4bf7b5a342b61a272b07d4d096a29c42df7"
FT_SHA = "7c6b7987a93da5fed0d06f042224b58c02f10adb77066f66ab8b08ba1cfb456c"
IMAGENET_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
FIELDS = ["image_id", "y_true", "frozen_svm_pred", "fine_tuned_pred"]


def checked(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unrecognized model file. Use the original saved weights.")
    return io.BytesIO(data)


def scores(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected prediction columns")
        data = np.array([[int(row[k]) for k in FIELDS] for row in reader])
    if data.shape != (6149, 4) or len(np.unique(data[:, 0])) != 6149:
        raise ValueError("Expected one row for each of 6,149 distinct test images")
    if np.any((data[:, 1:] < 0) | (data[:, 1:] > 101)):
        raise ValueError("Class indices must be in 0..101")
    y = data[:, 1]
    rows = []
    for method, c, epoch, pred in [(FROZEN, 0.01, "", data[:, 2]), (TUNED, "", 8, data[:, 3])]:
        correct = int((y == pred).sum())
        macro = f1_score(y, pred, labels=np.arange(102), average="macro", zero_division=0)
        rows.append({"method": method, "C": c, "selected_epoch": epoch, "n_test": len(y),
                     "correct": correct, "test_accuracy_%": 100 * correct / len(y),
                     "test_macro_F1": float(macro)})
    return rows


def evaluate(args, path):
    import joblib
    import torch
    import torchvision
    from scipy.io import loadmat
    from torchvision import datasets, models, transforms

    if path.exists() or (args.out / "deep_test_run.json").exists():
        raise FileExistsError("Test results already exist. Omit --run-once to score them.")
    if sklearn.__version__ != "1.6.1":
        raise RuntimeError("The saved LinearSVC requires scikit-learn 1.6.1.")
    with ZipFile(args.backup) as z:
        # Check the original artifact hashes before deserializing.
        saved = joblib.load(checked(z.read("resnet18_best_completed_svm.joblib"), SVM_SHA))
        state = torch.load(checked(z.read("resnet18_finetune_run1/best_model.pt"), FT_SHA),
                           weights_only=True, map_location="cpu")
        ref_features = np.load(io.BytesIO(z.read("resnet18_val.npy")))
        ref_ft = np.load(io.BytesIO(z.read("resnet18_finetune_run1/best_val_predictions.npy")))
        ref_y = np.load(io.BytesIO(z.read("y_val.npy")))
    svm, scaler = saved["classifier"], saved["scaler"]
    if svm.C != 0.01 or state["epoch"] != 8 or scaler.n_samples_seen_ != 1020:
        raise ValueError("Validation-selected settings do not match")
    ref_svm = svm.predict(scaler.transform(ref_features))
    frozen = models.resnet18(weights=None)
    weights = torch.load(checked(args.weights.read_bytes(), IMAGENET_SHA),
                         map_location="cpu", weights_only=True)
    frozen.load_state_dict(weights)
    frozen.fc = torch.nn.Identity()
    tuned = models.resnet18(weights=None)
    tuned.fc = torch.nn.Linear(tuned.fc.in_features, 102)
    tuned.load_state_dict(state["model_state_dict"])
    for model in (frozen, tuned):
        model.eval().to(memory_format=torch.channels_last)

    prep = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                               transforms.ToTensor(), transforms.Normalize(
                                   [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    val = datasets.Flowers102(args.data, split="val", transform=prep, download=True)
    splits = loadmat(args.data / "flowers-102" / "setid.mat", squeeze_me=True)
    ids = [splits[key] for key in ("trnid", "valid", "tstid")]
    if [len(v) for v in ids] != [1020, 1020, 6149] or not np.array_equal(
            np.sort(np.concatenate(ids)), np.arange(1, 8190)):
        raise ValueError("Expected the official non-overlapping Oxford splits")

    @torch.inference_mode()
    def batches(dataset):
        loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
        for i, (x, y) in enumerate(loader):
            x = x.contiguous(memory_format=torch.channels_last)
            features = frozen(x).numpy()
            a = svm.predict(scaler.transform(features))
            b = tuned(x).argmax(dim=1).numpy()
            yield np.column_stack((y.numpy(), a, b))
            if (i + 1) % 16 == 0 or i + 1 == len(loader):
                print(f"{min((i+1)*32, len(dataset))}/{len(dataset)}", flush=True)

    print("Checking both models on validation images", flush=True)
    validation = np.concatenate(list(batches(val)))
    expected = np.column_stack((ref_y, ref_svm, ref_ft))
    if not np.array_equal(validation, expected):
        raise ValueError(f"Validation mismatch counts (label, SVM, fine-tuned): "
                         f"{(validation != expected).sum(axis=0)}. Test not started.")
    print("All validation labels and predictions match. Starting one paired test pass.", flush=True)
    test = datasets.Flowers102(args.data, split="test", transform=prep, download=False)
    args.out.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        offset = 0
        for batch in batches(test):
            end = offset + len(batch)
            writer.writerows(np.column_stack((ids[2][offset:end], batch)))
            f.flush()
            offset = end
    info = {"dataset": "Oxford Flowers-102", "split": "test", "order": "setid.mat tstid",
            "class_indices": "0-101", "validation_matches_per_model": len(val),
            "svm_C": svm.C, "fine_tuned_epoch": state["epoch"], "batch_size": 32,
            "device": "cpu", "torch": str(torch.__version__), "torchvision": torchvision.__version__,
            "scikit_learn": sklearn.__version__, "svm_sha256": SVM_SHA, "checkpoint_sha256": FT_SHA,
            "imagenet_sha256": IMAGENET_SHA, "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.out / "deep_test_run.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/arib"))
    parser.add_argument("--run-once", action="store_true", help="Evaluate only in a fresh results directory")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--backup", type=Path, default=Path("arib_deep_completed.zip"))
    parser.add_argument("--weights", type=Path, default=Path("resnet18-f37072fd.pth"))
    args = parser.parse_args()
    path = args.out / "deep_test_predictions.csv"
    if args.run_once:
        evaluate(args, path)
    rows = scores(path)
    if args.run_once:
        with (args.out / "deep_test_results.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(f"{row['method']}: {row['correct']}/{row['n_test']}, "
              f"accuracy {row['test_accuracy_%']:.2f}%, macro-F1 {row['test_macro_F1']:.4f}")


if __name__ == "__main__":
    main()
