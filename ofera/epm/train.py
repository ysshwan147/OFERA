
import os
import argparse
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from datetime import datetime
import random
import json

from ofera.data.datasets import SubjectDataset, read_subject_splits
from ofera.epm.model import ARKitToFLAMENet

def train(args):
    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    output_path = os.path.join(args.output_path, now)
    os.makedirs(output_path, exist_ok=False)

    # Dataset
    if args.paired_npz:
        from ofera.data.paired_dataset import load_splits
        (train_dataset, val_dataset, test_dataset), split_record = load_splits(args.paired_npz)
        train_ids, val_ids, test_ids = (split_record[k] for k in ("train", "validation", "test"))
    else:
        train_ids, val_ids, test_ids = read_subject_splits(args.split_manifest)
        options = dict(base_path=args.input_path, legacy_subdir=args.legacy_subdir)
        train_dataset = SubjectDataset(train_ids, normalize=True, **options)
        val_dataset = SubjectDataset(val_ids, normalize=False, **options)
        test_dataset = SubjectDataset(test_ids, normalize=False, **options)
        split_record = {"protocol":"explicit subject split"}
    with open(os.path.join(output_path, "run_config.json"), "w") as stream:
        json.dump({"arguments": vars(args), "protocol":split_record["protocol"], "train": train_ids, "validation": val_ids, "test": test_ids}, stream, indent=2)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=64)
    test_loader  = DataLoader(test_dataset,  batch_size=64)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ARKitToFLAMENet().to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Loss weights (expr/jaw/eyes)
    w_expr = w_jaw = w_eyes = 1.0
    w_sum = w_expr + w_jaw + w_eyes

    expr_num = train_dataset.flame_num
    jaw_num  = train_dataset.jaw_pose_num
    eyes_num = train_dataset.eyes_pose_num

    # Stats
    input_mean = torch.tensor(train_dataset.input_mean, dtype=torch.float32, device=device)
    input_std  = torch.tensor(train_dataset.input_std,  dtype=torch.float32, device=device)
    expr_mean  = torch.tensor(train_dataset.expr_mean,  dtype=torch.float32, device=device)
    expr_std   = torch.tensor(train_dataset.expr_std,   dtype=torch.float32, device=device)
    jaw_mean   = torch.tensor(train_dataset.jaw_mean,   dtype=torch.float32, device=device)
    jaw_std    = torch.tensor(train_dataset.jaw_std,    dtype=torch.float32, device=device)
    eyes_mean  = torch.tensor(train_dataset.eyes_mean,  dtype=torch.float32, device=device)
    eyes_std   = torch.tensor(train_dataset.eyes_std,   dtype=torch.float32, device=device)

    best_val = float('inf')
    best_epoch = None

    for epoch in range(1, args.num_epoch + 1):
        # Train
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)

            expr_gt = yb[:, :expr_num]
            jaw_gt  = yb[:, expr_num:expr_num + jaw_num]
            eyes_gt = yb[:, expr_num + jaw_num:expr_num + jaw_num + eyes_num]

            expr_pred = pred[:, :expr_num]
            jaw_pred  = pred[:, expr_num:expr_num + jaw_num]
            eyes_pred = pred[:, expr_num + jaw_num:expr_num + jaw_num + eyes_num]

            loss_expr = F.smooth_l1_loss(expr_pred, expr_gt)
            loss_jaw  = F.smooth_l1_loss(jaw_pred,  jaw_gt)
            loss_eyes = F.smooth_l1_loss(eyes_pred, eyes_gt)

            loss = (w_expr*loss_expr + w_jaw*loss_jaw + w_eyes*loss_eyes) / w_sum
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_train = total_loss / len(train_loader)

        # Val
        model.eval()
        total_val = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                xb = (xb - input_mean) / input_std
                expr_gt = yb[:, :expr_num]
                jaw_gt  = yb[:, expr_num:expr_num + jaw_num]
                eyes_gt = yb[:, expr_num + jaw_num:expr_num + jaw_num + eyes_num]

                expr_gt = (expr_gt - expr_mean) / expr_std
                jaw_gt  = (jaw_gt  - jaw_mean)  / jaw_std
                eyes_gt = (eyes_gt - eyes_mean) / eyes_std

                pred = model(xb)
                expr_pred = pred[:, :expr_num]
                jaw_pred  = pred[:, expr_num:expr_num + jaw_num]
                eyes_pred = pred[:, expr_num + jaw_num:expr_num + jaw_num + eyes_num]

                loss_expr = F.smooth_l1_loss(expr_pred, expr_gt)
                loss_jaw  = F.smooth_l1_loss(jaw_pred,  jaw_gt)
                loss_eyes = F.smooth_l1_loss(eyes_pred, eyes_gt)

                loss = (w_expr*loss_expr + w_jaw*loss_jaw + w_eyes*loss_eyes) / w_sum
                total_val += loss.item()
        avg_val = total_val / len(val_loader)
        print(f"[Epoch {epoch}] Train {avg_train:.6f} | Val {avg_val:.6f}")

        if avg_val < best_val:
            best_val = avg_val
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(output_path, "best_mlp_model.pth"))
            print(f"Saved best EPM checkpoint at epoch {epoch}")

    model.load_state_dict(torch.load(os.path.join(output_path, "best_mlp_model.pth"), map_location=device, weights_only=True))
    model.eval()
    # Held-out integration evaluation uses training statistics only.
    test_loss, test_count = 0.0, 0
    absolute_errors = {"expr": [], "jaw": [], "eyes": []}
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model((xb-input_mean)/input_std)
            losses = []
            for name, start, end, mean, std in (("expr",0,expr_num,expr_mean,expr_std),("jaw",expr_num,expr_num+jaw_num,jaw_mean,jaw_std),("eyes",expr_num+jaw_num,expr_num+jaw_num+eyes_num,eyes_mean,eyes_std)):
                losses.append(F.smooth_l1_loss(pred[:,start:end],(yb[:,start:end]-mean)/std))
                error = (pred[:,start:end]*std+mean-yb[:,start:end]).abs().cpu().numpy()
                absolute_errors[name].append(error)
            test_loss += float(sum(losses)/3)*len(xb)
            test_count += len(xb)
    metrics = {"best_epoch":best_epoch,"best_validation_loss":best_val,"test_frames":test_count,"test_normalized_smooth_l1":test_loss/test_count,"physical_parameter_mae":{name:float(np.concatenate(rows).mean()) for name,rows in absolute_errors.items()}}
    if not np.isfinite([best_val,metrics["test_normalized_smooth_l1"],*metrics["physical_parameter_mae"].values()]).all():
        raise ValueError("Non-finite held-out training metrics")
    with open(os.path.join(output_path,"test_metrics.json"),"w") as stream:
        json.dump(metrics,stream,indent=2)
    print("Held-out evaluation:",metrics)

    # Save stats
    np.savez(os.path.join(output_path, "stats.npz"),
        input_mean=train_dataset.input_mean,
        input_std=train_dataset.input_std,
        expr_mean=train_dataset.expr_mean,
        expr_std=train_dataset.expr_std,
        jaw_mean=train_dataset.jaw_mean,
        jaw_std=train_dataset.jaw_std,
        eyes_mean=train_dataset.eyes_mean,
        eyes_std=train_dataset.eyes_std
    )
    print("Saved stats.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input_path", type=str)
    p.add_argument("--split-manifest", help="JSON with train/validation/test dataset -> subject lists")
    p.add_argument("--legacy-subdir", help="Capture directory within a legacy INSTA or NeRSemble subject")
    p.add_argument("--paired-npz", help="Single-sequence frame-split integration test input")
    p.add_argument("--output_path", type=str, required=True)
    p.add_argument("--num_epoch", type=int, required=True)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()
    if args.num_epoch < 1 or args.batch_size < 2 or args.num_workers < 0 or args.lr <= 0:
        p.error("Epochs and learning rate must be positive, batch size >= 2 and workers nonnegative")
    if bool(args.paired_npz) == bool(args.input_path or args.split_manifest):
        p.error("Choose --paired-npz OR both --input_path and --split-manifest")
    if not args.paired_npz and not (args.input_path and args.split_manifest):
        p.error("Subject training requires --input_path and --split-manifest")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train(args)
