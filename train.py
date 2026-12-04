"""Manual training loop for a small, from-scratch grid object detector."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from dataset import CocoDetectionDataset, collate_detection


class ConvBlock(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())
        self.skip = nn.Identity() if a == b and stride == 1 else nn.Conv2d(a, b, 1, stride, bias=False)

    def forward(self, x):
        return self.net(x) + self.skip(x)


class GridDetector(nn.Module):
    """One-class center/size prediction on an SxS grid, trained from scratch."""
    def __init__(self, grid=12):
        super().__init__()
        self.grid = grid
        self.backbone = nn.Sequential(ConvBlock(3, 32, 2), ConvBlock(32, 64, 2), ConvBlock(64, 128, 2), ConvBlock(128, 192, 2), ConvBlock(192, 256, 2))
        self.head = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.SiLU(), nn.Conv2d(128, 5, 1))

    def forward(self, x):
        return self.head(self.backbone(x))


def encode(target, grid, size, device):
    y = torch.zeros((5, grid, grid), device=device)
    for box in target["boxes"]:
        x1, y1, x2, y2 = box.to(device)
        cx, cy = ((x1+x2)/2/size).clamp(0, .9999), ((y1+y2)/2/size).clamp(0, .9999)
        col, row = int(cx*grid), int(cy*grid)
        y[0, row, col] = 1
        y[1, row, col], y[2, row, col] = cx, cy
        y[3, row, col], y[4, row, col] = ((x2-x1)/size).clamp(0, 1), ((y2-y1)/size).clamp(0, 1)
    return y


def detection_loss(pred, targets, grid, size, device):
    encoded = torch.stack([encode(t, grid, size, device) for t in targets])
    obj = encoded[:, :1] > 0
    obj_loss = nn.functional.binary_cross_entropy_with_logits(pred[:, :1], encoded[:, :1])
    if obj.any():
        p = pred[:, 1:].permute(0, 2, 3, 1)[obj[:, 0]]
        t = encoded[:, 1:].permute(0, 2, 3, 1)[obj[:, 0]]
        box_loss = nn.functional.smooth_l1_loss(p.sigmoid(), t)
    else:
        box_loss = pred.sum() * 0
    return obj_loss + 5.0 * box_loss


def evaluate_detection(pred, targets, grid, size, threshold=.5, iou_threshold=.5):
    """Greedy one-to-one precision/recall at a fixed score and IoU threshold."""
    tp = fp = fn = 0
    probs = pred[:, 0].sigmoid()
    for bi, target in enumerate(targets):
        ys, xs = torch.where(probs[bi] >= threshold)
        pred_boxes = []
        for y, x in zip(ys.tolist(), xs.tolist()):
            cx, cy, bw, bh = pred[bi, 1:, y, x].sigmoid()
            pred_boxes.append([float((cx-bw/2)*size), float((cy-bh/2)*size), float((cx+bw/2)*size), float((cy+bh/2)*size)])
        gt = target["boxes"].detach().cpu().tolist()
        matched = set()
        for pb in pred_boxes:
            best, best_iou = None, 0.0
            for gi, gb in enumerate(gt):
                if gi in matched: continue
                ix1, iy1 = max(pb[0],gb[0]), max(pb[1],gb[1]); ix2, iy2 = min(pb[2],gb[2]), min(pb[3],gb[3])
                inter = max(0,ix2-ix1)*max(0,iy2-iy1); union=(pb[2]-pb[0])*(pb[3]-pb[1])+(gb[2]-gb[0])*(gb[3]-gb[1])-inter
                score = inter/union if union > 0 else 0
                if score > best_iou: best, best_iou = gi, score
            if best is not None and best_iou >= iou_threshold: tp += 1; matched.add(best)
            else: fp += 1
        fn += len(gt)-len(matched)
    return {"precision": tp/max(1,tp+fp), "recall": tp/max(1,tp+fn), "mean_iou_threshold": iou_threshold}


def decode(pred, score_thr=.25):
    p = pred.sigmoid()
    prob = p[0]
    scores = prob[0].flatten()
    ids = torch.where(scores >= score_thr)[0]
    boxes = []
    H, W = scores.shape if scores.ndim == 2 else prob.shape[1:]
    gh, gw = prob.shape[1:]
    for idx in ids:
        row, col = divmod(int(idx), gw)
        cx, cy, bw, bh = prob[1:, row, col]
        boxes.append([max(0., float(cx-bw/2)), max(0., float(cy-bh/2)), min(1., float(cx+bw/2)), min(1., float(cy+bh/2))])
    return boxes


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--annotations", default="data/annotations.json"); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch-size", type=int, default=4); ap.add_argument("--size", type=int, default=256); ap.add_argument("--patience", type=int, default=6); args = ap.parse_args()
    random.seed(42); torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.size < 32 or args.size % 32:
        raise ValueError("--size must be a positive multiple of 32 for the detector grid")
    grid = args.size // 32
    ds_train = CocoDetectionDataset(args.annotations, ".", args.size, True)
    ds_val = CocoDetectionDataset(args.annotations, ".", args.size, False)
    if len(ds_train) < 2: raise ValueError("Need at least two images for train/validation split")
    nval = max(1, int(.2*len(ds_train)))
    indices = torch.randperm(len(ds_train), generator=torch.Generator().manual_seed(42)).tolist()
    train_ds, val_ds = Subset(ds_train, indices[nval:]), Subset(ds_val, indices[:nval])
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_detection, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_detection, num_workers=0)
    model = GridDetector(grid=grid).to(device); opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4); sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=.5)
    writer = SummaryWriter("runs/augle"); out = Path("models"); out.mkdir(exist_ok=True); history=[]; best=float("inf"); stale=0
    for epoch in range(args.epochs):
        model.train(); tl=[]
        for images, targets in train_dl:
            images=images.to(device); opt.zero_grad(set_to_none=True); loss=detection_loss(model(images), targets, model.grid, args.size, device); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step(); tl.append(loss.item())
        model.eval(); vl=[]; eval_rows=[]
        with torch.no_grad():
            for images, targets in val_dl:
                output=model(images.to(device)); vl.append(detection_loss(output, targets, model.grid, args.size, device).item()); eval_rows.append(evaluate_detection(output,targets,model.grid,args.size))
        tr, va = sum(tl)/max(1,len(tl)), sum(vl)/max(1,len(vl)); precision=sum(r["precision"] for r in eval_rows)/max(1,len(eval_rows)); recall=sum(r["recall"] for r in eval_rows)/max(1,len(eval_rows)); sched.step(va); history.append({"epoch":epoch+1,"train_loss":tr,"val_loss":va,"precision":precision,"recall":recall,"iou_threshold":.5,"lr":opt.param_groups[0]["lr"]}); writer.add_scalar("loss/train",tr,epoch); writer.add_scalar("loss/validation",va,epoch); writer.add_scalar("metrics/precision",precision,epoch); writer.add_scalar("metrics/recall",recall,epoch)
        sample, _ = ds_train[0]; writer.add_image("sample/augmented_normalized", sample, epoch)
        print(json.dumps(history[-1]))
        if va < best:
            best, stale=va,0; torch.save({"epoch":epoch+1,"model":model.state_dict(),"optimizer":opt.state_dict(),"val_loss":va},out/"best.pt")
        else: stale += 1
        if stale >= args.patience: break
    Path("metrics.json").write_text(json.dumps(history,indent=2),encoding="utf-8"); writer.close()


if __name__ == "__main__": main()
