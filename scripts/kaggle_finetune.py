#!/usr/bin/env python3
"""Corrective fine-tuning. No training unless explicitly invoked with --train."""
import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Works inside the repository or when the two files are uploaded side by side.
local_decoder = Path(__file__).resolve().parent.parent / 'src' / 'glassseg'
if local_decoder.is_dir():
    sys.path.insert(0, str(local_decoder))
from mask_utils import decode_mask, extract_ground_truth

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EXT = {'.jpg', '.jpeg', '.png'}

def pairs_at(folder):
    images, masks = folder / 'images', folder / 'masks'
    if not images.is_dir() or not masks.is_dir():
        raise FileNotFoundError(f'Expected images/ and masks/ under {folder}')
    pairs = []
    for p in sorted(images.iterdir()):
        if p.suffix.lower() not in EXT:
            continue
        m = masks / f'{p.stem}_mask.png'
        if not m.is_file():
            raise FileNotFoundError(m)
        pairs.append((p, m))
    if len({p.stem for p, _ in pairs}) != len(pairs):
        raise ValueError(f'Duplicate image identifiers in {folder}')
    return pairs

def dataset_pairs(root):
    train = root / 'train'
    if (train / 'images').is_dir():
        tr = pairs_at(train)
    else:
        tr = pairs_at(train / 'easy') + pairs_at(train / 'hard')
    val = root / 'validation'
    if not val.is_dir():
        val = root / 'val'
    easy, hard = pairs_at(val / 'easy'), pairs_at(val / 'hard')
    counts = (len(tr), len(easy), len(hard))
    if counts != (5000, 788, 212):
        raise ValueError(f'Expected train/val-easy/val-hard=(5000,788,212), got {counts}')
    a = {p.stem for p, _ in tr}
    b = {p.stem for p, _ in easy + hard}
    if len(a) != len(tr) or len(b) != len(easy + hard) or a & b:
        raise ValueError('Duplicate IDs or train/validation ID overlap; inspect dataset before training')
    # Exclude the independently verified empty training annotation.
    for pair in tr[:]:
        if pair[1].name == '470_mask.png':
            raw = cv2.imread(str(pair[1]), cv2.IMREAD_UNCHANGED)
            if not decode_mask(raw).any():
                tr.remove(pair)
                print('Excluded empty training mask: 470_mask.png')

    return {'train': tr, 'val_easy': easy, 'val_hard': hard}

def read_pair(pair, orientation):
    p, m = pair
    image = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(p)
    gt = extract_ground_truth(m, p.name, image.shape[:2], orientation)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), gt

def preflight(splits, orientation):
    for name, pairs in splits.items():
        empty = 0
        for i, pair in enumerate(pairs, 1):
            _, mask = read_pair(pair, orientation)
            empty += int(not mask.any())
            if i % 500 == 0:
                print(f'{name}: checked {i}/{len(pairs)}', flush=True)
        print(f'{name}: {len(pairs)} valid pairs, {empty} empty GT', flush=True)
        if empty:
            raise ValueError(f'Unexpected empty transparent-object labels in {name}; inspect before training')

def self_test():
    # Independently exercise grayscale, RGB/BGR, alpha, orientation, and palette rejection.
    for v in (1, 255):
        assert decode_mask(np.array([[0, v]], dtype=np.uint8)).tolist() == [[0, 1]]
    pixels = np.array([[[0,0,0], [0,0,255], [255,0,0], [255,255,255]]], dtype=np.uint8)
    assert decode_mask(pixels).tolist() == [[0,1,1,1]]
    rgba = np.concatenate([pixels, np.full((1,4,1),255,dtype=np.uint8)], axis=2)
    assert decode_mask(rgba).tolist() == [[0,1,1,1]]
    try:
        decode_mask(np.array([[[0,255,0]]], dtype=np.uint8))
    except ValueError:
        pass
    else:
        raise AssertionError('Unknown palette accepted')
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'mask.png'
        m = np.zeros((4,8,3), dtype=np.uint8); m[0,1] = (0,0,255)
        assert cv2.imwrite(str(p), m)
        rotated = extract_ground_truth(p, '150.png', (8,4))
        assert rotated.shape == (8,4) and rotated[1,3] == 1 and rotated.sum() == 1
        assert extract_ground_truth(p, '150.png', (4,8))[0,1] == 1
        assert extract_ground_truth(p, '150.png').shape == (8,4)
        assert extract_ground_truth(p, '151.png', (4,8))[0,1] == 1
    # Validate global metric arithmetic on known totals.
    assert abs(metrics(2,1,1,6)['glass_iou'] - 0.5) < 1e-12
    print('Self-tests passed: mask palette, alpha, grayscale, rotation, stem, and metric arithmetic.')

def metrics(tp, fp, fn, tn):
    def div(a,b): return a/b if b else None
    fg, bg = div(tp,tp+fp+fn), div(tn,tn+fp+fn)
    return dict(glass_iou=fg, background_iou=bg,
                mean_iou=(fg+bg)/2 if fg is not None and bg is not None else None,
                dice=div(2*tp,2*tp+fp+fn), precision=div(tp,tp+fp),
                recall=div(tp,tp+fn), pixel_accuracy=div(tp+tn,tp+tn+fp+fn))

def run(args, splits):
    import torch
    import torch.nn as nn
    import segmentation_models_pytorch as smp
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    from torch.utils.data import DataLoader, Dataset
    from tqdm.auto import tqdm

    if args.train and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for training; use --preflight or --smoke locally')
    device = torch.device('cuda' if args.train else 'cpu')
    if device.type == 'cpu': torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type == 'cuda': torch.cuda.manual_seed_all(args.seed)
    cv2.setNumThreads(0)
    print('Versions:', torch.__version__, smp.__version__, A.__version__, cv2.__version__)
    val_tf = A.Compose([A.Resize(512,512, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST), A.Normalize(mean=MEAN,std=STD), ToTensorV2()])
    train_tf = A.Compose([A.Resize(512,512, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST), A.HorizontalFlip(p=.5), A.RandomBrightnessContrast(brightness_limit=.15,contrast_limit=.15,p=.3), A.ShiftScaleRotate(shift_limit=.05,scale_limit=.10,rotate_limit=10,border_mode=cv2.BORDER_CONSTANT,mask_interpolation=cv2.INTER_NEAREST,p=.3), A.Normalize(mean=MEAN,std=STD), ToTensorV2()])
    class GlassDataset(Dataset):
        def __init__(self, pairs, tf): self.pairs, self.tf = pairs, tf
        def __len__(self): return len(self.pairs)
        def __getitem__(self, i):
            img, gt = read_pair(self.pairs[i], args.orientation)
            t = self.tf(image=img, mask=gt)
            return t['image'], t['mask'].long()
    model = smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights=None,in_channels=3,classes=2)
    ckpt = torch.load(args.checkpoint_path,map_location='cpu',weights_only=True)
    sd = ckpt.get('model_state_dict', ckpt)
    if 'epoch' in ckpt and ckpt['epoch'] != 28:
        raise ValueError(f'Expected original epoch 28, got {ckpt["epoch"]}')
    model.load_state_dict(sd,strict=True)
    del sd, ckpt
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    val_pairs = splits['val_easy'] + splits['val_hard']
    val_ds = GlassDataset(val_pairs,val_tf)
    if args.smoke:
        model.eval()
        with torch.inference_mode():
            x,y = next(iter(DataLoader(val_ds,batch_size=2)))
            z = model(x.to(device)); y=y.to(device)
            loss = criterion(z,y)
            assert z.shape == (2,2,512,512) and y.shape == (2,512,512)
            assert torch.isfinite(z).all() and torch.isfinite(loss)
            assert y.dtype == torch.long and y.min() >= 0 and y.max() <= 1
            print(f'Smoke test passed: logits={tuple(z.shape)}, masks={tuple(y.shape)}, loss={loss.item():.5f}')
        if not args.train: return
    if not args.train: return
    train_loader = DataLoader(GlassDataset(splits['train'],train_tf),batch_size=args.batch_size,shuffle=True,num_workers=args.workers,pin_memory=True,drop_last=False)
    val_loader = DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=True)
    if len(splits['train']) % args.batch_size == 1:
        raise ValueError('Training would have a singleton batch; choose another batch size for BatchNorm')
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=1e-6)
    def epoch_pass(loader, training):
        model.train(training)
        counts = torch.zeros(4,dtype=torch.int64,device=device)
        loss_total, n, empty = 0.,0,0
        with torch.set_grad_enabled(training):
            for x,y in tqdm(loader,desc='Train' if training else 'Validation'):
                x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
                if training: optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    z=model(x); loss=criterion(z,y)
                if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
                if training:
                    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                with torch.no_grad():
                    p=z.argmax(1)==1; g=y==1
                    counts += torch.stack([(p&g).sum(),(p&~g).sum(),(~p&g).sum(),(~p&~g).sum()])
                    empty += int((~p.flatten(1).any(1)).sum().item())
                    loss_total += loss.item()*x.shape[0]; n+=x.shape[0]
        result=metrics(*counts.cpu().tolist()); result.update(loss=loss_total/n,images=n,empty_predictions=empty)
        return result
    out=Path(args.output_dir)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Use a fresh output directory: {out}')
    cp=out/'checkpoints'; cp.mkdir(parents=True)
    def save(path,obj):
        temp=path.with_suffix('.tmp'); torch.save(obj,temp); temp.replace(path)
    def state(epoch, val):
        return dict(epoch=epoch,source_epoch=28,model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),scaler_state_dict=scaler.state_dict(),scheduler_state_dict=scheduler.state_dict(),val_metrics=val,best_iou=best)
    initial=epoch_pass(val_loader,False); best=initial['glass_iou']
    if best is None: raise RuntimeError('No validation foreground union')
    hist={'config':vars(args),'initial_validation':initial,'epochs':[],'best_epoch':0}
    print('Corrected initial validation:',json.dumps(initial),flush=True)
    save(cp/'best_model.pth',state(0,initial))
    def write_history():
        p=out/'training_history.json'; tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(hist,indent=2)); tmp.replace(p)
    write_history()
    for epoch in range(1,args.epochs+1):
        tr=epoch_pass(train_loader,True); va=epoch_pass(val_loader,False); scheduler.step()
        hist['epochs'].append(dict(epoch=epoch,train=tr,validation=va))
        if va['glass_iou'] is not None and va['glass_iou']>best:
            best=va['glass_iou']; hist['best_epoch']=epoch; save(cp/'best_model.pth',state(epoch,va))
        save(cp/'last_checkpoint.pth',state(epoch,va)); write_history()
        print(json.dumps(hist['epochs'][-1]),flush=True)
    print(f'Best corrected validation Glass IoU: {best:.6f}, fine-tuning epoch {hist["best_epoch"]}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset_path','--dataset-path',default='data/raw/trans10k')
    p.add_argument('--checkpoint_path','--checkpoint-path',default='outputs/kaggle_final/checkpoints/deeplabv3plus/best_model.pth')
    p.add_argument('--output_dir','--output-dir',default='/kaggle/working/glassseg_corrected')
    p.add_argument('--orientation',choices=['auto','raw','corrected'],default='auto')
    p.add_argument('--epochs',type=int,default=5); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--workers',type=int,default=2); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--self-test',action='store_true'); p.add_argument('--preflight',action='store_true'); p.add_argument('--smoke',action='store_true'); p.add_argument('--train',action='store_true')
    args=p.parse_args()
    if not any((args.self_test,args.preflight,args.smoke,args.train)): p.error('Specify --self-test, --preflight, --smoke or --train')
    if args.epochs<1 or args.batch_size<2 or args.lr<=0 or args.workers<0: p.error('Invalid training configuration')
    if args.self_test: self_test()
    if not any((args.preflight,args.smoke,args.train)): return
    splits=dataset_pairs(Path(args.dataset_path))
    print('Split counts:',{k:len(v) for k,v in splits.items()},flush=True)
    if args.preflight or args.train: preflight(splits,args.orientation)
    if args.smoke or args.train: run(args,splits)

if __name__=='__main__': main()
