# CELL B19 — MODEL B LOSS-CURVE RERUN. Run after C05 finishes.
"""One Kaggle cell. Requires corrected chunks and saved model_b_history outputs."""
def train_neural_history():
    """Full-data frozen-embedding experiment; run in Kaggle after restoring 30 chunks."""
    import json
    import random
    from pathlib import Path
    
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error
    from torch import nn
    
    ROOT = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
    CHUNKS = Path('/kaggle/input/datasets/omarbinh/corrected-chunks')
    OUT = Path('/kaggle/working/model_b_loss_rerun')
    OUT.mkdir(exist_ok=True)
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert device.type == 'cuda', 'Enable a Kaggle GPU before running this training cell.'
    print('NEURAL_HISTORY_DEVICE', device, flush=True)
    history_path = Path('/kaggle/working/model_b_history/history_features.npy')
    assert history_path.exists(), 'Restore model_b_history outputs first.'
    
    main = pd.read_parquet(ROOT/'examples.parquet', columns=['sample_id','model_id','response_tokens','length_class','split'])
    num = pd.read_parquet(ROOT/'numeric_features.parquet')
    assert np.array_equal(main.sample_id.to_numpy(), num.sample_id.to_numpy())
    files = sorted(CHUNKS.glob('chunk_*.npz'))
    assert len(files) == 30, f'Need all 30 corrected chunks; found {len(files)}'
    n = len(main)
    vectors = np.empty((n, 768), dtype=np.float32)
    cursor = 0
    for path in files:
        first, last = map(int, path.stem.split('_')[1:])
        assert first == cursor and last <= n
        with np.load(path) as z:
            assert np.array_equal(z['sample_ids'].astype(str), main.sample_id.iloc[first:last].to_numpy())
            vectors[first:last] = z['embeddings']
        cursor = last
    assert cursor == n and np.isfinite(vectors).all()
    
    train = np.flatnonzero(main.split.to_numpy() == 'train')
    valid = np.flatnonzero(main.split.to_numpy() == 'validation')
    assert len(train) and len(valid)
    assert not np.any(main.split.iloc[valid].eq('test'))
    columns = [c for c in num.columns if c != 'sample_id']
    numeric = num[columns].to_numpy(dtype=np.float32)
    # Nonnegative count features have wide tails; compression stabilizes the input.
    assert (numeric >= 0).all()
    numeric = np.log1p(numeric)
    mean = numeric[train].mean(axis=0)
    std = numeric[train].std(axis=0)
    std[std < 1e-6] = 1
    numeric = np.clip((numeric - mean) / std, -10, 10)
    model_names = sorted(main.model_id.iloc[train].unique())
    model_index = {name: i for i, name in enumerate(model_names)}
    model_onehot = np.zeros((n, len(model_names)), dtype=np.float32)
    for i, name in enumerate(main.model_id):
        if name in model_index:
            model_onehot[i, model_index[name]] = 1
    features = np.concatenate([vectors, numeric, model_onehot], axis=1)
    del vectors, numeric, model_onehot
    labels = main.length_class.to_numpy(dtype=np.int64)
    tokens = main.response_tokens.to_numpy(dtype=np.float32)
    assert np.isfinite(features).all() and (tokens > 0).all()
    
    
    extra = np.load(history_path)
    assert extra.shape == (n, 8) and np.isfinite(extra).all() and (extra >= 0).all()
    extra = np.log1p(extra)
    extra_mean, extra_std = extra[train].mean(0), extra[train].std(0)
    extra_std[extra_std < 1e-6] = 1
    extra = np.clip((extra-extra_mean)/extra_std, -10, 10)
    features = np.concatenate([features, extra], axis=1)
    del extra
    np.savez(OUT/'history_scaler.npz', mean=extra_mean, std=extra_std)
    (OUT/'history_feature_spec.json').write_text(
        history_path.with_name('feature_spec.json').read_text())
    print('NEURAL_HISTORY_FEATURES', features.shape, flush=True)
    
    class Net(nn.Module):
        def __init__(self, size):
            super().__init__()
            self.body = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 512), nn.GELU(),
                                      nn.Dropout(0.2), nn.Linear(512, 256), nn.GELU(),
                                      nn.Dropout(0.1))
            self.cls = nn.Linear(256, 3)
            self.log_tokens = nn.Linear(256, 1)
    
        def forward(self, x):
            z = self.body(x)
            return self.cls(z), self.log_tokens(z).squeeze(-1)
    
    net = Net(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-3)
    counts = np.bincount(labels[train], minlength=3)
    # Cap rare-class emphasis to avoid destroying the common classes.
    weights = np.sqrt(counts.sum() / (3 * counts))
    weights /= weights.mean()
    weights = np.minimum(weights, 8)
    ce = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    huber = nn.SmoothL1Loss()
    history = []
    best_f1 = -1
    patience = 0
    batch_size = 2048
    last = OUT/'last.pt'
    start_epoch = 1
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        net.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        best_f1 = saved['best_f1']
        patience = saved['patience']
        start_epoch = saved['epoch'] + 1
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
        print('RESUMING_FROM_EPOCH', saved['epoch'], flush=True)
    
    def assess():
        net.eval()
        pred_class, pred_tokens = [], []
        with torch.inference_mode():
            for batch in np.array_split(valid, max(1, (len(valid)+batch_size-1)//batch_size)):
                x = torch.from_numpy(features[batch]).to(device)
                logits, log_count = net(x)
                pred_class.append(logits.argmax(1).cpu().numpy())
                # No arbitrary exp(16) ceiling: cap at the maximum observed training count.
                pred_tokens.append(torch.expm1(log_count.clamp(0, np.log1p(tokens[train].max()))).cpu().numpy())
        pc = np.concatenate(pred_class)
        pt = np.concatenate(pred_tokens)
        yt = tokens[valid]
        return {
            'accuracy': float(np.mean(pc == labels[valid])),
            'macro_f1': float(f1_score(labels[valid], pc, average='macro', zero_division=0)),
            'class_f1': f1_score(labels[valid], pc, labels=[0,1,2], average=None, zero_division=0).tolist(),
            'token_mae': float(mean_absolute_error(yt, pt)),
            'token_rmse': float(np.sqrt(mean_squared_error(yt, pt))),
            'predictions_over_10000': int(np.sum(pt > 10000)),
        }
    
    def mean_loss(indices):
        net.eval()
        total = 0.0
        with torch.inference_mode():
            for offset in range(0, len(indices), batch_size):
                idx = indices[offset:offset+batch_size]
                xb = torch.from_numpy(features[idx]).to(device)
                yc = torch.from_numpy(labels[idx]).to(device)
                yr = torch.from_numpy(np.log1p(tokens[idx])).to(device)
                logits, logcount = net(xb)
                value = ce(logits, yc) + 0.25 * huber(logcount, yr)
                total += float(value.item()) * len(idx)
        return total / len(indices)

    for epoch in range(start_epoch, 21) if patience < 4 else []:
        net.train()
        shuffled = np.random.permutation(train)
        for offset in range(0, len(shuffled), batch_size):
            idx = shuffled[offset:offset+batch_size]
            x = torch.from_numpy(features[idx]).to(device)
            yc = torch.from_numpy(labels[idx]).to(device)
            yr = torch.from_numpy(np.log1p(tokens[idx])).to(device)
            logits, log_count = net(x)
            loss = ce(logits, yc) + 0.25 * huber(log_count, yr)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        metrics = assess()
        metrics['train_loss_eval_mode'] = mean_loss(train)
        metrics['validation_loss_eval_mode'] = mean_loss(valid)
        metrics['learning_rate'] = optimizer.param_groups[0]['lr']
        metrics['epoch'] = epoch
        history.append(metrics)
        (OUT/'history.json').write_text(json.dumps(history, indent=2))
        print('epoch', epoch, 'accuracy', round(metrics['accuracy'],4),
              'macro_f1', round(metrics['macro_f1'],4),
              'class_f1', [round(v,4) for v in metrics['class_f1']],
              'MAE', round(metrics['token_mae'],2), 'RMSE', round(metrics['token_rmse'],2), flush=True)
        if metrics['macro_f1'] > best_f1 + 1e-4:
            best_f1 = metrics['macro_f1']
            patience = 0
            torch.save({'state_dict':net.state_dict(),'feature_columns':columns,
                        'model_names':model_names,'numeric_mean':mean,'numeric_std':std,
                        'epoch':epoch,'metrics':metrics}, OUT/'best.pt')
        else:
            patience += 1
        checkpoint = {'state_dict':net.state_dict(),'optimizer':optimizer.state_dict(),
                      'history':history,'best_f1':best_f1,'patience':patience,'epoch':epoch,
                      'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                      'cuda_rng':torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}
        torch.save(checkpoint, OUT/'last.tmp.pt')
        (OUT/'last.tmp.pt').replace(last)
        if patience >= 4:
            break
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    e = [row['epoch'] for row in history]
    fig, ax = plt.subplots(figsize=(8,5), dpi=160)
    ax.plot(e,[row['train_loss_eval_mode'] for row in history],marker='o',label='Train loss')
    ax.plot(e,[row['validation_loss_eval_mode'] for row in history],marker='o',label='Validation loss')
    ax.set(xlabel='Epoch',ylabel='Weighted CE + 0.25 token Huber',title='Model B rerun: train vs validation loss')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(OUT/'train_validation_loss.png');plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4), dpi=160)
    ax.plot(e,[row['learning_rate'] for row in history],marker='o')
    ax.set(xlabel='Epoch',ylabel='Learning rate',title='Model B rerun: learning rate')
    ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(OUT/'learning_rate.png');plt.close(fig)
    print('B19_LOSS_CURVES_COMPLETE',json.dumps(history),flush=True)
    print('EXPERIMENT_COMPLETE', 'best_macro_f1', round(best_f1,4), flush=True)
    
    best_checkpoint = torch.load(OUT/'best.pt', map_location=device, weights_only=False)
    net.load_state_dict(best_checkpoint['state_dict'])
    net.eval()
    prob_parts = []
    with torch.inference_mode():
        for offset in range(0, len(valid), batch_size):
            idx = valid[offset:offset+batch_size]
            logits, _ = net(torch.from_numpy(features[idx]).to(device))
            prob_parts.append(logits.softmax(1).cpu().numpy())
    probabilities = np.concatenate(prob_parts)
    np.savez_compressed(OUT/'validation_predictions.npz',
        sample_ids=main.sample_id.iloc[valid].to_numpy(dtype=str),
        labels=labels[valid], probabilities=probabilities)
    final = assess()
    final['best_epoch'] = best_checkpoint['epoch']
    final['comparison'] = 'Full validation default predictions; history LightGBM default macro F1 was 0.609631.'
    (OUT/'metrics.json').write_text(json.dumps(final, indent=2))
    print('NEURAL_HISTORY_COMPLETE', json.dumps(final), flush=True)

train_neural_history()
