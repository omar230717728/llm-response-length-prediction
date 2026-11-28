"""Train and validate Model B on all frozen embeddings after extraction."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

DATA = Path('/kaggle/input/datasets/omarbinh/dataset-and-chunks')
CHUNKS = Path('/kaggle/working/model_b_corrected_chunks')
OUT = Path('/kaggle/working/model_b_training')
OUT.mkdir(exist_ok=True)

main = pd.read_parquet(DATA/'examples.parquet', columns=['sample_id','model_id','response_tokens','length_class','split'])
num = pd.read_parquet(DATA/'numeric_features.parquet')
assert np.array_equal(main.sample_id.to_numpy(), num.sample_id.to_numpy())
numeric_columns = [c for c in num if c != 'sample_id']
numeric = num[numeric_columns].to_numpy(dtype='float32')
model_names = sorted(main.loc[main.split.eq('train'), 'model_id'].unique())
model_number = {name: i for i, name in enumerate(model_names)}
onehot = np.zeros((len(main), len(model_names)), dtype='float32')
for i, name in enumerate(main.model_id):
    if name in model_number: onehot[i, model_number[name]] = 1
labels = main.length_class.to_numpy(dtype='int64')
targets = main.response_tokens.to_numpy(dtype='float32')
partitions = main.split.to_numpy()
train_counts = np.bincount(labels[partitions == 'train'], minlength=3)
class_weights = train_counts.sum() / (3 * train_counts)
files = sorted(CHUNKS.glob('chunk_*.npz'))
assert len(files) == 30, f'Expected 30 corrected chunks, got {len(files)}'

def blocks():
    for path in files:
        first, last = map(int, path.stem.split('_')[1:])
        with np.load(path) as z:
            ids = z['sample_ids'].astype(str)
            assert np.array_equal(ids, main.sample_id.iloc[first:last].to_numpy())
            vectors = z['embeddings'].astype('float32')
        assert vectors.shape == (last-first, 768) and np.isfinite(vectors).all()
        yield first, last, vectors

assert sum(end-start for start, end, _ in blocks()) == len(main)

def evaluate(variant, scaler, classifier, balanced_classifier, regressor):
    sample_ids, actual_tokens, actual_classes = [], [], []
    plain_classes, balanced_classes, token_predictions = [], [], []
    for start, end, vectors in blocks():
        validation = partitions[start:end] == 'validation'
        if not validation.any():
            continue
        x = vectors if variant.startswith('B1') else np.concatenate(
            (vectors, numeric[start:end], onehot[start:end]), axis=1
        )
        x = scaler.transform(x[validation])
        sample_ids.append(main.sample_id.iloc[start:end].to_numpy()[validation])
        actual_tokens.append(targets[start:end][validation])
        actual_classes.append(labels[start:end][validation])
        plain_classes.append(classifier.predict(x))
        balanced_classes.append(balanced_classifier.predict(x))
        token_predictions.append(np.maximum(0, np.expm1(np.clip(regressor.predict(x), 0, 16))))
    ids = np.concatenate(sample_ids)
    yt, yc = np.concatenate(actual_tokens), np.concatenate(actual_classes)
    pc, bc = np.concatenate(plain_classes), np.concatenate(balanced_classes)
    pr = np.concatenate(token_predictions)
    plain_f1 = float(f1_score(yc, pc, average='macro', zero_division=0))
    balanced_f1 = float(f1_score(yc, bc, average='macro', zero_division=0))
    selected = 'balanced' if balanced_f1 > plain_f1 else 'unweighted'
    chosen = bc if selected == 'balanced' else pc
    metrics = {
        'validation_accuracy': float(np.mean(yc == chosen)),
        'validation_macro_f1': max(plain_f1, balanced_f1),
        'validation_class_f1': [float(v) for v in f1_score(
            yc, chosen, labels=[0, 1, 2], average=None, zero_division=0
        )],
        'unweighted_macro_f1': plain_f1,
        'balanced_macro_f1': balanced_f1,
        'selected_classification_loss': selected,
        'validation_mae': float(mean_absolute_error(yt, pr)),
        'validation_rmse': float(np.sqrt(mean_squared_error(yt, pr))),
        'validation_r2': float(r2_score(yt, pr)),
    }
    predictions = pd.DataFrame({
        'sample_id': ids, 'actual_tokens': yt, 'actual_class': yc,
        'predicted_tokens': pr, 'predicted_class': pc,
        'predicted_class_balanced': bc,
    })
    return metrics, predictions


results = {}
history = {}
for variant in ('B1_embedding', 'B2_embedding_metadata'):
    scaler = StandardScaler()
    for start, end, vectors in blocks():
        x = vectors if variant.startswith('B1') else np.concatenate((vectors, numeric[start:end], onehot[start:end]), axis=1)
        train = partitions[start:end] == 'train'
        if train.any(): scaler.partial_fit(x[train])
    classifier = SGDClassifier(loss='log_loss', alpha=1e-4, random_state=42)
    balanced_classifier = SGDClassifier(loss='log_loss', alpha=1e-4, random_state=42)
    regressor = SGDRegressor(loss='huber', alpha=1e-4, random_state=42)
    history[variant] = []
    for epoch in range(3):
        for start, end, vectors in blocks():
            x = vectors if variant.startswith('B1') else np.concatenate((vectors, numeric[start:end], onehot[start:end]), axis=1)
            train = partitions[start:end] == 'train'
            if not train.any(): continue
            xt = scaler.transform(x[train])
            classifier.partial_fit(xt, labels[start:end][train], classes=np.array([0,1,2]))
            balanced_classifier.partial_fit(xt, labels[start:end][train], classes=np.array([0,1,2]),
                                            sample_weight=class_weights[labels[start:end][train]])
            regressor.partial_fit(xt, np.log1p(targets[start:end][train]))
        metrics, predictions = evaluate(variant, scaler, classifier, balanced_classifier, regressor)
        metrics['epoch'] = epoch + 1
        history[variant].append(metrics)
        (OUT/'epoch_metrics.json').write_text(json.dumps(history, indent=2))
        joblib.dump({'scaler':scaler,'classifier':classifier,'balanced_classifier':balanced_classifier,
                     'regressor':regressor,'numeric_columns':numeric_columns,'model_names':model_names,
                     'completed_epoch':epoch + 1}, OUT/f'{variant}.joblib')
        print(variant, 'epoch', epoch+1, 'accuracy', round(metrics['validation_accuracy'], 4),
              'macro_F1', round(metrics['validation_macro_f1'], 4),
              'MAE', round(metrics['validation_mae'], 2),
              'RMSE', round(metrics['validation_rmse'], 2), flush=True)
        if epoch == 2:
            results[variant] = metrics
            predictions.to_parquet(OUT/f'{variant}_validation_predictions.parquet', index=False)
            (OUT/'validation_metrics.json').write_text(json.dumps(results,indent=2))
print('TRAINING_COMPLETE')
