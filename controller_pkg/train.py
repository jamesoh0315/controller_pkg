
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controller_pkg import preprocess as pp 

CLASSES = ['left', 'straight', 'right']
LEFT, STRAIGHT, RIGHT = 0, 1, 2
## Angular Velocity of below 0.1 would be considered straight
ANG_THRESHOLD = 0.1                    
MODEL_DIR = Path(__file__).resolve().parent / 'model'


def label_of(ang):
    if ang > ANG_THRESHOLD:
        return LEFT  
    if ang < -ANG_THRESHOLD:
        return RIGHT
    return STRAIGHT


def load_runs(data_root, skip_after_resume, drop_pivots):
    
    X, y, groups, metas = [], [], [], {}
    dropped = Counter()
    run_dirs = sorted(p.parent for p in Path(data_root).expanduser()
                      .glob('run_*/data.csv'))
    if not run_dirs:
        sys.exit(f'No run_*/data.csv under {data_root}')
    for run in run_dirs:
        meta_path = run / 'meta.json'
        metas[run.name] = (json.loads(meta_path.read_text())
                           if meta_path.exists() else {})
        with open(run / 'data.csv') as f:
            for row in csv.DictReader(f):
                lin = float(row['linear_x'])
                ang = float(row['angular_z'])

                ## Filter runs
                if lin < 0:
                    dropped['reversing'] += 1
                    continue
                if lin == 0 and abs(ang) <= ANG_THRESHOLD:
                    dropped['stopped'] += 1
                    continue
                if lin == 0 and drop_pivots:
                    dropped['pivot'] += 1
                    continue
                if int(row['since_resume']) < skip_after_resume:
                    dropped['after_resume'] += 1
                    continue
                img = cv2.imread(str(run / 'raw' / f"{row['frame']}.jpg"))
                if img is None:
                    dropped['unreadable'] += 1
                    continue
                ## Stored as uint8 (4x smaller than float32); built from
                ## preprocess() so it can never drift from the driving node.
                X.append(np.rint(pp.preprocess(img) * 255).astype(np.uint8))
                y.append(label_of(ang))
                groups.append(f"{run.name}/{row['segment']}")
    print(f'Loaded {len(X)} frames from {len(run_dirs)} run(s); '
          f'dropped {dict(dropped)}')
    return np.stack(X), np.array(y, dtype=np.int64), np.array(groups), metas


def split_by_segment(y, groups, val_frac, seed):

    ## randomly assigns frames as a training data vs validation data
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    sizes = Counter(groups)
    val, n = set(), 0
    for g in uniq:
        if n >= val_frac * len(y):
            break
        val.add(g)
        n += sizes[g]
    is_val = np.isin(groups, list(val))
    return ~is_val, is_val


def to_float(x_uint8):
    """uint8 frames -> float32 in [0, 1], identical to preprocess() output."""
    return x_uint8.astype(np.float32) / 255.0


def limit_threads(n):
    """Leave cores free for the desktop (and Gazebo, if it is running)."""
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(n)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError as e:
        print(f'WARNING: could not limit TensorFlow threads: {e}')


def class_counts(y):
    return [int((y == c).sum()) for c in range(len(CLASSES))]


def class_weights(y, flip):
    counts = np.array(class_counts(y), dtype=np.float64)
    ## flipping makes left and right equally common on average
    if flip:  
        counts[LEFT] = counts[RIGHT] = (counts[LEFT] + counts[RIGHT]) / 2
    counts = np.maximum(counts, 1)
    ## Normalize weights of classes (left straight or right) based on rarity
    w = counts.sum() / (len(counts) * counts)
    return w.astype(np.float32)


def build_model(keras):
    from keras import layers
    model = keras.Sequential([
        keras.Input((pp.IMG_H, pp.IMG_W, 3)),
        ## 16 filters
        layers.Conv2D(16, 5, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        ## 32 filters
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.MaxPooling2D(2),
        ## flatten to a vector
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(len(CLASSES), activation='softmax'),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy',
                  weighted_metrics=['accuracy'])
    return model


def make_batches(keras, X, y, w, batch, flip, seed):
    class Batches(keras.utils.PyDataset):
        def __init__(self):
            super().__init__()
            self.rng = np.random.default_rng(seed)
            self.order = self.rng.permutation(len(y))

        def __len__(self):
            return int(np.ceil(len(y) / batch))

        def __getitem__(self, i):
            idx = self.order[i * batch:(i + 1) * batch]
            xb, yb = to_float(X[idx]), y[idx].copy()   # X is uint8
            if flip:
                ## Randomly flips images; Original and flipped image can double data; also network can't memorize images
                m = self.rng.random(len(idx)) < 0.5
                xb[m] = xb[m, :, ::-1]          # mirror horizontally
                yb[m] = 2 - yb[m]               # left <-> right, straight stays
            return xb, yb, w[yb]

        def on_epoch_end(self):
            self.rng.shuffle(self.order)

    return Batches()


def report(model, X, y):
    ## Initial Predictions
    pred = model.predict(X, verbose=0).argmax(axis=1)

    ## confusion matrix initialization
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    print('\nValidation confusion matrix (rows = true, cols = predicted):')
    print(' ' * 10 + ''.join(f'{c:>10}' for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f'{c:>10}' + ''.join(f'{v:>10}' for v in cm[i]))
    ## Accuracies for each class
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    print('recall: ' + '  '.join(f'{c} {r:.2f}' for c, r in zip(CLASSES, recall)))
    swaps = cm[LEFT, RIGHT] + cm[RIGHT, LEFT]
    print(f'left<->right swaps (the dangerous error): {swaps} '
          f'of {len(y)} ({100 * swaps / max(len(y), 1):.1f} %)')
    return cm, recall


def main():

    ## Base settings / preferences
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='~/datasets')
    ap.add_argument('--out', default=str(MODEL_DIR / 'lane_model.keras'))
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--skip-after-resume', type=int, default=3)
    ap.add_argument('--drop-pivots', action='store_true')
    ap.add_argument('--no-flip', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=3,
                    help='TensorFlow CPU threads (default 3 of 4 cores)')
    args = ap.parse_args()
    flip = not args.no_flip
    try:
        os.nice(10)   # lower priority so the desktop stays responsive
    except OSError:
        pass

    X, y, groups, metas = load_runs(args.data, args.skip_after_resume,
                                    args.drop_pivots)

    speeds = {(m.get('lin_speed'), m.get('ang_speed')) for m in metas.values()}
    if len(speeds) > 1:
        print(f'WARNING: runs were recorded at different speeds {speeds}. '
              'Labels mean different things at different speeds.')
    lin_speed, ang_speed = sorted(speeds, key=str)[0]

    ## Split into training and validation segments
    tr, va = split_by_segment(y, groups, args.val_frac, args.seed)
    print(f'train {tr.sum()} frames / {len(set(groups[tr]))} segments, '
          f'class counts {dict(zip(CLASSES, class_counts(y[tr])))}')
    print(f'val   {va.sum()} frames / {len(set(groups[va]))} segments, '
          f'class counts {dict(zip(CLASSES, class_counts(y[va]))) }')
    ## If validation data is less than 5% of total, recommend another try
    if min(class_counts(y[va])) < 0.05 * va.sum():
        print('WARNING: a class is nearly missing from validation; '
              'try another --seed.')

    ## Keep uint8 train frames; only validation (~20 %) is made float32 once.
    ## Drop the full array so it is not held in RAM twice.
    Xtr, ytr = X[tr], y[tr]
    Xva, yva = to_float(X[va]), y[va]
    del X

    limit_threads(args.threads)
    import keras
    keras.utils.set_random_seed(args.seed)
    w = class_weights(ytr, flip)
    print(f'class weights {dict(zip(CLASSES, np.round(w, 2)))}, flip={flip}')

    ## Train
    model = build_model(keras)
    model.summary()
    model.fit(
        make_batches(keras, Xtr, ytr, w, args.batch, flip, args.seed),
        validation_data=(Xva, yva, w[yva]),
        epochs=args.epochs,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=args.patience,
            restore_best_weights=True)],
        verbose=2)

    cm, recall = report(model, Xva, yva)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Save without optimizer state (~4 MB instead of ~13 MB); inference only.
    export = keras.models.clone_model(model)
    export.set_weights(model.get_weights())
    export.save(out)
    meta = {
        'classes': CLASSES, 'img_w': pp.IMG_W, 'img_h': pp.IMG_H,
        'crop_top': pp.CROP_TOP, 'lin_speed': lin_speed,
        'ang_speed': ang_speed, 'ang_threshold': ANG_THRESHOLD,
        'flip': flip, 'n_train': int(tr.sum()), 'n_val': int(va.sum()),
        'val_recall': dict(zip(CLASSES, np.round(recall, 3).tolist())),
        'confusion': cm.tolist(), 'runs': sorted(metas),
    }
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print(f'\nSaved {out} and {out.with_suffix(".json").name}')


if __name__ == '__main__':
    main()
