"""
data_preprocessing.py
Course sections 3–6:
  load center + steering, balance histogram, augment, preprocess, batch generator

preprocess_image MUST match TestSimulation.preProcessing exactly.
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_driving_data(data_dir='data'):
    """Load center-camera paths + steering only."""
    csv_path = os.path.join(data_dir, 'driving_log.csv')
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f'Missing {csv_path}. Put driving_log.csv and IMG/ under data/.'
        )

    df = pd.read_csv(csv_path, header=None)
    image_paths = []
    steering_angles = []

    for _, row in df.iterrows():
        center_name = os.path.basename(str(row[0]).strip())
        center_path = os.path.join(data_dir, 'IMG', center_name)
        if not os.path.isfile(center_path):
            continue
        try:
            angle = float(row[3])
        except (TypeError, ValueError):
            continue
        image_paths.append(center_path)
        steering_angles.append(angle)

    if not image_paths:
        raise RuntimeError('No valid center images found under data/IMG.')

    return image_paths, np.array(steering_angles, dtype=np.float32)


def plot_steering_histogram(steering_angles, title, save_path):
    plt.figure(figsize=(8, 5))
    plt.hist(steering_angles, bins=25, color='steelblue', edgecolor='black')
    plt.title(title)
    plt.xlabel('Steering angle')
    plt.ylabel('Count')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f'Saved histogram: {save_path}')


def balance_dataset(image_paths, steering_angles,
                    hist_before='steering_hist_before.png',
                    hist_after='steering_hist_after.png',
                    bins=25, samples_per_bin=400):
    """Cut the huge pile of near-zero steering so curves are not ignored."""
    image_paths = list(image_paths)
    steering_angles = np.asarray(steering_angles, dtype=np.float32)

    plot_steering_histogram(
        steering_angles, 'Steering angles (before balancing)', hist_before
    )

    hist, bin_edges = np.histogram(steering_angles, bins=bins)
    nonzero = hist[hist > 0]
    if len(nonzero):
        samples_per_bin = int(min(samples_per_bin, max(200, np.median(nonzero))))

    rng = np.random.RandomState(42)
    keep_idx = []
    for i in range(bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i < bins - 1:
            in_bin = np.where((steering_angles >= lo) & (steering_angles < hi))[0]
        else:
            in_bin = np.where((steering_angles >= lo) & (steering_angles <= hi))[0]
        if len(in_bin) == 0:
            continue
        if len(in_bin) > samples_per_bin:
            chosen = rng.choice(in_bin, size=samples_per_bin, replace=False)
            keep_idx.extend(chosen.tolist())
        else:
            keep_idx.extend(in_bin.tolist())

    keep_idx = np.array(keep_idx, dtype=np.int32)
    rng.shuffle(keep_idx)
    balanced_paths = [image_paths[i] for i in keep_idx]
    balanced_angles = steering_angles[keep_idx]

    plot_steering_histogram(
        balanced_angles, 'Steering angles (after balancing)', hist_after
    )
    print(f'Balanced dataset: {len(image_paths)} -> {len(balanced_paths)} samples')
    return balanced_paths, balanced_angles


def preprocess_image(img):
    """
    Same steps as TestSimulation.preProcessing:
    crop → YUV → blur → resize 200x66 → /255
    Input must be RGB.
    """
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255
    return img


def random_flip(img, steering):
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)
        steering = -steering
    return img, steering


def random_brightness(img):
    if np.random.rand() < 0.5:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * (0.4 + np.random.rand() * 0.8), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return img


def random_zoom(img):
    if np.random.rand() < 0.5:
        h, w = img.shape[:2]
        scale = 1.0 + np.random.uniform(-0.15, 0.15)
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        resized = cv2.resize(img, (nw, nh))
        if scale >= 1.0:
            y0, x0 = (nh - h) // 2, (nw - w) // 2
            img = resized[y0:y0 + h, x0:x0 + w]
        else:
            pad = np.zeros_like(img)
            y0, x0 = (h - nh) // 2, (w - nw) // 2
            pad[y0:y0 + nh, x0:x0 + nw] = resized
            img = pad
    return img


def random_pan(img):
    if np.random.rand() < 0.5:
        h, w = img.shape[:2]
        dx = int(np.random.uniform(-40, 40))
        dy = int(np.random.uniform(-15, 15))
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return img


def random_rotation(img):
    if np.random.rand() < 0.5:
        h, w = img.shape[:2]
        angle = np.random.uniform(-10, 10)
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return img


def augment_image(img, steering):
    img, steering = random_flip(img, steering)
    img = random_brightness(img)
    img = random_zoom(img)
    img = random_pan(img)
    img = random_rotation(img)
    return img, steering


def batch_generator(image_paths, steering_angles, batch_size=32, training=True):
    """Yield preprocessed batches. Augment only when training=True."""
    num_samples = len(image_paths)
    steering_angles = np.asarray(steering_angles, dtype=np.float32)

    while True:
        indices = np.random.permutation(num_samples)
        for offset in range(0, num_samples, batch_size):
            batch_indices = indices[offset:offset + batch_size]
            images = []
            angles = []

            for i in batch_indices:
                img = cv2.imread(image_paths[i])
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                angle = float(steering_angles[i])

                if training:
                    img, angle = augment_image(img, angle)

                images.append(preprocess_image(img))
                angles.append(angle)

            if not images:
                continue

            yield np.asarray(images, dtype=np.float32), np.asarray(angles, dtype=np.float32)
