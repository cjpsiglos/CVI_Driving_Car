"""
train.py — load data, balance, train PilotNet, save model.h5 + loss graph
"""

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from data_preprocessing import load_driving_data, balance_dataset, batch_generator
from model import create_model
from evaluation import plot_history


DATA_DIR = 'data'
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4
MODEL_PATH = 'model.h5'


def main():
    print('Loading center camera + steering...')
    image_paths, steering_angles = load_driving_data(DATA_DIR)
    print(f'Loaded {len(image_paths)} samples')

    image_paths, steering_angles = balance_dataset(image_paths, steering_angles)

    x_train, x_val, y_train, y_val = train_test_split(
        image_paths, steering_angles, test_size=0.2, random_state=42, shuffle=True
    )
    print(f'Train: {len(x_train)} | Val: {len(x_val)}')

    model = create_model(LEARNING_RATE)
    model.summary()

    callbacks = [
        ModelCheckpoint(MODEL_PATH, monitor='val_loss', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True, verbose=1),
    ]

    steps = max(1, len(x_train) // BATCH_SIZE)
    val_steps = max(1, len(x_val) // BATCH_SIZE)

    history = model.fit(
        batch_generator(x_train, y_train, BATCH_SIZE, training=True),
        steps_per_epoch=steps,
        validation_data=batch_generator(x_val, y_val, BATCH_SIZE, training=False),
        validation_steps=val_steps,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(MODEL_PATH)
    plot_history(history, save_path='training_history.png')
    print(f'Saved {MODEL_PATH}')
    print('Next: python TestSimulation.py  then open Autonomous Mode')


if __name__ == '__main__':
    main()
