"""
model.py — Nvidia PilotNet (Figure 7)
Input: 66 x 200 x 3  |  Output: steering angle
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam


def create_model(learning_rate=1e-4):
    model = Sequential(name='Nvidia_PilotNet')

    model.add(Conv2D(24, (5, 5), strides=(2, 2), activation='elu',
                     input_shape=(66, 200, 3)))
    model.add(Conv2D(36, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Conv2D(48, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Conv2D(64, (3, 3), activation='elu'))
    model.add(Conv2D(64, (3, 3), activation='elu'))

    model.add(Flatten())
    model.add(Dense(100, activation='elu'))
    model.add(Dropout(0.5))
    model.add(Dense(50, activation='elu'))
    model.add(Dense(10, activation='elu'))
    model.add(Dense(1))

    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse')
    return model


if __name__ == '__main__':
    create_model().summary()
