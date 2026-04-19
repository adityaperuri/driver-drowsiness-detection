import numpy as np
from eye_model import eye_model

X = np.load("X_eye.npy")
y = np.load("y_eye.npy")

model = eye_model()
model.fit(X, y, epochs=10, batch_size=32)
model.save("eye_model.h5")
