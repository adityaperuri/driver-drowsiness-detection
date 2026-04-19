import numpy as np
from yawn_model import yawn_model

X = np.load("X_yawn.npy")
y = np.load("y_yawn.npy")

model = yawn_model()
model.fit(X, y, epochs=10, batch_size=32)
model.save("yawn_model.h5")
