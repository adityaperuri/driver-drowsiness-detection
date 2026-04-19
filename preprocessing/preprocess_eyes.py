import cv2, os, numpy as np

data, labels = [], []

classes = ["closed", "open"]

for label, cls in enumerate(classes):
    path = f"dataset/eyes/{cls}"
    for img in os.listdir(path):
        image = cv2.imread(os.path.join(path, img), 0)
        image = cv2.resize(image, (24,24)) / 255.0
        data.append(image)
        labels.append(label)

X = np.array(data).reshape(-1,24,24,1)
y = np.array(labels)

np.save("X_eye.npy", X)
np.save("y_eye.npy", y)
