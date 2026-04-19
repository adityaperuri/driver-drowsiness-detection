import cv2, os, numpy as np

data, labels = [], []
classes = ["no_yawn", "yawn"]

for label, cls in enumerate(classes):
    path = f"dataset/yawn/{cls}"
    for img in os.listdir(path):
        image = cv2.imread(os.path.join(path, img), 0)
        image = cv2.resize(image, (64,64)) / 255.0
        data.append(image)
        labels.append(label)

X = np.array(data).reshape(-1,64,64,1)
y = np.array(labels)

np.save("X_yawn.npy", X)
np.save("y_yawn.npy", y)
