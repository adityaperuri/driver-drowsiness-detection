from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

def eye_model():
    model = Sequential([
        Conv2D(32,(3,3),activation='relu',input_shape=(24,24,1)),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(64,activation='relu'),
        Dense(1,activation='sigmoid')
    ])
    model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    return model
