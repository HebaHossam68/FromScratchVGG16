from data import load_data,preprocess_data
import tensorflow as tf
from tensorflow.keras import models
from keras.layers import Conv2D,MaxPooling2D,Dropout,Dense,Flatten

def VGG16(input_shape=(224,224,3),num_classes=None):
    model=models.Sequential([
        #block 1
        Conv2D(64,(3,3),activation='relu',padding='same',input_shape=input_shape),
        Conv2D(64,(3,3),activation='relu',padding='same'),
        MaxPooling2D((2,2),strides=(2,2)),

        #block 2
        Conv2D(128,(3,3),activation='relu',padding='same'),
        Conv2D(128,(3,3),activation='relu',padding='same'),
        MaxPooling2D((2,2),strides=(2,2)),

        #block 3
        Conv2D(256,(3,3),activation='relu',padding='same'),
        Conv2D(256,(3,3),activation='relu',padding='same'),
        Conv2D(256,(3,3),activation='relu',padding='same'),
        MaxPooling2D((2,2),strides=(2,2)),

        #block 4
        Conv2D(512,(3,3),activation='relu',padding='same'),
        Conv2D(512,(3,3),activation='relu',padding='same'),
        Conv2D(512,(3,3),activation='relu',padding='same'),
        MaxPooling2D((2,2),strides=(2,2)),

        #block 5
        Conv2D(512,(3,3),activation='relu',padding='same'),
        Conv2D(512,(3,3),activation='relu',padding='same'),
        Conv2D(512,(3,3),activation='relu',padding='same'),
        MaxPooling2D((2,2),strides=(2,2)),

        #block 6
        Flatten(),
        Dense(4096,activation='relu'),
        Dropout(0.5),
        Dense(4096,activation='relu'),
        Dropout(0.5),
        Dense(num_classes,activation='softmax')
    ])

    return model
