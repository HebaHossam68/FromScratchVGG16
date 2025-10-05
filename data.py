import tensorflow as tf
import numpy as np
import os
import tensorflow_datasets as tfds
IMG_SIZE=224
BATCH_SIZE=32

def preprocess_data(image,label):
    
        image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
        image = image / 255.0
        return image, tf.one_hot(label, depth=5)
    

def load_data():
    dataset,info=tfds.load('tf_flowers',as_supervised=True,with_info=True)
    num_classes=info.features['label'].num_classes
    #split the dataset
    train_split=0.8
    total_size=info.splits['train'].num_examples
    train_size=int(total_size*train_split)
    train_ds=dataset['train'].take(train_size)
    test_ds=dataset['train'].skip(train_size)

    train_ds=(train_ds.map(preprocess_data,num_parallel_calls=tf.data.AUTOTUNE).shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
    test_ds=(test_ds.map(preprocess_data,num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    return train_ds,test_ds,num_classes