from data import load_data,preprocess_data
from VGG16 import VGG16
import tensorflow as tf

train_ds,test_ds,num_classes=load_data()
model=VGG16(input_shape=(224,224,3),num_classes=5)

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history=model.fit(train_ds,validation_data=test_ds,epochs=20)
test_loss,test_acc=model.evaluate(test_ds)
print("Test Accuracy:",test_acc)
print("Test Loss:",test_loss)

model.save('VGG16_flowers.h5')