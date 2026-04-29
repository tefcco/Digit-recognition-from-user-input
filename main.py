import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore

print("Učitavanje MNIST")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

print(f"Trening set: {x_train.shape[0]} slika")
print(f"Test set: {x_test.shape[0]} slika")

datagen = ImageDataGenerator(
    rotation_range=15,      
    width_shift_range=0.15,  
    height_shift_range=0.15,  
    zoom_range=0.2,           
    shear_range=0.2        
)
datagen.fit(x_train)

print("\nKreiranje CNN mreže")
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(128, (3,3), activation='relu'),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

print("\nTreniranje")
history = model.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=20,
    validation_data=(x_test, y_test),
    verbose=1
)

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Accuracy: {accuracy*100:.2f}%")

model.save("handwritten_cnn_v2.h5")
print("Model sačuvan kao 'handwritten_cnn_v2.h5'")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Trening')
plt.plot(history.history['val_accuracy'], label='Validacija')
plt.title('Tačnost')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Trening')
plt.plot(history.history['val_loss'], label='Validacija')
plt.title('Gubitak')
plt.legend()

plt.tight_layout()
plt.savefig("training_cnn_v2_history.png")
plt.show()

print("\nTestiranje na primerima:")
for i in range(5):
    idx = np.random.randint(0, len(x_test))
    img = x_test[idx]
    true_label = y_test[idx]
    prediction = model.predict(np.array([img]), verbose=0)
    predicted_label = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    print(f"Primer {i+1}: Prava cifra = {true_label}, Predviđena = {predicted_label}, Sigurnost = {confidence:.2f}%")
