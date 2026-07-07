# model_basic.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import time
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import cifar10
from sklearn.model_selection import train_test_split

# Load và preprocessing dữ liệu
def load_and_preprocess_data():
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    
    # Normalize dữ liệu
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # One-hot encoding cho labels
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)
    
    # Tách validation set từ training set
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=0.2, random_state=42
    )
    
    return x_train, x_val, x_test, y_train, y_val, y_test

# Xây dựng model CNN cơ bản (không BatchNorm, không Dropout)
def build_basic_cnn():
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    return model

# Hàm training và đánh giá
def train_and_evaluate(model, optimizer, x_train, y_train, x_val, y_val, x_test, y_test, epochs=50, batch_size=128):
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Bắt đầu training...")
    start_time = time.time()
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    training_time = time.time() - start_time
    print(f"Training hoàn tất trong {training_time:.2f} giây")
    
    # Đánh giá trên test set
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    
    # Tìm epoch convergence (khi validation accuracy không còn tăng đáng kể)
    val_acc = history.history['val_accuracy']
    convergence_epoch = None
    for i in range(1, len(val_acc)):
        if val_acc[i] - val_acc[i-1] < 0.001:
            convergence_epoch = i
            break
    
    return history, training_time, convergence_epoch, test_loss, test_acc

# Vẽ biểu đồ kết quả
def plot_results(history, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title(f'{model_name} - Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy
    ax2.plot(history.history['accuracy'], label='Training Accuracy')
    ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax2.set_title(f'{model_name} - Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

# Hàm main chạy model cơ bản
def main():
    print("="*60)
    print("MODEL CNN CƠ BẢN - CIFAR-10")
    print("="*60)
    
    # Load dữ liệu
    print("\n1. Đang load dữ liệu...")
    x_train, x_val, x_test, y_train, y_val, y_test = load_and_preprocess_data()
    print(f"   Training samples: {x_train.shape[0]}")
    print(f"   Validation samples: {x_val.shape[0]}")
    print(f"   Test samples: {x_test.shape[0]}")
    
    # Xây dựng model
    print("\n2. Xây dựng model CNN cơ bản...")
    model = build_basic_cnn()
    model.summary()
    
    # Training với SGD
    print("\n3. Bắt đầu training với SGD optimizer...")
    optimizer_sgd = keras.optimizers.SGD(learning_rate=0.01)
    history, train_time, convergence, test_loss, test_acc = train_and_evaluate(
        model, optimizer_sgd, x_train, y_train, x_val, y_val, x_test, y_test
    )
    
    # In kết quả
    print("\n" + "="*60)
    print("KẾT QUẢ MODEL CƠ BẢN")
    print("="*60)
    print(f"Training loss cuối: {history.history['loss'][-1]:.4f}")
    print(f"Training accuracy cuối: {history.history['accuracy'][-1]:.4f}")
    print(f"Validation loss cuối: {history.history['val_loss'][-1]:.4f}")
    print(f"Validation accuracy cuối: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Thời gian training: {train_time:.2f} giây")
    print(f"Epoch convergence: {convergence if convergence else 'Không đạt được trong {epochs} epochs'}")
    
    # Vẽ biểu đồ
    plot_results(history, "CNN Cơ Bản (SGD)")
    
    # Lưu model
    model.save('basic_cnn_model.h5')
    print("\nĐã lưu model vào file 'basic_cnn_model.h5'")

if __name__ == "__main__":
    main()