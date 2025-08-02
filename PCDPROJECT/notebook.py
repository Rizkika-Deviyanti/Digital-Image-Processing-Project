#!/usr/bin/env python
# coding: utf-8

# In[34]:


import os
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D, Flatten, Dense, Input
from tensorflow.keras.preprocessing.image import load_img, img_to_array


# In[35]:


# --- Step 1: Load Dataset ---
base_path = 'data/butterfly_mimics'
image_dir = os.path.join(base_path, 'images')
csv_path = os.path.join(base_path, 'images.csv')

# Load CSV dan buat path lengkap
labels_df = pd.read_csv(csv_path)
labels_df['filepath'] = labels_df['image'].apply(lambda x: os.path.join(image_dir, x))
labels_df = labels_df[['filepath', 'name']]


# In[38]:


import os
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D, Flatten, Dense, Input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# --- Step 1: Membaca Dataset ---
csv_path = 'data/butterfly_mimics/images.csv'
labels_df = pd.read_csv(csv_path)

# Membuat full path untuk gambar berdasarkan image column
image_dir = 'data/butterfly_mimics/images/'
labels_df['filepath'] = labels_df['image'].apply(lambda x: os.path.join(image_dir, f'{x}.jpg'))

# Membagi data menjadi training dan validation set
train_paths, val_paths, y_train, y_val = train_test_split(
    labels_df['filepath'], labels_df['name'], test_size=0.2, stratify=labels_df['name'], random_state=42
)

# --- Step 2: Memuat dan Memproses Gambar ---
def load_and_preprocess(paths, size=(64, 64)):
    images = []
    valid_paths = []  # Menyimpan path yang valid
    for path in paths:
        if os.path.exists(path):
            img = load_img(path, target_size=size)
            img = img_to_array(img) / 255.0  # Normalisasi
            images.append(img)
            valid_paths.append(path)
        else:
            print(f"File tidak ditemukan: {path}")
    return np.array(images), valid_paths

# Memuat dan memproses gambar hanya dari path yang valid
X_train, valid_train_paths = load_and_preprocess(train_paths)
X_val, valid_val_paths = load_and_preprocess(val_paths)

# Memastikan label tetap konsisten
valid_train_labels = y_train[train_paths.isin(valid_train_paths)]
valid_val_labels = y_val[val_paths.isin(valid_val_paths)]

# Menggunakan LabelEncoder untuk mengonversi label string menjadi integer
label_encoder = LabelEncoder()
valid_train_labels_encoded = label_encoder.fit_transform(valid_train_labels)
valid_val_labels_encoded = label_encoder.transform(valid_val_labels)

# Mengonversi label menjadi kategorikal
y_train_cat = to_categorical(valid_train_labels_encoded)
y_val_cat = to_categorical(valid_val_labels_encoded)


# In[54]:


# --- Step 3: Menambahkan Gaussian Noise ---
def add_gaussian_noise(images, mean=0, std=0.2):
    noisy = images + np.random.normal(mean, std, images.shape)
    return np.clip(noisy, 0, 1)

X_train_noisy = add_gaussian_noise(X_train)
X_val_noisy = add_gaussian_noise(X_val)


# In[61]:


from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

datagen.fit(X_train_noisy)


# In[55]:


def bilateral_filter(images, d=9, sigma_color=75, sigma_space=75):
    result = []
    for img in images:
        img_denoised = cv2.bilateralFilter((img * 255).astype(np.uint8), d, sigma_color, sigma_space)
        result.append(img_denoised / 255.0)
    return np.array(result)

X_train_denoised_bilateral = bilateral_filter(X_train_noisy)
X_val_denoised_bilateral = bilateral_filter(X_val_noisy)


# In[62]:


autoencoder = Sequential([
    Input(shape=(64, 64, 3)),
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2), padding='same'),
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2), padding='same'),
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    UpSampling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    UpSampling2D((2, 2)),
    Conv2D(3, (3, 3), activation='sigmoid', padding='same')
])

autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(datagen.flow(X_train_noisy, X_train, batch_size=32),
                epochs=10, validation_data=(X_val_noisy, X_val))


X_train_denoised_ae = autoencoder.predict(X_train_noisy)
X_val_denoised_ae = autoencoder.predict(X_val_noisy)


# In[63]:


# --- Step 6: Klasifikasi Gambar dengan CNN ---
def build_classifier():
    model = Sequential([
        Input(shape=(64, 64, 3)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(len(label_encoder.classes_), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Train classifier with denoised images
clf_mean = build_classifier()
clf_mean.fit(X_train_denoised_bilateral, y_train_cat, epochs=10, validation_data=(X_val_denoised_bilateral, y_val_cat))

clf_ae = build_classifier()
clf_ae.fit(X_train_denoised_ae, y_train_cat, epochs=10, validation_data=(X_val_denoised_ae, y_val_cat))

# --- Step 7: Evaluasi ---
val_pred_mean = np.argmax(clf_mean.predict(X_val_denoised_bilateral), axis=1)
val_pred_ae = np.argmax(clf_ae.predict(X_val_denoised_ae), axis=1)

acc_mean = accuracy_score(valid_val_labels_encoded, val_pred_mean)
acc_ae = accuracy_score(valid_val_labels_encoded, val_pred_ae)

print(f"Akurasi Klasifikasi (Mean Filter): {acc_mean:.2f}")
print(f"Akurasi Klasifikasi (Autoencoder): {acc_ae:.2f}")


# In[66]:


import matplotlib.pyplot as plt

# Fungsi untuk menampilkan gambar
def plot_images(original, noisy, denoised_mean, denoised_ae, n=2):
    plt.figure(figsize=(15, 10))
    
    for i in range(n):
        # Plot gambar asli
        plt.subplot(4, n, i + 1)
        plt.imshow(original[i])
        plt.title("Original")
        plt.axis('off')

        # Plot gambar noisy
        plt.subplot(4, n, i + 1 + n)
        plt.imshow(noisy[i])
        plt.title("Noisy")
        plt.axis('off')

        # Plot gambar denoised dengan mean filter
        plt.subplot(4, n, i + 1 + 2*n)
        plt.imshow(denoised_mean[i])
        plt.title("Denoised (Mean Filter)")
        plt.axis('off')

        # Plot gambar denoised dengan autoencoder
        plt.subplot(4, n, i + 1 + 3*n)
        plt.imshow(denoised_ae[i])
        plt.title("Denoised (Autoencoder)")
        plt.axis('off')

    plt.tight_layout()
    plt.show()

# Menampilkan beberapa gambar contoh
plot_images(X_train[:2], X_train_noisy[:2], X_train_denoised_bilateral[:2], X_train_denoised_ae[:2])


# In[43]:


# --- Step 8: Confusion Matrix ---
cm_mean = confusion_matrix(valid_val_labels_encoded, val_pred_mean)
cm_ae = confusion_matrix(valid_val_labels_encoded, val_pred_ae)

# Plot confusion matrix for Mean Filter
plt.figure(figsize=(8, 6))
plt.imshow(cm_mean, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix (Mean Filter)')
plt.colorbar()
tick_marks = np.arange(len(label_encoder.classes_))
plt.xticks(tick_marks, label_encoder.classes_, rotation=45)
plt.yticks(tick_marks, label_encoder.classes_)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.show()

# Plot confusion matrix for Autoencoder
plt.figure(figsize=(8, 6))
plt.imshow(cm_ae, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix (Autoencoder)')
plt.colorbar()
plt.xticks(tick_marks, label_encoder.classes_, rotation=45)
plt.yticks(tick_marks, label_encoder.classes_)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.show()


# In[67]:


import nbformat
from nbconvert import PythonExporter

# Load the notebook
with open('notebook.ipynb', 'r', encoding='utf-8') as f:
    notebook_content = nbformat.read(f, as_version=4)

# Export to Python
exporter = PythonExporter()
python_code, _ = exporter.from_notebook_node(notebook_content)

# Save to .py file
with open('notebook.py', 'w', encoding='utf-8') as f:
    f.write(python_code)

print("Notebook has been converted to 'your_notebook.py'")

