import xml.etree.ElementTree as ET
import cv2
import numpy as np
import os
import glob
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Step 1: Extract bounding boxes from XML and crop images
def extract_helmet_crops():
    """Extract helmet/no-helmet regions based on bounding boxes"""
    
    xml_files = glob.glob('DataSet/annotations/*.xml')
    
    # Create output directories
    os.makedirs('Dataset/crops/helmet', exist_ok=True)
    os.makedirs('Dataset/crops/no_helmet', exist_ok=True)
    
    helmet_count = 0
    no_helmet_count = 0
    
    print(f"[INFO] Processing {len(xml_files)} XML files...")
    
    for xml_file in xml_files:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # Get image filename
            filename = root.find('filename').text
            image_path = os.path.join('DataSet/image', filename)
            
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                print(f"Warning: Could not read {image_path}")
                continue
            
            # Process each object (bounding box)
            for idx, obj in enumerate(root.findall('object')):
                name = obj.find('name').text
                
                # Get bounding box coordinates
                bndbox = obj.find('bndbox')
                xmin = int(bndbox.find('xmin').text)
                ymin = int(bndbox.find('ymin').text)
                xmax = int(bndbox.find('xmax').text)
                ymax = int(bndbox.find('ymax').text)
                
                # Add padding (10%) to capture more context
                width = xmax - xmin
                height = ymax - ymin
                pad_w = int(width * 0.1)
                pad_h = int(height * 0.1)
                
                xmin = max(0, xmin - pad_w)
                ymin = max(0, ymin - pad_h)
                xmax = min(image.shape[1], xmax + pad_w)
                ymax = min(image.shape[0], ymax + pad_h)
                
                # Crop the region
                crop = image[ymin:ymax, xmin:xmax]
                
                if crop.size == 0:
                    continue
                
                # Save to appropriate folder
                if 'With Helmet' in name or 'Helmet' in name and 'Without' not in name:
                    output_path = f'Dataset/crops/helmet/{os.path.splitext(filename)[0]}_{idx}.png'
                    cv2.imwrite(output_path, crop)
                    helmet_count += 1
                elif 'Without Helmet' in name or 'No Helmet' in name:
                    output_path = f'Dataset/crops/no_helmet/{os.path.splitext(filename)[0]}_{idx}.png'
                    cv2.imwrite(output_path, crop)
                    no_helmet_count += 1
                    
        except Exception as e:
            print(f"Error processing {xml_file}: {e}")
    
    print(f"\n[SUCCESS] Extracted crops:")
    print(f"  - Helmet: {helmet_count}")
    print(f"  - No Helmet: {no_helmet_count}")
    return helmet_count, no_helmet_count

# Extract crops first
helmet_count, no_helmet_count = extract_helmet_crops()

if helmet_count == 0 or no_helmet_count == 0:
    print("\n[ERROR] Not enough data! Check your Dataset folder structure.")
    exit(1)

# Step 2: Prepare data generators
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.15,
    shear_range=0.1,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    validation_split=0.2  # 80-20 split
)

# Training generator
train_generator = train_datagen.flow_from_directory(
    'Dataset/crops/',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

# Validation generator
val_generator = train_datagen.flow_from_directory(
    'Dataset/crops/',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print(f"\n[INFO] Class indices: {train_generator.class_indices}")
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")

# Step 3: Build model
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze base model
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(2, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n[INFO] Model architecture:")
model.summary()

# Step 4: Train
checkpoint = ModelCheckpoint(
    'best_helmet_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

print("\n[INFO] Starting training...")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=25,
    callbacks=[checkpoint, early_stop],
    verbose=1
)

# Fine-tuning
print("\n[INFO] Fine-tuning model...")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=15,
    callbacks=[checkpoint, early_stop],
    verbose=1
)

model.save('helmet_detector_final.h5')
print("\n[SUCCESS] Model saved as 'helmet_detector_final.h5'")