import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import tensorflow as tf
from keras.models import load_model
from keras.utils import img_to_array

# Try to load your custom waste classification model
use_custom_model = False
try:
    model = load_model('waste_classification_model.h5')
    use_custom_model = True
    print("✅ Waste classification model loaded successfully!")
except Exception as e:
    print(f"⚠️ Could not load custom model: {e}")
    print("👉 Falling back to ImageNet MobileNetV2 (not waste-optimized)")
    from keras.applications.mobilenet_v2 import (
        MobileNetV2, preprocess_input, decode_predictions
    )
    model = MobileNetV2(weights="imagenet")
    use_custom_model = False

# Waste categories (only used if custom model is loaded)
waste_classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not access webcam.")
    exit()

print("Press 'q' to quit...")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        # Preprocess frame
        img = cv2.resize(frame, (224, 224))

        if use_custom_model:
            # Preprocess for custom waste model
            x = img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x = x / 255.0  # Normalize

            preds = model.predict(x, verbose=0)
            class_idx = np.argmax(preds[0])
            confidence = preds[0][class_idx]
            label = f"{waste_classes[class_idx]} ({confidence*100:.2f}%)"
        else:
            # Fallback to ImageNet model
            x = np.expand_dims(img, axis=0)
            from keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
            x = preprocess_input(x)

            preds = model.predict(x, verbose=0)
            decoded = decode_predictions(preds, top=1)[0][0]
            label = f"{decoded[1]} ({decoded[2]*100:.2f}%)"

        # Show prediction on frame
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("Waste Detection - Prototype", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"❌ An error occurred: {e}")
finally:
    cap.release()
    cv2.destroyAllWindows()
