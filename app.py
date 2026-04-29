import cv2
import numpy as np
import tensorflow as tf

print("Učitavanje modela")
model = tf.keras.models.load_model('handwritten_cnn_v2.h5')
print("Model učitan")

drawing = False
erasing = False
ix, iy = -1, -1
img = np.zeros((560, 560), dtype=np.uint8)
predicted_digit = None
confidence = 0.0

def center_digit(img):
    coords = cv2.findNonZero(img)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    digit = img[y:y+h, x:x+w]
    size = max(w, h)
    square = np.zeros((int(size * 1.2), int(size * 1.2)), dtype=np.uint8)
    y_offset = (square.shape[0] - h) // 2
    x_offset = (square.shape[1] - w) // 2
    square[y_offset:y_offset+h, x_offset:x_offset+w] = digit
    return square

def preprocess_image(img):
    if np.max(img) > 0:
        img_centered = center_digit(img)
    else:
        img_centered = img
    img_resized = cv2.resize(img_centered, (28, 28), interpolation=cv2.INTER_AREA)
    img_normalized = img_resized / 255.0
    return img_normalized

def draw(event, x, y, flags, param):
    global ix, iy, drawing, erasing, img
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
    elif event == cv2.EVENT_RBUTTONDOWN:
        erasing = True
        ix, iy = x, y
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            cv2.line(img, (ix, iy), (x, y), 255, 15)
            ix, iy = x, y
        elif erasing:
            cv2.line(img, (ix, iy), (x, y), 0, 30)
            ix, iy = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        cv2.line(img, (ix, iy), (x, y), 255, 15)
    elif event == cv2.EVENT_RBUTTONUP:
        erasing = False
        cv2.line(img, (ix, iy), (x, y), 0, 30)

cv2.namedWindow('Prepoznavanje Cifara')
cv2.setMouseCallback('Prepoznavanje Cifara', draw)

print("\n=== INSTRUKCIJE ===")
print("SPACE     = Prepoznaj cifru")
print("R         = Očisti ekran")
print("ESC       = Izlaz")
print("Levi klik = Crtanje")
print("Desni klik= Brisanje")
print("===================\n")

while True:
    display_img = cv2.cvtColor(img.copy(), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(display_img, (0, 0), (560, 100), (40, 40, 40), -1)
    cv2.putText(display_img, "SPACE=Predikcija | R=Reset | ESC=Izlaz",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    cv2.putText(display_img, "Levi klik=Crtaj | Desni klik=Brisi",
                (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    if predicted_digit is not None:
        result_text = f"CIFRA: {predicted_digit}"
        conf_text = f"Sigurnost: {confidence:.1f}%"
        color = (0, 255, 0) if confidence > 90 else (0, 255, 255) if confidence > 70 else (0, 165, 255)
        cv2.putText(display_img, result_text, (5, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(display_img, conf_text, (5, 93), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.imshow('Prepoznavanje Cifara', display_img)
    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break
    elif key in (ord('r'), ord('R')):  # Reset
        img = np.zeros((560, 560), dtype=np.uint8)
        predicted_digit, confidence = None, 0.0
    elif key == 32:  # SPACE
        if np.max(img) > 0:
            processed_img = preprocess_image(img)
            prediction = model.predict(np.array([processed_img]), verbose=0)
            predicted_digit = np.argmax(prediction)
            confidence = np.max(prediction) * 100
            print(f"Cifra: {predicted_digit}, Sigurnost: {confidence:.2f}%")
        else:
            print("Nema crteža")

cv2.destroyAllWindows()
