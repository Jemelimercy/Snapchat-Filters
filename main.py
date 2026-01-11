import cv2
import mediapipe as mp
import numpy as np
import os
import warnings

# --- 0. SILENCE WARNINGS ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore", category=UserWarning)

# --- 1. INITIALIZATION ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# High tracking confidence makes the landmarks "stick" to your hand better
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

# --- 2. FILTER LIBRARY ---
def filter_ghibli(img):
    color = cv2.bilateralFilter(img, 9, 150, 150)
    res = color.astype(np.float32)
    res[:, :, 1] *= 1.1 
    return np.clip(res, 0, 255).astype(np.uint8)

def filter_comic(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(cv2.medianBlur(gray, 5), 255, 
                                  cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
    color = cv2.bilateralFilter(img, 9, 250, 250)
    return cv2.bitwise_and(color, color, mask=edges)

def filter_sepia(img):
    kernel = np.array([[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]])
    return cv2.transform(img, kernel)

def filter_negative(img): return cv2.bitwise_not(img)
def filter_grayscale(img): return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
def filter_cyberpunk(img):
    res = img.copy()
    res[:, :, 0] = cv2.add(res[:, :, 0], 50)
    res[:, :, 2] = cv2.add(res[:, :, 2], 30)
    return res
def filter_pixelate(img):
    h, w = img.shape[:2]
    temp = cv2.resize(img, (48, 48), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)
def filter_sketch(img):
    _, sketch = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return sketch
def filter_thermal(img):
    return cv2.applyColorMap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)
def filter_edge_only(img):
    return cv2.cvtColor(cv2.Canny(img, 100, 200), cv2.COLOR_GRAY2BGR)

filters = [filter_ghibli, filter_comic, filter_sepia, filter_negative, filter_grayscale, 
           filter_cyberpunk, filter_pixelate, filter_sketch, filter_thermal, filter_edge_only]
filter_names = ["Ghibli", "Comic", "Sepia", "Inverted", "BW", "Cyberpunk", "8-Bit", "Sketch", "Thermal", "Matrix"]

# --- 3. MAIN LOOP ---
cap = cv2.VideoCapture(0)
current_filter = 0
prev_hand_x = 0
swipe_cooldown = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Apply Filter to background frame
    output = filters[current_filter](frame)

    # Process Hand
    hand_results = hands.process(rgb_frame)
    if hand_results.multi_hand_landmarks:
        for hand_lms in hand_results.multi_hand_landmarks:
            # ONLY drawing hand landmarks
            mp_drawing.draw_landmarks(output, hand_lms, mp_hands.HAND_CONNECTIONS,
                                     mp_drawing_styles.get_default_hand_landmarks_style(),
                                     mp_drawing_styles.get_default_hand_connections_style())
            
            # High-Sensitivity Swipe Logic
            curr_x = int(hand_lms.landmark[9].x * w)
            if prev_hand_x != 0 and swipe_cooldown == 0:
                diff = curr_x - prev_hand_x
                if abs(diff) > 45: # Even more sensitive (45px threshold)
                    current_filter = (current_filter + (1 if diff > 0 else -1)) % len(filters)
                    swipe_cooldown = 7 # Fast cooldown
            prev_hand_x = curr_x
    else:
        prev_hand_x = 0
    
    if swipe_cooldown > 0: swipe_cooldown -= 1

    # UI Label
    cv2.rectangle(output, (0, 0), (250, 60), (0,0,0), -1)
    cv2.putText(output, f"{filter_names[current_filter]}", (20, 40), 
                cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Hand-Controlled Filter Suite', output)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()