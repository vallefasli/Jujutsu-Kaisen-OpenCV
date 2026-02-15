import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageSequence
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import threading
import math # Added for pulsing animation

# 1. Setup Models
hand_model = 'hand_landmarker.task'
seg_model = 'selfie_segmenter_landscape.tflite'
gojo_path = 'void.gif' 
sukuna_path = 'shrine.gif' 

h_base = python.BaseOptions(model_asset_path=hand_model)
h_opts = vision.HandLandmarkerOptions(base_options=h_base, num_hands=1)
detector = vision.HandLandmarker.create_from_options(h_opts)

s_base = python.BaseOptions(model_asset_path=seg_model)
s_opts = vision.ImageSegmenterOptions(base_options=s_base, output_category_mask=True)
segmenter = vision.ImageSegmenter.create_from_options(s_opts)

# 2. Function to Load GIFs
def load_gif(path):
    if os.path.exists(path):
        gif = Image.open(path)
        frames = []
        for frame in ImageSequence.Iterator(gif):
            frame = frame.convert('RGB')
            cv_frame = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
            frames.append(cv_frame)
        print(f"Loaded {path}: {len(frames)} frames.")
        return frames
    print(f"Warning: {path} not found.")
    return []

gojo_frames = load_gif(gojo_path)
sukuna_frames = load_gif(sukuna_path)

# 3. Threading Variables
latest_frame = None
# We added "tip_coords" to track where to draw the orb
latest_result = {"domain": "none", "mask": None, "tip_coords": None} 

def ai_worker():
    global latest_frame, latest_result
    current_state = "none" 

    while True:
        if latest_frame is not None:
            small = cv2.resize(latest_frame, (256, 144)) 
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            
            h_res = detector.detect(mp_img)
            s_res = segmenter.segment(mp_img)
            
            # Default: No tip detected
            tip_x, tip_y = None, None

            if h_res.hand_landmarks:
                for landmarks in h_res.hand_landmarks:
                    # Save the Index Tip coordinates for the Orb
                    tip_x = landmarks[8].x
                    tip_y = landmarks[8].y

                    idx_tip_y = landmarks[8].y
                    idx_pip_y = landmarks[6].y
                    mid_tip_y = landmarks[12].y
                    mid_pip_y = landmarks[10].y
                    ring_tip_y = landmarks[16].y
                    pinky_tip_y = landmarks[20].y
                    pinky_pip_y = landmarks[18].y

                    # --- GOJO CHECK ---
                    gojo_fingers_up = (idx_tip_y < idx_pip_y) and (mid_tip_y < mid_pip_y)
                    gojo_dist = ((landmarks[8].x - landmarks[12].x)**2 + (landmarks[8].y - landmarks[12].y)**2)**0.5
                    
                    if gojo_fingers_up and gojo_dist < 0.055:
                        current_state = "gojo"

                    # --- SUKUNA CHECK ---
                    horns_up = (idx_tip_y < idx_pip_y) and (pinky_tip_y < pinky_pip_y)
                    others_down = (mid_tip_y > idx_tip_y) and (ring_tip_y > idx_tip_y)

                    if horns_up and others_down:
                        current_state = "sukuna"
            
            latest_result["domain"] = current_state
            latest_result["mask"] = s_res.category_mask.numpy_view()
            latest_result["tip_coords"] = (tip_x, tip_y) if tip_x is not None else None

threading.Thread(target=ai_worker, daemon=True).start()

# 4. Camera Setup
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("--- SYSTEM READY ---")

f_idx = 0
pulse_frame = 0 # For animating the orb size

while cap.isOpened():
    success, frame = cap.read()
    if not success: continue
    
    frame = cv2.flip(frame, 1)
    latest_frame = frame.copy() 
    h, w, _ = frame.shape

    active_domain = latest_result["domain"]
    selected_frames = None
    domain_text = ""

    if active_domain == "gojo":
        selected_frames = gojo_frames
        domain_text = "UNLIMITED VOID"
    elif active_domain == "sukuna":
        selected_frames = sukuna_frames
        domain_text = "MALEVOLENT SHRINE"

    # Draw Background
    if selected_frames and len(selected_frames) > 0:
        bg_frame = selected_frames[f_idx % len(selected_frames)]
        bg_resized = cv2.resize(bg_frame, (w, h))
        f_idx += 1

        if latest_result["mask"] is not None:
            mask = cv2.resize(latest_result["mask"], (w, h))
            mask_blurred = cv2.GaussianBlur(mask, (15, 15), 0)
            condition = np.stack((mask_blurred,) * 3, axis=-1) > 0.1
            
            # Draw Background behind you
            frame = np.where(condition, bg_resized, frame)
            
            # --- VISUAL FX: HOLLOW PURPLE ORB ---
            if active_domain == "gojo" and latest_result["tip_coords"] is not None:
                # Get normalized coordinates (0-1) and convert to pixels
                nx, ny = latest_result["tip_coords"]
                
                # Make sure coordinates are valid numbers
                if nx is not None and ny is not None:
                    cx, cy = int(nx * w), int(ny * h)
                    
                    # Pulse animation (Sine wave)
                    pulse = math.sin(pulse_frame * 0.2) * 5 
                    base_radius = 20
                    radius = int(base_radius + pulse)
                    pulse_frame += 1

                    # Draw the Orb (Stacked circles for glowing effect)
                    # 1. Outer Glow (Dark Purple)
                    cv2.circle(frame, (cx, cy), radius + 10, (128, 0, 128), -1) 
                    # 2. Middle (Bright Purple)
                    cv2.circle(frame, (cx, cy), radius, (255, 0, 255), -1)
                    # 3. Core (White)
                    cv2.circle(frame, (cx, cy), radius - 8, (255, 255, 255), -1)

            # Draw Text
            color = (255, 255, 255) if active_domain == "gojo" else (0, 0, 255)
            cv2.putText(frame, domain_text, (30, 50), cv2.FONT_HERSHEY_TRIPLEX, 0.8, color, 2)

    cv2.imshow('Jujutsu Kaisen Window', frame)
    if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()