import cv2
import os
import time # --- NEW: We need this to get the exact time ---

folders = [
    'dataset/0_Neutral', 
    'dataset/1_Forward', 
    'dataset/2_Backward'
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0) 

print("--- DATA COLLECTOR (3-CLASS EDITION) ---")
print("Press '0' for NEUTRAL")
print("Press '1' for FORWARD")
print("Press '2' for BACKWARD")
print("Press 'q' to QUIT")

# Notice we deleted the "count = 0" line!

while True:
    ret, frame = cap.read()
    if not ret: 
        print("Failed to grab frame. Check if your webcam is in use by another app!")
        break
    
    cv2.imshow('Collector', frame)
    key = cv2.waitKey(1) & 0xFF
    
    # --- CHANGED: Create a unique ID based on the current millisecond ---
    unique_id = int(time.time() * 1000)
    
    # Save the photo using the unique_id instead of count
    if key == ord('0'):
        cv2.imwrite(f'dataset/0_Neutral/img_{unique_id}.jpg', frame)
        print("Captured: Neutral")
    elif key == ord('1'):
        cv2.imwrite(f'dataset/1_Forward/img_{unique_id}.jpg', frame)
        print("Captured: Forward")
    elif key == ord('2'):
        cv2.imwrite(f'dataset/2_Backward/img_{unique_id}.jpg', frame)
        print("Captured: Backward")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()