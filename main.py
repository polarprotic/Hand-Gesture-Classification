import torch
import cv2
import pydirectinput 
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# --- SPEED OPTIMIZATION 1: Remove artificial typing delays ---
pydirectinput.PAUSE = 0 

# --- SPEED OPTIMIZATION 2: Hardware Acceleration ---
# This checks if you have an Nvidia Graphics Card and uses it. If not, it safely falls back to CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 AI Engine running on: {device.type.upper()}")

# --- 1. Setup the "Brain" ---
print("Loading EfficientNet-B0 Gesture Model...")
# --- CHANGED: Now using EfficientNet instead of MobileNet ---
model = models.efficientnet_b0(weights=None)
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 3) 

# Load the weights and push the whole brain to the GPU (if available)
model.load_state_dict(torch.load('gesture_model.pth', map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

classes = ['Neutral', 'Forward', 'Backward']

# --- 2. Start Webcam and Analysis ---
print("Starting Webcam directly...")
cap = cv2.VideoCapture(0)

# --- SPEED OPTIMIZATION 3: Kill the Traffic Jam ---
# Forces the webcam to only hold 1 frame in memory at a time. No waiting in line!
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 

current_gesture = "Neutral"

while True:
    ret, frame = cap.read()
    if not ret: 
        print("Error: Could not read frame from webcam.")
        break

    # Make the prediction
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Push the image to the GPU before the AI looks at it
    img_t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_t)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        confidence_score = confidence.item()
        predicted_label = classes[predicted.item()]

    # --- The Keyboard Control Logic (HOLD VERSION) ---
    if confidence_score > 0.60:
        label = predicted_label
    else:
        label = "Neutral"
    
    if label != current_gesture:
        
        # STEP 1: Release the old keys before pressing new ones
        if current_gesture == 'Forward':
            pydirectinput.keyUp('right')
        elif current_gesture == 'Backward':
            pydirectinput.keyUp('left')

        # STEP 2: Press and hold the new keys
        if label == 'Forward':
            pydirectinput.keyDown('right')
            print(">>> HOLDING: Right Arrow (Forward Gesture)")
        elif label == 'Backward':
            pydirectinput.keyDown('left')
            print("<<< HOLDING: Left Arrow (Backward Gesture)")
        elif label == 'Neutral':
            print("||| NEUTRAL (Hands down, all keys released)")
        
        current_gesture = label

    # UI Update
    color = (0, 255, 0) if label != "Neutral" else (0, 0, 255)
    cv2.putText(frame, f"Gesture: {label} ({confidence_score*100:.0f}%)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow('Gesture Control', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Closing application...")
        break

# --- Cleanup ---
print("Releasing all keys to prevent sticky keys...")
pydirectinput.keyUp('right')
pydirectinput.keyUp('left')
cap.release()
cv2.destroyAllWindows()