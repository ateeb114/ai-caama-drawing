import cv2
import numpy as np
import time
import HandTrackingModule as htm

# Initialize brush thickness
brushThickness = 15
eraserThickness = 50

# Colors (BGR format in OpenCV)
drawColor = (255, 0, 0) # default to Blue
xp, yp = 0, 0

# Capture webcam
cap = cv2.VideoCapture(0)
cap.set(3, 1280) 
cap.set(4, 720)  

# Initialize hand detector
detector = htm.handDetector(detectionCon=0.85)

# Initialize drawing canvas
imgCanvas = np.zeros((720, 1280, 3), np.uint8)

# Variables for clear canvas gesture
clearHoldStart = 0
clearDelay = 1.0 

# Header boundaries - generously adjusted so touch accuracy is guaranteed (y < 150)
header_h = 150

def draw_menu(img):
    cv2.rectangle(img, (0, 0), (320, header_h), (255, 0, 0), cv2.FILLED)    # Blue
    cv2.rectangle(img, (320, 0), (640, header_h), (0, 255, 0), cv2.FILLED)  # Green
    cv2.rectangle(img, (640, 0), (960, header_h), (0, 0, 255), cv2.FILLED)  # Red
    cv2.rectangle(img, (960, 0), (1280, header_h), (255, 255, 255), cv2.FILLED) # Eraser
    cv2.putText(img, "ERASER", (1050, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)

while True:
    success, img = cap.read()
    if not success:
        break
        
    # Guarantee 1280x720 scaling and flip horizontally for natural movement
    img = cv2.resize(img, (1280, 720))
    img = cv2.flip(img, 1)

    # Detect Hands
    img = detector.findHands(img, draw=True)
    lmList = detector.findPosition(img, draw=False)
    
    if len(lmList) != 0:
        # Landmark 8 (Index finger) & 12 (Middle finger)
        x1, y1 = lmList[8][1:]
        x2, y2 = lmList[12][1:]
        
        # Determine raised fingers strictly
        fingers = detector.fingersUp()

        # Check for open palm gesture (clear canvas)
        if sum(fingers) == 5:
            if clearHoldStart == 0:
                clearHoldStart = time.time()
            elif time.time() - clearHoldStart > clearDelay:
                imgCanvas = np.zeros((720, 1280, 3), np.uint8)
                clearHoldStart = 0
        else:
            clearHoldStart = 0

        # ==========================================
        # SELECTION MODE: Both Index & Middle are up
        # ==========================================
        if fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
            # Reset coordinates to prevent line jumps when switching back to drawing
            xp, yp = 0, 0
            
            # 4. Header UI detection region (y < 150 pixels)
            if y1 < header_h:
                # 5. Divide top UI into four stable selection regions
                if 0 < x1 < 320:
                    drawColor = (255, 0, 0)   # Blue
                elif 320 < x1 < 640:
                    drawColor = (0, 255, 0)   # Green
                elif 640 < x1 < 960:
                    drawColor = (0, 0, 255)   # Red
                elif 960 < x1 < 1280:
                    drawColor = (0, 0, 0)     # Eraser
            
            # Draw a visible rectangle cursor tracking the fingertips 
            cv2.rectangle(img, (x1, y1 - 25), (x2, y2 + 25), drawColor, cv2.FILLED)

        # ==========================================
        # DRAWING MODE: Only Index Finger is up
        # ==========================================
        elif fingers[1] and not fingers[2] and not fingers[3] and not fingers[4]:
            
            # Draw a circle on the fingertip
            cv2.circle(img, (x1, y1), 15, drawColor, cv2.FILLED)
            
            # Prime position variables natively
            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            # 6. UI Protection: STRICTLY prevent drawing inside the 150px header area
            if y1 > header_h:
                
                # Check mode and apply thickness accordingly 
                if drawColor == (0, 0, 0): # Eraser Selection check
                    cv2.line(img, (xp, yp), (x1, y1), drawColor, eraserThickness)
                    cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, eraserThickness)
                else: # Standard Brush
                    cv2.line(img, (xp, yp), (x1, y1), drawColor, brushThickness)
                    cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, brushThickness)
            
            # Update path continuously 
            xp, yp = x1, y1
            
        else:
            # Releasing modes or closing hand resets tracking completely
            xp, yp = 0, 0
    else:
        # Re-initialize tracker when hand fully leaves frame
        clearHoldStart = 0
        xp, yp = 0, 0

    # Merge canvases
    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, imgInv)    
    img = cv2.bitwise_or(img, imgCanvas)

    draw_menu(img)
    cv2.imshow("Image", img)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite("painting.png", imgCanvas)
        print("Drawing saved as painting.png!")

cap.release()
cv2.destroyAllWindows()
