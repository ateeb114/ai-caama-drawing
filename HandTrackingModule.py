import cv2
import mediapipe as mp
import os

class handDetector():
    def __init__(self, mode=False, maxHands=1, modelComplexity=1, detectionCon=0.7, trackCon=0.5):
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        # Use the new MediaPipe Tasks API (mp.solutions is removed in 0.10.33+)
        base_options = mp.tasks.BaseOptions(
            model_asset_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hand_landmarker.task')
        )
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=self.maxHands,
            min_hand_detection_confidence=self.detectionCon,
            min_hand_presence_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.tipIds = [4, 8, 12, 16, 20]
        self.lmList = []
        self._frame_ts = 0

        # Hand connection pairs for drawing (same as the old HAND_CONNECTIONS)
        self.HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),     # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),     # Index
            (0, 9), (9, 10), (10, 11), (11, 12), # Middle
            (0, 13), (13, 14), (14, 15), (15, 16), # Ring
            (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
            (5, 9), (9, 13), (13, 17),            # Palm
        ]

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)

        self._frame_ts += 33  # ~30fps increment in milliseconds
        self.results = self.detector.detect_for_video(mp_image, self._frame_ts)

        h, w, c = img.shape
        if self.results.hand_landmarks:
            for hand_lms in self.results.hand_landmarks:
                if draw:
                    # Draw landmarks
                    points = []
                    for lm in hand_lms:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        points.append((cx, cy))
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

                    # Draw connections
                    for conn in self.HAND_CONNECTIONS:
                        if conn[0] < len(points) and conn[1] < len(points):
                            cv2.line(img, points[conn[0]], points[conn[1]], (0, 255, 0), 2)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        self.lmList = []
        if self.results.hand_landmarks:
            if handNo < len(self.results.hand_landmarks):
                myHand = self.results.hand_landmarks[handNo]
                h, w, c = img.shape
                for idx, lm in enumerate(myHand):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    self.lmList.append([idx, cx, cy])
                    if draw:
                        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
        return self.lmList

    def fingersUp(self):
        fingers = []
        # Thumb
        if self.lmList[self.tipIds[0]][1] < self.lmList[self.tipIds[0] - 1][1]:
            fingers.append(1)
        else:
            fingers.append(0)

        # 4 Fingers
        for id in range(1, 5):
            if self.lmList[self.tipIds[id]][2] < self.lmList[self.tipIds[id] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

def main():
    cap = cv2.VideoCapture(0)
    detector = handDetector()
    while True:
        success, img = cap.read()
        if not success:
            break
        img = detector.findHands(img)
        lmList = detector.findPosition(img)
        if len(lmList) != 0:
            print(lmList[4])

        cv2.imshow("Image", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

if __name__ == "__main__":
    main()
