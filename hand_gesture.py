import cv2
import numpy as np
import mediapipe as mp
import pyautogui
import time
import math

# --- SETTINGS ---
wCam, hCam = 640, 480
FRAME_REDUCTION = 100
SMOOTHING_VALUE = 6
CLICK_THRESHOLD = 40  # Distance for left click (index-middle pinch)
PINCH_THRESHOLD = 50  # Distance for right click (thumb-index pinch)


class HandDetector:
    def __init__(self, mode=False, maxHands=1, detectionCon=0.7, trackCon=0.7):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils
        self.tipIds = [4, 8, 12, 16, 20]
        self.lmList = []

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        self.lmList = []
        if self.results.multi_hand_landmarks:
            if handNo < len(self.results.multi_hand_landmarks):
                myHand = self.results.multi_hand_landmarks[handNo]
                for id, lm in enumerate(myHand.landmark):
                    h, w, c = img.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    self.lmList.append([id, cx, cy])
        return self.lmList

    def fingersUp(self):
        fingers = []
        if len(self.lmList) < 21:
            return [0, 0, 0, 0, 0]

        # Thumb (for mirrored/right hand view)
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

    def findDistance(self, p1, p2, img=None, draw=True):
        if len(self.lmList) < 21:
            return 0, img, [0, 0, 0, 0, 0, 0]

        x1, y1 = self.lmList[p1][1:]
        x2, y2 = self.lmList[p2][1:]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if img is not None and draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.circle(img, (x1, y1), 8, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 8, (255, 0, 255), cv2.FILLED)
            cv2.circle(img, (cx, cy), 8, (0, 0, 255), cv2.FILLED)

        length = math.hypot(x2 - x1, y2 - y1)
        return length, img, [x1, y1, x2, y2, cx, cy]


def main():
    # Camera Setup
    cap = cv2.VideoCapture(0)
    cap.set(3, wCam)
    cap.set(4, hCam)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    detector = HandDetector(maxHands=1)
    wScr, hScr = pyautogui.size()

    # Cursor position
    pLocX, pLocY = wScr // 2, hScr // 2
    cLocX, cLocY = wScr // 2, hScr // 2

    # === STATE VARIABLES ===
    is_dragging = False

    # Cooldowns
    last_click_time = 0
    last_right_click_time = 0
    CLICK_COOLDOWN = 0.3
    RIGHT_CLICK_COOLDOWN = 0.5

    # Scroll variables
    scroll_start_y = None
    last_scroll_time = 0
    SCROLL_COOLDOWN = 0.05

    # PyAutoGUI settings
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0

    print("\n" + "=" * 55)
    print("       HAND GESTURE MOUSE CONTROLLER")
    print("=" * 55)
    print("\n  GESTURE CONTROLS:")
    print("  ─────────────────────────────────────────────")
    print("  ☝️  INDEX only              →  Move Cursor")
    print("  ✌️  INDEX + MIDDLE          →  Left Click")
    print("  🤟 INDEX + MIDDLE + RING   →  Left Drag")
    print("  👌 THUMB + INDEX (pinch)   →  Right Click")
    print("  🖐️  ALL 5 FINGERS open      →  Scroll Up/Down")
    print("  ─────────────────────────────────────────────")
    print("\n  Press 'Q' to quit")
    print("=" * 55 + "\n")

    while True:
        success, img = cap.read()
        if not success:
            print("Camera error!")
            break

        # Mirror the image
        img = cv2.flip(img, 1)

        # Find hands
        img = detector.findHands(img)
        lmList = detector.findPosition(img, draw=False)

        # Draw active zone
        cv2.rectangle(img, (FRAME_REDUCTION, FRAME_REDUCTION),
                      (wCam - FRAME_REDUCTION, hCam - FRAME_REDUCTION),
                      (0, 255, 0), 2)

        current_time = time.time()

        if len(lmList) >= 21:
            # Get finger positions
            thumb_x, thumb_y = lmList[4][1:]  # Thumb tip
            index_x, index_y = lmList[8][1:]  # Index tip
            middle_x, middle_y = lmList[12][1:]  # Middle tip
            ring_x, ring_y = lmList[16][1:]  # Ring tip
            pinky_x, pinky_y = lmList[20][1:]  # Pinky tip

            # Get finger states
            fingers = detector.fingersUp()
            thumb, index, middle, ring, pinky = fingers
            total_fingers = sum(fingers)

            # Calculate distances
            thumb_index_dist = math.hypot(thumb_x - index_x, thumb_y - index_y)
            index_middle_dist = math.hypot(index_x - middle_x, index_y - middle_y)

            # Current gesture (for display)
            current_mode = "IDLE"
            mode_color = (128, 128, 128)

            # ══════════════════════════════════════════════════════════
            # GESTURE 5: SCROLL MODE (All 5 fingers up - open palm)
            # Priority: Highest (check first)
            # ══════════════════════════════════════════════════════════
            if thumb == 1 and index == 1 and middle == 1 and ring == 1 and pinky == 1:
                current_mode = "SCROLL"
                mode_color = (0, 255, 255)

                # Release drag if active
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False

                # Initialize scroll reference point
                if scroll_start_y is None:
                    scroll_start_y = index_y

                # Calculate scroll based on hand movement
                scroll_delta = scroll_start_y - index_y

                if current_time - last_scroll_time > SCROLL_COOLDOWN:
                    if abs(scroll_delta) > 8:  # Dead zone
                        # Positive delta = hand moved up = scroll up
                        # Negative delta = hand moved down = scroll down
                        scroll_amount = int(scroll_delta / 4)
                        scroll_amount = max(-15, min(15, scroll_amount))  # Limit speed

                        if scroll_amount != 0:
                            pyautogui.scroll(scroll_amount)
                            scroll_start_y = index_y  # Update reference
                            last_scroll_time = current_time

                # Visual feedback
                cv2.putText(img, "SCROLL MODE", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, mode_color, 2)

                # Draw scroll direction indicator
                if scroll_delta > 8:
                    cv2.arrowedLine(img, (wCam - 50, hCam // 2),
                                    (wCam - 50, hCam // 2 - 50), (0, 255, 0), 3)
                    cv2.putText(img, "UP", (wCam - 70, hCam // 2 - 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                elif scroll_delta < -8:
                    cv2.arrowedLine(img, (wCam - 50, hCam // 2),
                                    (wCam - 50, hCam // 2 + 50), (0, 255, 0), 3)
                    cv2.putText(img, "DOWN", (wCam - 80, hCam // 2 + 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                # Draw open palm indicator
                for i, (fx, fy) in enumerate([(thumb_x, thumb_y), (index_x, index_y),
                                              (middle_x, middle_y), (ring_x, ring_y),
                                              (pinky_x, pinky_y)]):
                    cv2.circle(img, (fx, fy), 10, (0, 255, 255), cv2.FILLED)

            # ══════════════════════════════════════════════════════════
            # GESTURE 4: RIGHT CLICK (Thumb + Index pinch)
            # Only when middle, ring, pinky are DOWN
            # ══════════════════════════════════════════════════════════
            elif thumb_index_dist < PINCH_THRESHOLD and middle == 0 and ring == 0 and pinky == 0:
                current_mode = "RIGHT CLICK"
                mode_color = (255, 0, 128)
                scroll_start_y = None

                # Release drag if active
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False

                # Visual feedback - draw pinch
                cv2.line(img, (thumb_x, thumb_y), (index_x, index_y), mode_color, 3)
                cv2.circle(img, (thumb_x, thumb_y), 12, mode_color, cv2.FILLED)
                cv2.circle(img, (index_x, index_y), 12, mode_color, cv2.FILLED)

                # Perform right click with cooldown
                if current_time - last_right_click_time > RIGHT_CLICK_COOLDOWN:
                    pyautogui.rightClick()
                    last_right_click_time = current_time
                    cv2.putText(img, "RIGHT CLICKED!", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    print("Right Click!")
                else:
                    cv2.putText(img, "RIGHT CLICK MODE", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, mode_color, 2)

            # ══════════════════════════════════════════════════════════
            # GESTURE 3: DRAG MODE (Index + Middle + Ring up)
            # Pinky must be DOWN
            # ══════════════════════════════════════════════════════════
            elif index == 1 and middle == 1 and ring == 1 and pinky == 0:
                current_mode = "DRAG"
                mode_color = (255, 0, 255)
                scroll_start_y = None

                # Start drag if not already dragging
                if not is_dragging:
                    pyautogui.mouseDown()
                    is_dragging = True
                    print("Drag Started!")

                # Move cursor while dragging
                x3 = np.interp(index_x, (FRAME_REDUCTION, wCam - FRAME_REDUCTION), (0, wScr))
                y3 = np.interp(index_y, (FRAME_REDUCTION, hCam - FRAME_REDUCTION), (0, hScr))
                cLocX = pLocX + (x3 - pLocX) / SMOOTHING_VALUE
                cLocY = pLocY + (y3 - pLocY) / SMOOTHING_VALUE
                cLocX = max(0, min(cLocX, wScr - 1))
                cLocY = max(0, min(cLocY, hScr - 1))
                pyautogui.moveTo(cLocX, cLocY)
                pLocX, pLocY = cLocX, cLocY

                # Visual feedback
                cv2.putText(img, "DRAGGING...", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, mode_color, 2)
                cv2.circle(img, (index_x, index_y), 15, mode_color, cv2.FILLED)
                cv2.circle(img, (middle_x, middle_y), 15, mode_color, cv2.FILLED)
                cv2.circle(img, (ring_x, ring_y), 15, mode_color, cv2.FILLED)

            # ══════════════════════════════════════════════════════════
            # GESTURE 2: LEFT CLICK (Index + Middle up, pinch to click)
            # Ring and Pinky must be DOWN
            # ══════════════════════════════════════════════════════════
            elif index == 1 and middle == 1 and ring == 0 and pinky == 0:
                scroll_start_y = None

                # Release drag if was dragging
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False
                    print("Drag Released!")

                # Move cursor
                x3 = np.interp(index_x, (FRAME_REDUCTION, wCam - FRAME_REDUCTION), (0, wScr))
                y3 = np.interp(index_y, (FRAME_REDUCTION, hCam - FRAME_REDUCTION), (0, hScr))
                cLocX = pLocX + (x3 - pLocX) / SMOOTHING_VALUE
                cLocY = pLocY + (y3 - pLocY) / SMOOTHING_VALUE
                cLocX = max(0, min(cLocX, wScr - 1))
                cLocY = max(0, min(cLocY, hScr - 1))
                pyautogui.moveTo(cLocX, cLocY)
                pLocX, pLocY = cLocX, cLocY

                # Draw connection line
                length, img, lineInfo = detector.findDistance(8, 12, img)

                # Check if fingers are pinched for click
                if length < CLICK_THRESHOLD:
                    current_mode = "CLICKING"
                    mode_color = (0, 255, 0)

                    # Perform click with cooldown
                    if current_time - last_click_time > CLICK_COOLDOWN:
                        pyautogui.click()
                        last_click_time = current_time
                        cv2.putText(img, "LEFT CLICKED!", (20, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        print("Left Click!")
                    else:
                        cv2.putText(img, "CLICK MODE", (20, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, mode_color, 2)

                    # Green circle when clicked
                    cv2.circle(img, (lineInfo[4], lineInfo[5]), 15, (0, 255, 0), cv2.FILLED)
                else:
                    current_mode = "CLICK READY"
                    mode_color = (0, 200, 255)
                    cv2.putText(img, "CLICK READY (pinch to click)", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)

            # ══════════════════════════════════════════════════════════
            # GESTURE 1: MOVE CURSOR (Only Index finger up)
            # ══════════════════════════════════════════════════════════
            elif index == 1 and middle == 0 and ring == 0 and pinky == 0:
                current_mode = "MOVE"
                mode_color = (255, 255, 0)
                scroll_start_y = None

                # Release drag if was dragging
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False

                # Convert coordinates
                x3 = np.interp(index_x, (FRAME_REDUCTION, wCam - FRAME_REDUCTION), (0, wScr))
                y3 = np.interp(index_y, (FRAME_REDUCTION, hCam - FRAME_REDUCTION), (0, hScr))

                # Smooth movement
                cLocX = pLocX + (x3 - pLocX) / SMOOTHING_VALUE
                cLocY = pLocY + (y3 - pLocY) / SMOOTHING_VALUE

                # Clamp to screen bounds
                cLocX = max(0, min(cLocX, wScr - 1))
                cLocY = max(0, min(cLocY, hScr - 1))

                # Move mouse
                pyautogui.moveTo(cLocX, cLocY)
                pLocX, pLocY = cLocX, cLocY

                # Visual feedback
                cv2.circle(img, (index_x, index_y), 18, mode_color, cv2.FILLED)
                cv2.circle(img, (index_x, index_y), 22, (255, 255, 255), 2)
                cv2.putText(img, "MOVING CURSOR", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, mode_color, 2)

            # ══════════════════════════════════════════════════════════
            # NO GESTURE / IDLE (Fist or unrecognized)
            # ══════════════════════════════════════════════════════════
            else:
                current_mode = "IDLE"
                mode_color = (128, 128, 128)
                scroll_start_y = None

                # Release drag if was dragging
                if is_dragging:
                    pyautogui.mouseUp()
                    is_dragging = False
                    print("Drag Released (idle)")

                cv2.putText(img, "IDLE (show gesture)", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, mode_color, 2)

            # ══════════════════════════════════════════════════════════
            # DRAW STATUS INFO
            # ══════════════════════════════════════════════════════════

            # Draw finger status
            finger_names = ["T", "I", "M", "R", "P"]
            for i, (name, state) in enumerate(zip(finger_names, fingers)):
                color = (0, 255, 0) if state == 1 else (0, 0, 255)
                cv2.rectangle(img, (10 + i * 45, hCam - 45), (50 + i * 45, hCam - 10), color, -1)
                cv2.putText(img, name, (20 + i * 45, hCam - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Draw mode indicator box
            cv2.rectangle(img, (10, 60), (250, 90), (0, 0, 0), -1)
            cv2.rectangle(img, (10, 60), (250, 90), mode_color, 2)
            cv2.putText(img, f"Mode: {current_mode}", (15, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2)

            # Draw drag status
            drag_color = (0, 255, 0) if is_dragging else (100, 100, 100)
            cv2.putText(img, f"Drag: {'ON' if is_dragging else 'OFF'}", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, drag_color, 1)

            # Draw cursor position
            cv2.putText(img, f"Cursor: ({int(cLocX)}, {int(cLocY)})", (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        else:
            # No hand detected
            scroll_start_y = None

            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False

            cv2.putText(img, "No Hand Detected - Show Your Hand", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(img, "Keep hand inside green box", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

        # Draw gesture guide (right side)
        guide_x = wCam - 200
        cv2.rectangle(img, (guide_x - 10, 10), (wCam - 10, 160), (30, 30, 30), -1)
        cv2.putText(img, "GESTURES:", (guide_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(img, "1 Finger: Move", (guide_x, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.putText(img, "2 Fingers: Click", (guide_x, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
        cv2.putText(img, "3 Fingers: Drag", (guide_x, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        cv2.putText(img, "Thumb+Index: R-Click", (guide_x, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 128), 1)
        cv2.putText(img, "5 Fingers: Scroll", (guide_x, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(img, "Press Q to Quit", (guide_x, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)

        # Show frame
        cv2.imshow("Hand Gesture Mouse Controller", img)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    print("\nShutting down...")
    if is_dragging:
        pyautogui.mouseUp()
    cap.release()
    cv2.destroyAllWindows()
    print("Goodbye!")


if __name__ == "__main__":
    main()