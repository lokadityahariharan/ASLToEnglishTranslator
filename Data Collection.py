import cv2
import mediapipe as mp
import csv

def normalizeLandmarks(landmarks):
    baseX, baseY, baseZ = landmarks[0:3]
    return [(landmarks[i] - baseX, landmarks[i+1] - baseY, 
             landmarks[i+2] - baseZ) 
            for i in range(0, len(landmarks), 3)]

def processFrame(frame, hands, mpDraw):
    frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frameRGB)
    landmarksList = []

    if result.multi_hand_landmarks:
        for handLandmarks in result.multi_hand_landmarks:
            mpDraw.draw_landmarks(frame, handLandmarks, 
                                  mp.solutions.hands.HAND_CONNECTIONS)
            landmarks = [coord for lm in handLandmarks.landmark for coord in (
                lm.x, lm.y, lm.z)]
            landmarksList.append(normalizeLandmarks(landmarks))
    return frame, landmarksList

def saveLandmarks(writer, landmarks, key):
    label = chr(key).upper()
    for norm in landmarks:
        writer.writerow([coord for point in norm for coord in point] + [label])
    print(f"Saved: {label}")

def main():
    cap = cv2.VideoCapture(0)
    hands = mp.solutions.hands.Hands(max_num_hands=1)
    mpDraw = mp.solutions.drawing_utils

    with open('asl_data.csv', 'a', newline='') as f:
        writer = csv.writer(f)
        print("Press A-Z to label the hand sign, or 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame, landmarks = processFrame(frame, hands, mpDraw)
            key = cv2.waitKey(1) & 0xFF

            if 97 <= key <= 122:  # a-z
                saveLandmarks(writer, landmarks, key)
            elif key == ord('q'):  # Quit
                break

            cv2.imshow("Collect ASL Data - Press A-Z to Label", frame)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()