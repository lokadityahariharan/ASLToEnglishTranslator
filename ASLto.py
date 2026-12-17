import cv2
import numpy as np

def normalizeLandmarks(landmarks):
    landmarks = np.array(landmarks).reshape(-1, 3)
    base = landmarks[0]
    norm = landmarks - base 
    return norm.flatten().tolist()


def translateFromASL(img,model,hands,mp_draw):

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(imgRGB)

    prediction = ''


    if result.multi_hand_landmarks:
        for handLandmarks in result.multi_hand_landmarks:
            #Uncomment the following line to draw the points on the hand
            #mp_draw.draw_landmarks(img, hand_landmarks, 
            #                       mp.solutions.hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in handLandmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z]) 

            norm = normalizeLandmarks(landmarks)
            prediction = model.predict([norm])[0]


    #If you want to draw the prediction on the image:
    #uncomment the following lines
    #if prediction:
    #    cv2.putText(img, f'Prediction: {prediction}', (10, 50), 
    #                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    return prediction, img
