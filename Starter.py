from cmu_graphics import *
import cv2
import mediapipe as mp
import joblib

from PIL import Image as PILImage
from ASLto import translateFromASL

#For Parralel Processing
import threading
import queue




def onAppStart(app):
    app.color = 'gray'   
    app.insideBoxOne = False
    app.insideBoxTwo = False
    app.translateToASL = False
    app.translateFromASL = False
    app.text = ''
    app.stepsPerSecond = 30
    app.stepCount = 0
    app.keys = set()
    app.dashOpacity = 50
    app.dashDo = 2
    app.backgroundColor = rgb(245, 245, 250)  
    app.primaryColor = rgb(70, 130, 180)      # Blue
    app.accentColor = rgb(255, 140, 0)        # Dark orange
    app.textColor = rgb(50, 50, 50)           # Dark gray 
    # Button hover effects
    app.buttonGrowFactor = 1.05
    app.buttonOneScale = 1.0
    app.buttonTwoScale = 1.0
    # Animation variables
    app.titleY = -50  
    app.buttonsOpacity = 0
    app.showIntroAnimation = True
    # Button shadow effect
    app.shadowOffset = 5
    app.shadowOpacity = 30
    
    frameAppStart(app)
    cameraModel(app)

def cameraModel(app):
    #Camera and ASL model
    app.cap = cv2.VideoCapture(0)
    app.model = joblib.load('asl_knn_model.pkl')
    app.hands = mp.solutions.hands.Hands(static_image_mode=False,
                                          max_num_hands=1)
    app.mp_draw = mp.solutions.drawing_utils
    app.prediction = ''
    app.videoFrame = None

def frameAppStart(app):
    app.frame_queue = queue.Queue()
    app.prediction_queue = queue.Queue()
    app.stablePrediction = '' 
    app.predictionCount = 0  
    app.stabilizationThreshold = 10
    app.resetButtonX = app.width - 70
    app.resetButtonY = app.height - 40
    #Translate to ASL Variables 
    app.imageDict = {
        'A': 'A.png','B': 'B.png','C': 'C.png', 'D': 'D.png', 'E': 'E.png',
        'F': 'F.png','G': 'G.png','H': 'H.png','I': 'I.png','J': 'J.png',
        'K': 'K.png','L': 'L.png','M': 'M.png','N': 'N.png','O': 'O.png',
        'P': 'P.png','Q': 'Q.png','R': 'R.png','S': 'S.png','T': 'T.png',
        'U': 'U.png','V': 'V.png','W': 'W.png','X': 'X.png','Y': 'Y.png',
        'Z': 'Z.png',
    }
    app.startASL = False
    app.word = ''
#Allows for the video processing to run in a separate thread
#Used AI to help build this function
def videoProcessingThread(app, frame_queue, prediction_queue):
    frameCounter = 0
    while app.translateFromASL:
        success, img = app.cap.read()
        if success:
            img = cv2.resize(img, (320, 240))
            # Process every 5th frame to reduce load
            if frameCounter % 5 == 0:
                prediction, transImg = translateFromASL(img, app.model, 
                                                        app.hands, app.mp_draw)
                frame_queue.put(transImg)
                prediction_queue.put(prediction)
            frameCounter += 1



def onKeyPress(app, key):
    if (app.translateToASL and (key.isalpha() or key.isspace()) and 
        key != 'enter'):
        if key == 'space':
            app.text += ' '
        elif key == 'backspace':
            app.text = app.text[:-1]
        else:
            app.text += key
    elif app.translateToASL and key == 'enter':
        app.startASL = True




def onMouseMove(app, mouseX, mouseY):
    app.insideBoxOne = ((app.width/2 - app.width/4 < mouseX < app.width/2 + 
                         app.width/4) and (app.height*0.3125 - app.height/8 < 
                        mouseY < app.height*0.3125 + app.height/8))
    app.insideBoxTwo = ((app.width/2 - app.width/4 < mouseX < app.width/2 + 
                         app.width/4) and (app.height*0.6875 - app.height/8 < 
                        mouseY < app.height*0.6875 + app.height/8))



def onStep(app):
    app.stepCount += 1
    if app.dashOpacity <= 8:
        app.dashDo = -1 * app.dashDo
    elif app.dashOpacity >= 80:
        app.dashDo = -1 * app.dashDo
    app.dashOpacity += app.dashDo
    if app.stepCount % 5 == 0 and app.translateFromASL:
        if not app.frame_queue.empty():
            transImg = app.frame_queue.get()
            imgRgb = cv2.cvtColor(transImg, cv2.COLOR_BGR2RGB)
            pilImage = PILImage.fromarray(imgRgb)
            tempPath = "temp_image.png"
            pilImage.save(tempPath)
            app.videoFrame = tempPath

        if not app.prediction_queue.empty():
            prediction = app.prediction_queue.get()

            if prediction == app.stablePrediction:
                app.predictionCount += 1
                if app.predictionCount >= app.stabilizationThreshold:
                    if len(app.word) >= 0:
                        app.word += prediction
                        app.predictionCount = 0 
            else:
                app.stablePrediction = prediction
                app.predictionCount = 1 
    buttonHover(app)

def buttonHover(app):
    if app.showIntroAnimation: 
        if app.titleY < app.width * 0.07:
            app.titleY += 5
        else:
            if app.buttonsOpacity < 100:
                app.buttonsOpacity += 2
            else:
                app.showIntroAnimation = False
    # Button hover animation
    if app.insideBoxOne:
        if app.buttonOneScale < app.buttonGrowFactor:
            app.buttonOneScale += 0.01
    else:
        if app.buttonOneScale > 1.0:
            app.buttonOneScale -= 0.01

    if app.insideBoxTwo:
        if app.buttonTwoScale < app.buttonGrowFactor:
            app.buttonTwoScale += 0.01
    else:
        if app.buttonTwoScale > 1.0:
            app.buttonTwoScale -= 0.01


def onMousePress(app, mouseX, mouseY):
    if ((app.width/2 - app.width/4 < mouseX < app.width/2 + app.width/4 and
        app.height*0.3125 - app.height/8 < mouseY < app.height*0.3125 + 
        app.height/8) and app.translateFromASL == False):
        app.translateToASL = True
    elif (app.width/2 - app.width/4 < mouseX < app.width/2 + app.width/4 and
          app.height*0.6875 - app.height/8 < mouseY < app.height*0.6875 + 
          app.height/8 and app.translateToASL == False):
        app.translateFromASL = True

        if not hasattr(app, 'video_thread') or not app.video_thread.is_alive():
            app.video_thread = threading.Thread(
                target=videoProcessingThread, 
                args=(app, app.frame_queue, app.prediction_queue)
            )
            app.video_thread.start()


    elif (app.translateFromASL and 
        app.resetButtonX - 40 < mouseX < app.resetButtonX + 40 and
        app.resetButtonY - 20 < mouseY < app.resetButtonY + 20):
        app.word = ""  # Reset the prediction word
        app.prediction = ""

    elif (32.5 < mouseX < 102.5 and app.height-60 < mouseY < app.height-20):
        app.translateToASL = False
        app.translateFromASL = False
        app.text = ''

def drawOpeningScreen1(app):
    drawRect(0, 0, app.width, app.height, fill=app.backgroundColor)
        
    for i in range(5):
        drawCircle(0, 0, 100 + i*50, fill=None, 
                      border=app.primaryColor, borderWidth=1, opacity=10)
        drawCircle(app.width, app.height, 100 + i*50, fill=None, 
                      border=app.primaryColor, borderWidth=1, opacity=10)
        
        
    drawLabel('ASL Translator', app.width/2, app.titleY, 
                  size=app.width*0.075, bold=True, fill=app.primaryColor)
        
       
    drawLabel('Learn and communicate with American Sign Language', 
                  app.width/2, app.titleY + 40, size=app.width*0.02, 
                  fill=app.textColor, italic=True, opacity=app.buttonsOpacity)

def drawFirstScreen(app): #Claude AI used for ideas and math proportions
    if not app.translateToASL and not app.translateFromASL:
        #Actual code was written by us
        drawOpeningScreen1(app)
        
        buttonWidth = app.width/2
        buttonHeight = app.height/4
        
        drawRect(app.width/2 + app.shadowOffset, 
                app.height*0.3125 + app.shadowOffset,
                buttonWidth * app.buttonOneScale, 
                buttonHeight * app.buttonOneScale,
                fill='black', align='center', opacity=app.shadowOpacity)
        
        drawRect(app.width/2 + app.shadowOffset, 
                app.height*0.6875 + app.shadowOffset,
                buttonWidth * app.buttonTwoScale, 
                buttonHeight * app.buttonTwoScale,
                fill='black', align='center', opacity=app.shadowOpacity)
        
        drawRect(app.width/2, app.height*0.3125, buttonWidth * 
                 app.buttonOneScale, buttonHeight * app.buttonOneScale,
                 fill=app.primaryColor, border=None, align='center', 
                 opacity=app.buttonsOpacity)
        drawRect(app.width/2, app.height*0.6875, buttonWidth * 
                 app.buttonTwoScale, buttonHeight * app.buttonTwoScale,fill=
                 app.accentColor, border=None, align='center', 
                 opacity=app.buttonsOpacity)
        drawFirstHelper(app)
       
        
def drawFirstHelper(app):
    drawLabel('Translate to ASL', app.width/2, app.height*0.3125, 
                  bold=True, size=app.width*0.05, fill='white', 
                  opacity=app.buttonsOpacity)
    drawLabel('Translate from ASL', app.width/2, app.height*0.6875, 
                bold=True, size=app.width*0.05, fill='white', 
                opacity=app.buttonsOpacity)
    
    
    handSize = 30
    drawOval(app.width*0.85, app.height*0.15, handSize*1.2, handSize*2, 
            rotateAngle=15, fill=app.primaryColor, opacity=50)
    drawOval(app.width*0.15, app.height*0.85, handSize*1.2, handSize*2, 
            rotateAngle=-15, fill=app.accentColor, opacity=50)



def drawTranslateToASL(app): #Claude AI used for ideas and math proportions
    if app.translateToASL: #Actual code was written by us
        drawRect(0, 0, app.width, app.height, fill=app.backgroundColor)
        drawLabel('Translate to ASL', app.width/2, app.width*0.07, 
                  size=app.width*0.075, bold=True, fill=app.primaryColor)
        
        drawLabel('Type text below and press Enter to see the ASL signs', 
                 app.width/2, app.height*0.16, size=14, fill=app.textColor)
        
        lineX = app.width*0.1425 + 9.5 * len(app.text)
        drawRect(app.width/2, app.height/4, app.width*0.75, app.height/8, 
                 fill=rgb(245, 245, 245), border=app.primaryColor, 
                 borderWidth=2, align='center')
        
        drawLabel(app.text, app.width*0.14, app.height/4, size=app.width*0.05,
                 align='left', fill=app.textColor)
        
        drawLine(lineX, app.height*0.2, lineX, app.height*0.3,
                opacity=app.dashOpacity, lineWidth=2, fill=app.primaryColor)
        
        drawRect(70, app.height - 40, 75, 40, fill=app.accentColor, 
                     opacity=90, align='center', border=None)
        drawLabel('Back', 70, app.height - 40, size=20, bold=True, fill='white')
        startASL(app)

def startASL(app):
    imageFolder = 'ASL handlib/'        
    if app.startASL:
        images = createASL(app, app.text)
        
        drawRect(app.width/2, app.height*0.6, 
                app.width*0.85, app.height*0.5,
                fill=rgb(250, 250, 255), border=app.primaryColor,
                align='center', opacity=80)
        drawLabel('ASL Translation:', app.width*0.15, app.height*0.45, 
                    size=app.width*0.03, fill=app.primaryColor, align='left')
        

        if len(images) > 0:
            availableWidth = app.width * 0.8
            spacing = availableWidth / len(images)
            maxCircleRadius = 50
            circleRadius = min(maxCircleRadius, spacing * 0.4)
            imageWidth = circleRadius * 1.5
            spacing = max(spacing, circleRadius * 2 + 10) 
            
            startX = app.width * 0.1 + circleRadius  

            for i in range(len(images)):
                xPosition = startX + i * spacing
                drawCircle(xPosition, app.height * 0.6, circleRadius, 
                            fill='white', border=app.primaryColor)
                
                drawImage(imageFolder + images[i], 
                            xPosition, app.height * 0.6,
                            width=imageWidth, height=imageWidth, 
                            align='center')
                
                if i < len(app.text):
                    drawLabel(app.text[i].upper(), xPosition, 
                                app.height * 0.6 + circleRadius + 10, 
                                size=app.width * 0.02, bold=True, 
                                fill=app.textColor)
        

def translateToASLHelper1(app):
    drawRect(0, 0, app.width, app.height, fill=app.backgroundColor)
        
    drawLabel('Translate from ASL', app.width/2, app.width*0.07, 
                  size=app.width*0.075, bold=True, fill=app.accentColor)
        
    drawLine(app.width*0.3, app.width*0.07 + 40, 
                app.width*0.7, app.width*0.07 + 40,
                lineWidth=2, fill=app.accentColor, opacity=50, dashes=True)
        
    drawLabel('Show hand signs to the camera', 
                 app.width/2, app.height*0.18, size=app.width*0.025, 
                 fill=app.textColor)
    
def translateToASLHelper2(app):
    drawRect(app.width/2, app.height-60, app.width*0.8, 50, 
                     fill=rgb(245, 245, 255), border=app.accentColor,
                     align='center')
    drawLabel(f"Prediction: {app.word}", app.width/2, app.height-60, 
                 size=app.width*0.04, bold=True, fill=app.textColor)
    drawLabel("Please use right Hand Only", app.width/2, app.height-30,
                 size=app.width*0.02, fill=app.textColor,bold=True)
        
    drawRect(70, app.height - 40, 75, 40, fill=app.accentColor, 
                     opacity=90, align='center', border=None)
    drawLabel('Back', 70, app.height - 40, size=20, bold=True, fill='white')

    drawRect(app.resetButtonX, app.resetButtonY, 80, 40, 
                fill=rgb(220, 53, 69), opacity=90, align='center', border=None)
    drawLabel('Reset', app.resetButtonX, app.resetButtonY, 
                 size=20, bold=True, fill='white')

def drawTranslateFromASL(app): #Claude AI used for ideas and math proportions
    if app.translateFromASL: #Actual code was written by us
        translateToASLHelper1(app)
        
        if app.videoFrame:
            # Frame shadow
            drawRect(app.width/2 + 5, app.height/2 + 5, 310, 310, 
                    fill='black', opacity=20, align='center')
            # Frame border
            drawRect(app.width/2, app.height/2, 320, 320, 
                    fill=None, border=app.accentColor, 
                    borderWidth=3, align='center')
            # Video feed
            drawImage(app.videoFrame, app.width/2, app.height/2, 
                     width=300, height=300, align='center')
        else:
           
            drawRect(app.width/2, app.height/2, 300, 300, 
                    fill=rgb(220, 220, 220), align='center')
            drawLabel('Camera initializing...', app.width/2, app.height/2, 
                     size=app.width*0.03, fill=app.textColor)
        
        translateToASLHelper2(app)
        
        
        drawRect(70, app.height - 40, 75, 40, fill=app.accentColor, 
                     opacity=90, align='center', border=None)
        drawLabel('Back', 70, app.height - 40, size=20, bold=True, fill='white')



#Translate into ASL code
def createASL(app,text):
    aslImages = []
    for char in text.upper():
        if char in app.imageDict:
            aslImages.append(app.imageDict[char])
    return aslImages

        


def redrawAll(app):
    drawFirstScreen(app)
    drawTranslateToASL(app)
    drawTranslateFromASL(app)

def main():
    runApp()

main()