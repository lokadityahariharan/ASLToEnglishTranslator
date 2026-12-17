from cmu_graphics import *

imageFolder = 'ASL handlib/'



def onAppStart(app):
    app.imageDict = {
        'A': 'A.png',
        'B': 'B.png',
        'C': 'C.png',
        'D': 'D.png',
        'E': 'E.png',
        'F': 'F.png',
        'G': 'G.png',
        'H': 'H.png',
        'I': 'I.png',
        'J': 'J.png',
        'K': 'K.png',
        'L': 'L.png',
        'M': 'M.png',
        'N': 'N.png',
        'O': 'O.png',
        'P': 'P.png',
        'Q': 'Q.png',
        'R': 'R.png',
        'S': 'S.png',
        'T': 'T.png',
        'U': 'U.png',
        'V': 'V.png',
        'W': 'W.png',
        'X': 'X.png',
        'Y': 'Y.png',
        'Z': 'Z.png',
    }


    

def createASL(app,text):
    aslImages = []
    for char in text.upper():
        if char in app.imageDict:
            aslImages.append(app.imageDict[char])
    return aslImages

def showImages(app, imageList):
    drawImage(imageFolder + imageList[app.currIndex], app.width/2, 
              app.height/2, width=100, height=100,align='center')
        


def translateASL(app,text):
    drawRect(0, 0, app.width, app.height, fill='white')

    images = createASL(app,text)
    showImages(app, images)
