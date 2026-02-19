from scipy.spatial import distance as dist #to find the distance of the coordinates
import dlib #face detection and landmarks on face
import cv2 #frame acquit
import imutils #resize
from imutils import face_utils #get the coordinates of different parts
import winsound
frequency=2500
duration=1000

def eye_aspect_ratio(eye):
    #vertical
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    #horizontal
    C = dist.euclidean(eye[0], eye[3])
    EAR = (A + B) / (2.0 * C)
    return EAR

EYE_AR_THRESH = 0.25 #distance between vertical eye coordinate threshold       
EYE_AR_CONSEC_FRAMES = 20 #consecutive frames for eye closure

COUNTER = 0

print("[INFO] Loading predictor...")
detector = dlib.get_frontal_face_detector() #face detection algorithm
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat") #facial landmarks algorithm

#get the coordinates of left and right eye
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

cam = cv2.VideoCapture(0) #initializing the camera

while True: #read frame from camera
    ret, frame = cam.read()
    if not ret:
        print("Camera not found")
        break

    frame = imutils.resize(frame, width=600)  #resizing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) #color changes to gray
    rects = detector(gray, 0) #detect the face

    for rect in rects:
        shape = predictor(gray, rect) #Use the predictor to find the 68 facial landmark points on the detected face
        shape = face_utils.shape_to_np(shape) #Convert the landmark points to a NumPy array for easy slicing

        # Extract the coordinates for the right eye and left eye (6 points)
        leftEye = shape[lStart:lEnd] 
        rightEye = shape[rStart:rEnd]
        
        #Compute the Eye Aspect Ratio for the left eye and right eye 
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        EAR = (leftEAR + rightEAR) / 2.0 #Take the average of both eyes to get a stable EAR value

        if EAR < EYE_AR_THRESH: #If eyes appear closed (EAR smaller than set threshold)
            COUNTER += 1 # Increase the counter for consecutive frames with closed eyes

            if COUNTER >= EYE_AR_CONSEC_FRAMES: #If eyes were closed for enough frames → drowsiness detected
                cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2) #Display red alert text on the frame
                winsound.Beep(frequency, duration)
                print('\a') #Produce a beep sound using system alert tone  
        else:
            COUNTER = 0 #If eyes open again → reset counter back to zero

    cv2.imshow("Frame", frame) #Show the live video frame

    #Quit the program if the user presses 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release() #Releases the webcam resource so it stops capturing video
cv2.destroyAllWindows() #Closes all the OpenCV windows that were opened during the program
