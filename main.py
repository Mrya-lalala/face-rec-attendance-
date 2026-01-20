import cv2
import numpy as np
import face_recognition
import os
import sys
import csv
from datetime import datetime


# LOAD STUDENT DATABASE

student_db = {}

with open('students.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        student_db[row['id']] = row['name']


# LOAD KNOWN IMAGES

path = 'ImagesAttendance'
images = []
classIDs = []

for cl in os.listdir(path):
    img_path = os.path.join(path, cl)
    curImg = cv2.imread(img_path)

    if curImg is not None:
        student_id = os.path.splitext(cl)[0]
        images.append(curImg)
        classIDs.append(student_id)

print("Known IDs:", classIDs)


# ENCODING FUNCTION

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        if encodes:
            encodeList.append(encodes[0])
    return encodeList

encodeListKnown = findEncodings(images)
print("Encodings loaded:", len(encodeListKnown))


# ATTENDANCE FUNCTION

def markAttendance(student_id, name):
    today = datetime.now().strftime('%Y-%m-%d')

    with open('Attendance.csv', 'r+') as f:
        lines = f.readlines()

        for line in lines:
            entry = line.strip().split(',')
            if entry[0] == student_id and entry[2] == today:
                return  # already marked today

        now = datetime.now()
        f.write(f'\n{student_id},{name},{today},{now.strftime("%H:%M:%S")}')


# WEBCAM (CROSS PLATFORM)

if sys.platform == "darwin":   # macOS
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
else:                          # Windows / Linux
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(" Cannot open camera")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# MAIN LOOP

try:
    while True:
        success, img = cap.read()
        if not success or img is None:
            continue

        imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
        imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

        facesCurFrame = face_recognition.face_locations(imgS)
        encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

        for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
            if len(faceDis) == 0:
                continue

            matchIndex = np.argmin(faceDis)

            if faceDis[matchIndex] < 0.6:
                student_id = classIDs[matchIndex]
                name = student_db.get(student_id, "UNKNOWN")

                y1, x2, y2, x1 = faceLoc
                y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

                label = f"{student_id} - {name}"

                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(img, label, (x1, y2+30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

                markAttendance(student_id, name)

        cv2.imshow("Webcam", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nStopped by user")

finally:
    cap.release()
    cv2.destroyAllWindows()
