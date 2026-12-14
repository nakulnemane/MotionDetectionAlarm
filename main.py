
import cv2
import winsound
import threading

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not found!")
    exit()

background = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=50,
    detectShadows=False
)

alarm_active = False
alarm_thread = None
running = True


def play_alarm():
    global running, alarm_active

    while running and alarm_active:
        winsound.Beep(1000, 500)


print("Motion Detection Started!")
print("Press Q to exit.")

while True:

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.resize(frame, (640, 480))

    mask = background.apply(frame)

    _, mask = cv2.threshold(
        mask, 200, 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    motion_detected = False

    for contour in contours:

        area = cv2.contourArea(contour)

        if area > 2000:

            motion_detected = True

            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    if motion_detected:

        cv2.putText(
            frame,
            "MOTION DETECTED!",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        if not alarm_active:
            alarm_active = True

            alarm_thread = threading.Thread(
                target=play_alarm,
                daemon=True
            )
            alarm_thread.start()

    else:
        alarm_active = False

    cv2.imshow("Motion Detection Alarm", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

running = False
alarm_active = False

camera.release()
cv2.destroyAllWindows()

if alarm_thread is not None:
    alarm_thread.join(timeout=5)

print("Alarm stopped. Camera closed.")

