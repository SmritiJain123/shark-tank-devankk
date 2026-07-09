import cv2

def capture_image():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Cannot open camera")
        return None

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Failed to capture image")
            break

        cv2.imshow("Crop Doctor Camera", frame)

        key = cv2.waitKey(1)

        # Press SPACE to capture
        if key == 32:
            filename = "captured_leaf.jpg"
            cv2.imwrite(filename, frame)
            print("Image Saved")
            break

        # Press ESC to exit
        elif key == 27:
            filename = None
            break

    camera.release()
    cv2.destroyAllWindows()

    return filename