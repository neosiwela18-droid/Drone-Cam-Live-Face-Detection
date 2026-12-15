# Drone Cam Live Face Detection — Code Explanation
## This Md file is 100% ai BTW
This script connects to a drone's RTSP video stream, keeps the connection alive with UDP heartbeats, saves one frame per second, and compares faces in those frames against a reference face using DeepFace's ArcFace embeddings and cosine distance.

## 1. Imports and reference face

```python
import socket, threading, numpy as np
from deepface import DeepFace
import cv2 as cv
import time, os
from deepface.modules.exceptions import FaceNotDetected
```

- `socket` and `threading` handle the drone heartbeat.
- `numpy` handles embedding vectors and distance maths.
- `DeepFace` produces face embeddings.
- `cv2` reads and displays the video stream.
- `FaceNotDetected` lets the loop skip frames where no face is found.

The first block loads a reference image, extracts a 512-dimensional ArcFace embedding using the RetinaFace detector, and prints its confidence, dimensions, first five values, and magnitude. The vector is saved as `vec_a.npy` and immediately reloaded into `neo_vec`. This saved vector is the identity template used for matching later.

## 2. Drone connection details

```python
DRONE_IP = "192.168.1.1"
HEARTBEAT_PORT = 7099
STREAM_URL = f"rtsp://{DRONE_IP}:7070/webcam"
```

The drone exposes an RTSP camera feed on port 7070. The heartbeat is sent to UDP port 7099. Many drone Wi-Fi modules drop the video stream unless they receive a periodic keep-alive packet.

## 3. Heartbeat thread

```python
def send_heartbeat():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    playload = bytes([0x01, 0x01])
    while running_time:
        try:
            sock.sendto(playload, (DRONE_IP, HEARTBEAT_PORT))
        except Exception as e:
            print(f'Heartbeat error: {e}')
        time.sleep(1.0)
    sock.close()
```

A UDP socket sends the two-byte payload `0x01 0x01` to the drone once per second. The function runs in a daemon thread, so it stops automatically when the main program exits. `running_time` is the shared flag that controls the loop.

## 4. Opening the stream and output folder

```python
cap = cv.VideoCapture(STREAM_URL)
solid = time.time()
folder_name = f'{r"C:\Users\siwel\...\camera"}_{solid}'
os.makedirs(folder_name, exist_ok=True)
```

`VideoCapture` opens the RTSP feed. A timestamped folder is created so each run saves frames separately without overwriting previous captures. If the stream cannot be opened, the script prints `Error: 01` and exits.

## 5. Main capture loop

The loop reads frames continuously. If a read fails, it prints a message, waits briefly for `q`, and continues.

Once per second (`interval = 1.0`), it:

1. Increments `frame_count`.
2. Builds a filename such as `frame_0001.jpg`.
3. Resizes the frame to its own dimensions — this line has no visible effect because the source and target sizes are identical.
4. Displays the frame in a window called `Live Detection Cam`.
5. Saves the original frame to disk.
6. Sends the frame to `DeepFace.represent()` with ArcFace and detection enforced.

If no face is detected, `FaceNotDetected` is caught and the frame is skipped.

## 6. Face matching

```python
test_vec = np.array(result['embedding'])
dot_product = np.dot(neo_vec, test_vec)
cosine_sim = dot_product / (np.linalg.norm(neo_vec) * np.linalg.norm(test_vec))
cosine_distance = 1 - cosine_sim
THRESHOLD = 0.68
```

The new face is converted into an embedding and compared with the reference vector using cosine similarity. Cosine distance is `1 - similarity`: identical faces score near 0, unrelated faces score higher.

If the distance is at or below `0.68`, the script prints `Match: This is Neo Siwela`; otherwise it prints `No Match: This is not Neo Siwela`.

## 7. Cleanup

Pressing `q` breaks the loop. The script then sets `running_time = False` to stop the heartbeat thread, releases the camera, and closes all OpenCV windows.

## Notable issues

- The reference image path and output folder are hardcoded to a specific Windows user directory.
- `detector_backend='retinaface'` is used for the reference image but omitted in the live loop, so the live frames use DeepFace's default detector instead.
- `cv.imshow` runs only once per second, so the preview is a slideshow rather than live video.
- The resize line does nothing useful.
- `enforce_detection=True` means frames without a detectable face raise an exception; the code handles this correctly with `FaceNotDetected`.
- The threshold `0.68` is fairly strict for cosine distance and may reject genuine matches under poor lighting or motion blur.
