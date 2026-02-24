print("THIS IS THE ACTIVE APP FILE")
print("File location:", __file__)

from flask import Flask, render_template, request, send_file
import os
import base64
import cv2
import numpy as np
import mediapipe as mp

print("All libraries imported successfully.")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/output"
SAREE_FOLDER = "static/sarees"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(SAREE_FOLDER, exist_ok=True)

print("Directories ready.")

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        image_data = request.form.get("image_data")
        saree_name = request.form.get("saree")

        if not image_data:
            return "Please capture image first!"

        # Decode captured image
        header, encoded = image_data.split(",", 1)
        data = base64.b64decode(encoded)

        body_path = os.path.join(UPLOAD_FOLDER, "captured.png")
        with open(body_path, "wb") as f:
            f.write(data)

        image = cv2.imread(body_path)
        if image is None:
            return "Error loading captured image."

        h, w, _ = image.shape

        # Extend canvas
        full_height = int(h * 1.8)
        new_canvas = np.ones((full_height, w, 3), dtype=np.uint8) * 255
        new_canvas[0:h, 0:w] = image

        # Load saree
        saree_path = os.path.join(SAREE_FOLDER, saree_name)

        if not os.path.exists(saree_path):
            return f"Saree file not found: {saree_path}"

        saree = cv2.imread(saree_path, cv2.IMREAD_UNCHANGED)
        if saree is None:
            return "OpenCV cannot read saree image."

        # MediaPipe Pose
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(static_image_mode=True)

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if not results.pose_landmarks:
            return "Body not detected. Stand straight and try again."

        landmarks = results.pose_landmarks.landmark

        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]

        left_x = int(left_shoulder.x * w)
        right_x = int(right_shoulder.x * w)
        shoulder_y = int(left_shoulder.y * h)

        body_width = abs(right_x - left_x)

        if body_width < 50:
            return "Shoulders not detected correctly."

        # Resize saree
        saree_height = int(body_width * 1.8)
        saree_resized = cv2.resize(saree, (body_width, saree_height))

        start_x = min(left_x, right_x)
        start_y = shoulder_y

        end_y = min(start_y + saree_height, full_height)
        saree_resized = saree_resized[0:end_y-start_y, :]

        region = new_canvas[start_y:end_y, start_x:start_x+body_width]

        # Proper transparency handling
        if saree_resized.shape[2] == 4:
            alpha_channel = saree_resized[:, :, 3] / 255.0
            for c in range(3):
                region[:, :, c] = (
                    region[:, :, c] * (1 - alpha_channel) +
                    saree_resized[:, :, c] * alpha_channel
                )
        else:
            alpha = 0.85
            region = cv2.addWeighted(region, 1 - alpha, saree_resized[:, :, :3], alpha, 0)

        new_canvas[start_y:end_y, start_x:start_x+body_width] = region

        output_path = os.path.join(OUTPUT_FOLDER, "result.png")
        cv2.imwrite(output_path, new_canvas)

        return send_file(output_path, mimetype="image/png")

    return render_template("index.html")

if __name__ == "__main__":
    print("OPEN THIS LINK: http://127.0.0.1:5000/")
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)