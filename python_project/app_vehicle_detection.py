import os
import cv2
import time
import datetime
import threading
from typing import Tuple, Dict, Optional
import numpy as np


from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from flask_mysqldb import MySQL

from vehicle_detection import VehicleDetector  # module xử lý YOLO (xem lưu ý)

# -------------------- Config --------------------
UPLOAD_DIR = "Videos"
RESULTS_DIR = "Data/Example Results"
MODEL_PATH = "YoloWeights/best.pt"  # chỉnh theo đường dẫn thực tế của bạn
MAX_UPLOAD_MB = 500  # giới hạn upload, tuỳ bạn chỉnh

# -------------------- Flask app --------------------
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# -------------------- MySQL config --------------------
app.config["MYSQL_HOST"] = "localhost"
app.config["MYSQL_USER"] = "root"
app.config["MYSQL_PASSWORD"] = "Truongkhi19"
app.config["MYSQL_DB"] = "datn"
mysql = MySQL(app)

# -------------------- Detector & threading state --------------------
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

vehicle_detector = VehicleDetector(model_path=MODEL_PATH)

current_video_path: Optional[str] = None        # ví dụ: "Videos/uploaded_123.mp4"
is_processing = False
processing_thread: Optional[threading.Thread] = None
lock = threading.Lock()

# last_frame giữ JPEG bytes mới nhất để stream MJPEG từ /video_feed
last_frame: Optional[bytes] = None

# thống kê hiện thời (được cập nhật bởi process thread)
vehicle_statistics = {
    "car": 0,
    "truck": 0,
    "bus": 0,
    "motorbike": 0,
    "total": 0,
    "last_update": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}


# -------------------- Utility helpers --------------------
def safe_process_frame(frame):
    """
    Gọi vehicle_detector.process_frame(frame).
    Hỗ trợ cả 2 trường hợp:
      - process_frame trả về chỉ frame (v1)
      - process_frame trả về (frame, counts) (v2 - khuyến nghị)
    Trả về (frame, counts) - counts có thể rỗng nếu không có.
    """
    counts: Dict = {}
    try:
        res = vehicle_detector.process_frame(frame)
        # Nếu trả về tuple (frame, counts)
        if isinstance(res, tuple) and len(res) >= 1:
            frame_processed = res[0]
            if len(res) > 1 and isinstance(res[1], dict):
                counts = res[1]
        else:
            # process_frame trả về frame trực tiếp
            frame_processed = res
        return frame_processed, counts
    except Exception as e:
        # Nếu lỗi trong model, log và trả frame gốc
        print(f"[ERROR] process_frame exception: {e}")
        return frame, {}


def encode_frame_to_jpeg_bytes(frame) -> Optional[bytes]:
    try:
        ret, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret:
            return None
        return buffer.tobytes()
    except Exception as e:
        print(f"[ERROR] encode_frame_to_jpeg_bytes: {e}")
        return None


# -------------------- Routes (UI) --------------------
@app.route("/")
def index():
    return render_template("vehicle_index.html")


@app.route("/detection")
def detection():
    return render_template("vehicle_detection.html")


@app.route("/statistics")
def statistics():
    return render_template("vehicle_statistics.html")


@app.route("/regulations")
def regulations():
    return render_template("bb.html")


# -------------------- API: upload / list / start / stop / stats --------------------
@app.route("/api/upload_video", methods=["POST"])
def upload_video():
    """API upload video. Trả về đường dẫn public để frontend dùng (ví dụ '/Videos/xxx.mp4')"""
    try:
        if "video" not in request.files:
            return jsonify({"status": "error", "message": "Không có file video"}), 400

        video_file = request.files["video"]
        if video_file.filename == "":
            return jsonify({"status": "error", "message": "Chưa chọn file"}), 400

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        filename = f"uploaded_{int(time.time())}.mp4"
        filepath = os.path.join(UPLOAD_DIR, filename)
        video_file.save(filepath)

        # Trả URL public mà frontend có thể dùng
        public_path = f"/{UPLOAD_DIR}/{filename}"  # bật route /Videos/<filename> sẽ trả file
        # but we serve via /Videos/<filename> route; ensure front-end uses that path
        public_path = f"/Videos/{filename}"

        return jsonify({
            "status": "success",
            "message": "Upload thành công",
            "filepath": filepath,
            "video_path": public_path
        }), 200

    except Exception as e:
        print(f"[ERROR] upload_video: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/get_video_list")
def get_video_list():
    try:
        video_files = [
            f for f in os.listdir(UPLOAD_DIR)
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
        ]
        return jsonify(video_files)
    except Exception as e:
        print(f"[ERROR] get_video_list: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/start_detection", methods=["POST"])
def start_detection():
    """Start processing in background thread. body JSON: {"video_path": "/Videos/xxx.mp4"} or local path."""
    global is_processing, current_video_path, processing_thread, last_frame

    if is_processing:
        return jsonify({"status": "error", "message": "Đang xử lý video khác"}), 400

    data = request.get_json() or {}
    video_path = data.get("video_path") or data.get("filepath") or data.get("path")
    if not video_path:
        return jsonify({"status": "error", "message": "Thiếu video_path"}), 400

    # Normalize: frontend may send "/Videos/xxx.mp4" — convert to local filesystem path
    if video_path.startswith("/Videos/"):
        local_path = os.path.join(UPLOAD_DIR, os.path.basename(video_path))
    elif video_path.startswith(UPLOAD_DIR + os.sep) or os.path.exists(video_path):
        local_path = video_path
    else:
        # try relative
        local_path = os.path.join(UPLOAD_DIR, os.path.basename(video_path))

    if not os.path.exists(local_path):
        return jsonify({"status": "error", "message": f"Video không tồn tại: {local_path}"}), 404

    current_video_path = local_path
    is_processing = True
    last_frame = None

    processing_thread = threading.Thread(target=process_video_thread, args=(local_path,), daemon=True)
    processing_thread.start()

    return jsonify({"status": "success", "message": "Bắt đầu nhận diện", "video_path": f"/Videos/{os.path.basename(local_path)}"}), 200


@app.route("/api/stop_detection", methods=["POST"])
def stop_detection():
    global is_processing
    is_processing = False
    return jsonify({"status": "success", "message": "Đã dừng nhận diện"}), 200


@app.route("/api/get_statistics")
def get_statistics():
    with lock:
        vehicle_statistics["last_update"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return jsonify(vehicle_statistics), 200


@app.route("/api/save_statistics", methods=["POST"])
def save_statistics():
    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"vehicle_statistics_{timestamp}.txt"
        save_counts_to_file(filename)
        save_to_database()
        return jsonify({"status": "success", "message": f"Đã lưu thống kê vào {filename}"}), 200
    except Exception as e:
        print(f"[ERROR] save_statistics: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/get_daily_statistics")
def get_daily_statistics():
    try:
        cur = mysql.connection.cursor()
        cur.execute("""
            SELECT date_recorded, car_count, truck_count, bus_count, motorbike_count, total_count
            FROM vehicle_statistics
            ORDER BY date_recorded DESC
            LIMIT 30
        """)
        results = cur.fetchall()
        cur.close()

        statistics = [
            {
                "date": row[0].strftime("%Y-%m-%d"),
                "car": row[1],
                "truck": row[2],
                "bus": row[3],
                "motorbike": row[4],
                "total": row[5],
            }
            for row in results
        ]
        return jsonify(statistics), 200
    except Exception as e:
        print(f"[ERROR] get_daily_statistics: {e}")
        return jsonify({"error": str(e)}), 500


# Serve uploaded video files (public URL)
@app.route("/Videos/<path:filename>")
def serve_video(filename):
    return send_from_directory(UPLOAD_DIR, filename)


# -------------------- Video processing thread & stream --------------------
def process_video_thread(video_path_local: str):
    """
    Thread đọc video, chạy detector, cập nhật vehicle_statistics và last_frame (JPEG bytes)
    """
    global is_processing, vehicle_statistics, last_frame

    print(f"[INFO] Process thread started for {video_path_local}")
    try:
        cap = cv2.VideoCapture(video_path_local)
        if not cap.isOpened():
            print(f"[ERROR] Không thể mở video: {video_path_local}")
            is_processing = False
            return

        # Reset stats for this run
        with lock:
            vehicle_statistics.update({k: 0 for k in ["car", "truck", "bus", "motorbike", "total"]})

        while is_processing:
            ret, frame = cap.read()
            if not ret:
                break

            # Optionally resize (comment/uncomment to suit)
            # frame = cv2.resize(frame, (1280, 720))

            # Call detector (supports both return types)
            processed_frame, counts = safe_process_frame(frame)

            # If counts returned, merge
            with lock:
                if isinstance(counts, dict) and counts:
                    # Expect counts keys like 'car','truck','bus','motorbike','total'
                    for k in ["car", "truck", "bus", "motorbike"]:
                        if k in counts:
                            vehicle_statistics[k] = counts[k]
                    # recompute total
                    vehicle_statistics["total"] = sum(vehicle_statistics.get(k, 0) for k in ["car", "truck", "bus", "motorbike"])
                else:
                    # If no counts provided by detector, try to infer per-frame counts from vehicle_detector.get_current_counts if exists
                    try:
                        if hasattr(vehicle_detector, "get_current_counts"):
                            inferred = vehicle_detector.get_current_counts(frame)
                            if isinstance(inferred, dict):
                                for k in ["car", "truck", "bus", "motorbike"]:
                                    if k in inferred:
                                        vehicle_statistics[k] = inferred[k]
                                vehicle_statistics["total"] = inferred.get("total", sum(vehicle_statistics.get(k,0) for k in ["car","truck","bus","motorbike"]))
                    except Exception as e:
                        # ignore
                        pass

                vehicle_statistics["last_update"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Encode processed_frame to JPEG bytes and update last_frame
            frame_bytes = encode_frame_to_jpeg_bytes(processed_frame)
            if frame_bytes:
                last_frame = frame_bytes

            # small sleep to avoid maxing CPU (tweak for your env)
            time.sleep(0.02)

        cap.release()
    except Exception as e:
        print(f"[ERROR] Exception in process_video_thread: {e}")
    finally:
        print("[INFO] Process thread ending")
        is_processing = False


def mjpeg_stream_generator():
    """
    Trả MJPEG stream dựa vào last_frame (được cập nhật bởi process thread).
    Nếu không có last_frame (chưa start), trả frame đen nhỏ.
    """
    global last_frame
    while True:
        if last_frame is not None:
            frame = last_frame
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        else:
            # trả frame placeholder đen
            blank = 255 * np.ones((480, 640, 3), dtype=np.uint8)
            ret, buffer = cv2.imencode('.jpg', blank)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            else:
                time.sleep(0.05)
        time.sleep(0.03)


# Expose /video_feed để frontend có thể hiển thị MJPEG (img src="/video_feed")
@app.route("/video_feed")
def video_feed():
    # Nếu chưa start detection, trả lỗi
    if not is_processing:
        return jsonify({"status": "error", "message": "Chưa bắt đầu nhận diện"}), 400
    return Response(mjpeg_stream_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


# -------------------- Save / DB helpers --------------------
def save_counts_to_file(filename):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        for k, v in vehicle_statistics.items():
            f.write(f"{k}: {v}\n")


def save_to_database():
    try:
        cur = mysql.connection.cursor()
        current_time = datetime.datetime.now()

        cur.execute("""
            INSERT INTO vehicle_statistics 
            (date_recorded, car_count, truck_count, bus_count, motorbike_count, total_count)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            current_time.date(),
            vehicle_statistics.get("car", 0),
            vehicle_statistics.get("truck", 0),
            vehicle_statistics.get("bus", 0),
            vehicle_statistics.get("motorbike", 0),
            vehicle_statistics.get("total", 0),
        ))
        mysql.connection.commit()
        cur.close()
    except Exception as e:
        print(f"[ERROR] save_to_database: {e}")


# -------------------- Main --------------------
if __name__ == "__main__":
    # ensure folders exist
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("🚦 Khởi động hệ thống nhận diện phương tiện...")
    print("Truy cập: http://localhost:5001")

    # Avoid importing heavy libs in global scope causing startup delay? already imported.
    try:
        # start flask
        app.run(debug=True, host="0.0.0.0", port=5001)
    except Exception as e:
        print(f"[ERROR] app.run exception: {e}")
