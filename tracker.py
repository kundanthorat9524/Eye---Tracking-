import os
import cv2
import time
import mediapipe as mp
import numpy as np
from utils import PointSmoother

# New MediaPipe Tasks API (mediapipe >= 0.10)
BaseOptions          = mp.tasks.BaseOptions
FaceLandmarker       = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode    = mp.tasks.vision.RunningMode

# Default model path (same folder as this script)
DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "face_landmarker.task")

class EyeTracker:
    def __init__(self, smoothing_frames=5, model_path=DEFAULT_MODEL):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                "Please run:  python download_model.py  first."
            )

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)
        self._timestamp_ms = 0

        # ── Eye landmark indices (same for both legacy & tasks API) ──────────
        # Left eye contour
        self.LEFT_EYE_INDICES  = [362, 382, 381, 380, 374, 373, 390, 249,
                                   263, 466, 388, 387, 386, 385, 384, 398]
        self.LEFT_IRIS_INDICES = [474, 475, 476, 477]
        self.LEFT_IRIS_CENTER  = 473

        # Right eye contour
        self.RIGHT_EYE_INDICES  = [33, 7, 163, 144, 145, 153, 154, 155,
                                    133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_IRIS_INDICES = [469, 470, 471, 472]
        self.RIGHT_IRIS_CENTER  = 468

        # Smoothing filters
        self.left_smoother  = PointSmoother(history_length=smoothing_frames)
        self.right_smoother = PointSmoother(history_length=smoothing_frames)

    # ── helpers ──────────────────────────────────────────────────────────────
    def _to_px(self, lm, img_w, img_h):
        return int(lm.x * img_w), int(lm.y * img_h)

    # ── main processing call ─────────────────────────────────────────────────
    def process_frame(self, frame):
        img_h, img_w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Build a MediaPipe Image and advance the timestamp
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._timestamp_ms += 1
        results = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

        tracking_data = {
            'left_iris':    None,
            'right_iris':   None,
            'face_detected': False,
        }

        if results.face_landmarks:
            tracking_data['face_detected'] = True
            lms = results.face_landmarks[0]   # first (and only) face

            # ── Iris centres ─────────────────────────────────────────────────
            raw_right = self._to_px(lms[self.RIGHT_IRIS_CENTER], img_w, img_h)
            raw_left  = self._to_px(lms[self.LEFT_IRIS_CENTER],  img_w, img_h)

            s_right = self.right_smoother.update(raw_right)
            s_left  = self.left_smoother.update(raw_left)

            tracking_data['right_iris'] = s_right
            tracking_data['left_iris']  = s_left

            # ── Eye contours ─────────────────────────────────────────────────
            r_eye_pts = [self._to_px(lms[i], img_w, img_h) for i in self.RIGHT_EYE_INDICES]
            l_eye_pts = [self._to_px(lms[i], img_w, img_h) for i in self.LEFT_EYE_INDICES]
            cv2.polylines(frame, [np.array(r_eye_pts, dtype=np.int32)], True, (0, 255, 255), 1)
            cv2.polylines(frame, [np.array(l_eye_pts, dtype=np.int32)], True, (0, 255, 255), 1)

            # ── Iris circles (outline + centre dot) ──────────────────────────
            r_iris_pts = [self._to_px(lms[i], img_w, img_h) for i in self.RIGHT_IRIS_INDICES]
            l_iris_pts = [self._to_px(lms[i], img_w, img_h) for i in self.LEFT_IRIS_INDICES]

            if s_right is not None:
                r_r = max(int(np.linalg.norm(np.array(r_iris_pts[0]) - np.array(s_right))), 2)
                cv2.circle(frame, s_right, r_r, (0, 255, 0), 2)
                cv2.circle(frame, s_right, 2,   (0, 255, 0), -1)

            if s_left is not None:
                l_r = max(int(np.linalg.norm(np.array(l_iris_pts[0]) - np.array(s_left))), 2)
                cv2.circle(frame, s_left, l_r, (0, 255, 0), 2)
                cv2.circle(frame, s_left, 2,   (0, 255, 0), -1)

        else:
            self.left_smoother.update(None)
            self.right_smoother.update(None)

        return frame, tracking_data

    def release(self):
        self.landmarker.close()
