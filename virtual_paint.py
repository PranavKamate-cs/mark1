import atexit
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, jsonify, render_template


Color = tuple[int, int, int]
Point = tuple[int, int]


@dataclass(frozen=True)
class GestureCommand:
    gesture: str
    label: str
    command: str
    detail: str


class HandTracker:
    def __init__(
        self,
        mode: bool = False,
        max_hands: int = 1,
        detection_confidence: float = 0.75,
        tracking_confidence: float = 0.75,
    ) -> None:
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=mode,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.drawer = mp.solutions.drawing_utils
        self.hand_landmarks = None

    def find_hands(self, frame: np.ndarray, draw: bool = True) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        self.hand_landmarks = results.multi_hand_landmarks

        if draw and self.hand_landmarks:
            for hand_landmarks in self.hand_landmarks:
                self.drawer.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp.solutions.hands.HAND_CONNECTIONS,
                )
        return frame

    def find_position(self, frame: np.ndarray, hand_index: int = 0) -> list[tuple[int, int, int]]:
        landmarks: list[tuple[int, int, int]] = []
        if not self.hand_landmarks or hand_index >= len(self.hand_landmarks):
            return landmarks

        height, width = frame.shape[:2]
        for landmark_id, landmark in enumerate(self.hand_landmarks[hand_index].landmark):
            landmarks.append((landmark_id, int(landmark.x * width), int(landmark.y * height)))
        return landmarks


class GestureStabilizer:
    def __init__(self, min_repeat: int = 4, history_size: int = 6) -> None:
        self.min_repeat = min_repeat
        self.history = deque(maxlen=history_size)
        self.stable_gesture = "None"

    def update(self, gesture_name: str) -> str:
        self.history.append(gesture_name)
        if len(self.history) < self.min_repeat:
            return self.stable_gesture

        recent = list(self.history)[-self.min_repeat :]
        if recent.count(gesture_name) == self.min_repeat:
            self.stable_gesture = gesture_name
        elif gesture_name == "None" and recent.count("None") >= self.min_repeat - 1:
            self.stable_gesture = "None"
        return self.stable_gesture


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def darken(color: Color, factor: float) -> Color:
    return tuple(int(channel * factor) for channel in color)


def landmarks_to_dict(landmarks: list[tuple[int, int, int]]) -> dict[int, Point]:
    return {landmark_id: (x_pos, y_pos) for landmark_id, x_pos, y_pos in landmarks}


def distance(point_a: Point, point_b: Point) -> float:
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def joint_angle(a: Point, b: Point, c: Point) -> float:
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    denom = math.hypot(*ab) * math.hypot(*cb)
    if denom == 0:
        return 0.0
    cosine = clamp((ab[0] * cb[0] + ab[1] * cb[1]) / denom, -1.0, 1.0)
    return math.degrees(math.acos(cosine))


def finger_extended(points: dict[int, Point], tip: int, pip: int, mcp: int) -> bool:
    wrist = points[0]
    straight = joint_angle(points[tip], points[pip], points[mcp]) > 150
    extended_distance = distance(points[tip], wrist) > distance(points[pip], wrist) * 1.08
    return straight and extended_distance


def get_finger_states(points: dict[int, Point]) -> list[int]:
    if not points:
        return []

    return [
        int(finger_extended(points, 4, 3, 2)),
        int(finger_extended(points, 8, 6, 5)),
        int(finger_extended(points, 12, 10, 9)),
        int(finger_extended(points, 16, 14, 13)),
        int(finger_extended(points, 20, 18, 17)),
    ]


def thumb_orientation(points: dict[int, Point]) -> str | None:
    tip_y = points[4][1]
    ip_y = points[3][1]
    if tip_y < ip_y - 22:
        return "up"
    if tip_y > ip_y + 22:
        return "down"
    return None


def classify_gesture(points: dict[int, Point]) -> str:
    if not points:
        return "None"

    states = get_finger_states(points)
    if states == [1, 1, 1, 1, 1]:
        return "Open_Palm"
    if states == [0, 1, 0, 0, 0]:
        return "Pointing_Up"
    if states == [0, 1, 1, 0, 0]:
        return "Victory"
    if states == [1, 1, 0, 0, 1]:
        return "ILoveYou"
    if states == [0, 0, 0, 0, 0]:
        return "Closed_Fist"
    if states == [1, 0, 0, 0, 0]:
        orientation = thumb_orientation(points)
        if orientation == "up":
            return "Thumb_Up"
        if orientation == "down":
            return "Thumb_Down"
    return "None"


def blend_canvas_with_frame(frame: np.ndarray, canvas: np.ndarray) -> np.ndarray:
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inverse_mask = cv2.threshold(gray_canvas, 20, 255, cv2.THRESH_BINARY_INV)
    inverse_mask = cv2.cvtColor(inverse_mask, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inverse_mask)
    return cv2.bitwise_or(frame, canvas)


def apply_pen(canvas: np.ndarray, start: Point, end: Point, color: Color, brush_size: int) -> None:
    cv2.line(canvas, start, end, color, brush_size, cv2.LINE_AA)


def apply_marker(canvas: np.ndarray, start: Point, end: Point, color: Color, brush_size: int) -> None:
    cv2.line(canvas, start, end, darken(color, 0.6), max(brush_size + 8, int(brush_size * 1.8)), cv2.LINE_AA)
    cv2.line(canvas, start, end, color, max(brush_size, int(brush_size * 1.2)), cv2.LINE_AA)


def apply_spray(canvas: np.ndarray, center: Point, color: Color, brush_size: int) -> None:
    spray_radius = max(12, brush_size * 2)
    particle_count = max(16, brush_size * 2)
    for _ in range(particle_count):
        angle = np.random.rand() * math.tau
        radius = spray_radius * math.sqrt(np.random.rand())
        x_pos = int(center[0] + math.cos(angle) * radius)
        y_pos = int(center[1] + math.sin(angle) * radius)
        if 0 <= x_pos < canvas.shape[1] and 0 <= y_pos < canvas.shape[0]:
            cv2.circle(canvas, (x_pos, y_pos), max(1, brush_size // 6), color, -1, cv2.LINE_AA)


def apply_ribbon(canvas: np.ndarray, start: Point, end: Point, color: Color, brush_size: int) -> None:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy) or 1.0
    offset_x = int(-dy / length * max(2, brush_size // 2))
    offset_y = int(dx / length * max(2, brush_size // 2))
    stroke = max(2, brush_size // 2)
    cv2.line(canvas, (start[0] - offset_x, start[1] - offset_y), (end[0] - offset_x, end[1] - offset_y), darken(color, 0.55), stroke, cv2.LINE_AA)
    cv2.line(canvas, start, end, color, max(2, brush_size), cv2.LINE_AA)
    cv2.line(canvas, (start[0] + offset_x, start[1] + offset_y), (end[0] + offset_x, end[1] + offset_y), darken(color, 0.8), stroke, cv2.LINE_AA)


def apply_brush(
    canvas: np.ndarray,
    start: Point,
    end: Point,
    tool_name: str,
    color: Color,
    brush_size: int,
) -> None:
    if tool_name == "Pen":
        apply_pen(canvas, start, end, color, brush_size)
    elif tool_name == "Marker":
        apply_marker(canvas, start, end, color, brush_size)
    elif tool_name == "Spray":
        steps = max(1, int(math.hypot(end[0] - start[0], end[1] - start[1]) // 6))
        for step in range(steps + 1):
            blend = step / max(1, steps)
            x_pos = int(start[0] + (end[0] - start[0]) * blend)
            y_pos = int(start[1] + (end[1] - start[1]) * blend)
            apply_spray(canvas, (x_pos, y_pos), color, brush_size)
    else:
        apply_ribbon(canvas, start, end, color, brush_size)


class PaintEngine:
    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self.tracker = HandTracker(max_hands=1)
        self.stabilizer = GestureStabilizer(min_repeat=4, history_size=7)
        self.palette = [
            ("Ruby", (50, 60, 235)),
            ("Sun", (0, 220, 255)),
            ("Mint", (160, 235, 50)),
            ("Ocean", (255, 90, 0)),
            ("Violet", (180, 70, 200)),
            ("White", (240, 240, 240)),
        ]
        self.tools = ["Pen", "Marker", "Spray", "Ribbon"]
        self.brush_sizes = [8, 14, 22, 30, 40]
        self.current_color_index = 0
        self.current_tool_index = 0
        self.brush_size_index = 2
        self.eraser_size = 48
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.previous_point: Point | None = None
        self.last_discrete_gesture: str | None = None
        self.status_text = "Show a stable gesture to begin."
        self.mode_text = "Idle"
        self.last_command = "Waiting for camera input."
        self.raw_gesture = "None"
        self.stable_gesture = "None"
        self.commands = [
            GestureCommand("Pointing_Up", "Pointing Up", "Draw", "Continuous drawing with the current tool"),
            GestureCommand("Open_Palm", "Open Palm", "Erase", "Continuous erase stroke"),
            GestureCommand("Victory", "Victory", "Next tool", "Cycles Pen, Marker, Spray, and Ribbon"),
            GestureCommand("Thumb_Up", "Thumb Up", "Next color", "Cycles through the color palette"),
            GestureCommand("Thumb_Down", "Thumb Down", "Clear canvas", "Wipes the whole canvas"),
            GestureCommand("ILoveYou", "I Love You", "Increase brush", "Moves to the next brush size preset"),
            GestureCommand("Closed_Fist", "Closed Fist", "Decrease brush", "Moves to the previous brush size preset"),
        ]

    @property
    def current_color_name(self) -> str:
        return self.palette[self.current_color_index][0]

    @property
    def current_color(self) -> Color:
        return self.palette[self.current_color_index][1]

    @property
    def current_tool(self) -> str:
        return self.tools[self.current_tool_index]

    @property
    def brush_size(self) -> int:
        return self.brush_sizes[self.brush_size_index]

    def reset_stroke(self) -> None:
        self.previous_point = None

    def color_hex(self) -> str:
        blue, green, red = self.current_color
        return f"#{red:02x}{green:02x}{blue:02x}"

    def cycle_tool(self) -> None:
        self.current_tool_index = (self.current_tool_index + 1) % len(self.tools)
        self.last_command = f"Tool changed to {self.current_tool}."

    def cycle_color(self) -> None:
        self.current_color_index = (self.current_color_index + 1) % len(self.palette)
        self.last_command = f"Color changed to {self.current_color_name}."

    def increase_brush(self) -> None:
        self.brush_size_index = min(self.brush_size_index + 1, len(self.brush_sizes) - 1)
        self.last_command = f"Brush increased to {self.brush_size}px."

    def decrease_brush(self) -> None:
        self.brush_size_index = max(self.brush_size_index - 1, 0)
        self.last_command = f"Brush decreased to {self.brush_size}px."

    def clear_canvas(self) -> None:
        self.canvas[:] = 0
        self.last_command = "Canvas cleared."

    def execute_discrete_command(self, gesture_name: str) -> None:
        if gesture_name == "Victory":
            self.cycle_tool()
        elif gesture_name == "Thumb_Up":
            self.cycle_color()
        elif gesture_name == "Thumb_Down":
            self.clear_canvas()
        elif gesture_name == "ILoveYou":
            self.increase_brush()
        elif gesture_name == "Closed_Fist":
            self.decrease_brush()

    def draw_or_erase(self, point: Point, gesture_name: str) -> None:
        if self.previous_point is None:
            self.previous_point = point

        distance_moved = distance(self.previous_point, point)
        start = self.previous_point if distance_moved <= 80 else point

        if gesture_name == "Pointing_Up":
            apply_brush(self.canvas, start, point, self.current_tool, self.current_color, self.brush_size)
            self.mode_text = f"Drawing with {self.current_tool}"
            self.status_text = "Hold Pointing Up to draw."
        else:
            cv2.line(self.canvas, start, point, (0, 0, 0), self.eraser_size, cv2.LINE_AA)
            self.mode_text = "Erasing"
            self.status_text = "Hold Open Palm to erase."

        self.previous_point = point

    def get_state(self) -> dict[str, object]:
        return {
            "mode": self.mode_text,
            "status": self.status_text,
            "tool": self.current_tool,
            "color": self.current_color_name,
            "colorHex": self.color_hex(),
            "brushSize": self.brush_size,
            "eraserSize": self.eraser_size,
            "rawGesture": self.raw_gesture,
            "stableGesture": self.stable_gesture,
            "lastCommand": self.last_command,
            "commands": [command.__dict__ for command in self.commands],
        }

    def overlay_hud(self, frame: np.ndarray, point: Point | None) -> np.ndarray:
        composed = blend_canvas_with_frame(frame, self.canvas)
        cv2.rectangle(composed, (12, 12), (620, 132), (17, 20, 28), -1)
        cv2.putText(composed, f"Mode: {self.mode_text}", (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (250, 250, 250), 2, cv2.LINE_AA)
        cv2.putText(composed, f"Stable Gesture: {self.stable_gesture}", (28, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (224, 224, 228), 1, cv2.LINE_AA)
        cv2.putText(composed, f"Tool: {self.current_tool}  Brush: {self.brush_size}px  Color: {self.current_color_name}", (28, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (224, 224, 228), 1, cv2.LINE_AA)

        footer_y = self.height - 74
        cv2.rectangle(composed, (12, footer_y), (980, self.height - 12), (17, 20, 28), -1)
        cv2.putText(composed, self.status_text, (28, footer_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (240, 240, 240), 2, cv2.LINE_AA)
        cv2.putText(composed, f"Last command: {self.last_command}", (28, footer_y + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (205, 205, 210), 1, cv2.LINE_AA)

        if point:
            cursor_radius = max(10, self.brush_size // 2)
            if self.stable_gesture == "Open_Palm":
                cv2.circle(composed, point, self.eraser_size // 2, (255, 255, 255), 2)
            else:
                cv2.circle(composed, point, cursor_radius, self.current_color, -1)
        return composed

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (self.width, self.height))
        self.tracker.find_hands(frame, draw=True)

        landmarks = self.tracker.find_position(frame, hand_index=0)
        points = landmarks_to_dict(landmarks)
        point = points.get(8)

        self.raw_gesture = classify_gesture(points)
        self.stable_gesture = self.stabilizer.update(self.raw_gesture)

        if self.stable_gesture in {"Pointing_Up", "Open_Palm"} and point:
            self.draw_or_erase(point, self.stable_gesture)
            self.last_discrete_gesture = None
        else:
            self.reset_stroke()
            if self.stable_gesture in {"Victory", "Thumb_Up", "Thumb_Down", "ILoveYou", "Closed_Fist"}:
                self.mode_text = "Command Mode"
                self.status_text = f"Stable {self.stable_gesture} detected."
                if self.last_discrete_gesture != self.stable_gesture:
                    self.execute_discrete_command(self.stable_gesture)
                    self.last_discrete_gesture = self.stable_gesture
            else:
                self.mode_text = "Idle"
                self.status_text = "Show Pointing Up to draw or Open Palm to erase."
                self.last_discrete_gesture = None

        composed = self.overlay_hud(frame, point)
        return composed, self.get_state()


class VirtualPaintWebApp:
    def __init__(self) -> None:
        self.app = Flask(__name__, template_folder="templates", static_folder="static")
        self.engine = PaintEngine()
        self.capture = cv2.VideoCapture(0)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.engine.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.engine.height)
        if not self.capture.isOpened():
            raise RuntimeError("Unable to access the webcam. Check camera permissions and device availability.")

        self.latest_frame: bytes | None = None
        self.latest_state = self.engine.get_state()
        self.lock = threading.Lock()
        self.running = True
        self.worker = threading.Thread(target=self._camera_loop, daemon=True)
        self.worker.start()
        self._register_routes()
        atexit.register(self.shutdown)

    def _register_routes(self) -> None:
        @self.app.get("/")
        def index() -> str:
            return render_template("index.html", commands=self.engine.commands)

        @self.app.get("/api/state")
        def state() -> Response:
            with self.lock:
                payload = dict(self.latest_state)
            return jsonify(payload)

        @self.app.get("/video_feed")
        def video_feed() -> Response:
            return Response(self._generate_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

    def _camera_loop(self) -> None:
        while self.running:
            success, frame = self.capture.read()
            if not success:
                time.sleep(0.05)
                continue

            composed, state = self.engine.process_frame(frame)
            ok, encoded = cv2.imencode(".jpg", composed, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                continue

            with self.lock:
                self.latest_frame = encoded.tobytes()
                self.latest_state = state

    def _generate_stream(self):
        while self.running:
            with self.lock:
                frame = self.latest_frame

            if frame is None:
                time.sleep(0.05)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
            time.sleep(0.03)

    def shutdown(self) -> None:
        self.running = False
        if self.capture.isOpened():
            self.capture.release()


def main() -> None:
    web_app = VirtualPaintWebApp()
    web_app.app.run(host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
