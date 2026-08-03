import time
import cv2
from ultralytics import YOLO


class BaseYoloService:

    def __init__(self, model_name: str = "yolov8n.pt"):
        print(
            f"[{self.__class__.__name__}] YOLOv8 모델({model_name}) 로드 중..."
        )
        self.model = YOLO(model_name)

    def _draw_boxes(
        self, image, results, conf_threshold: float = 0.5, fps: float = 0.0
    ):
        """커스텀 바운딩 박스 & 실시간 FPS 표기 로직"""
        # 1. 상단 좌측에 실시간 FPS 표기
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            image,
            fps_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),  # 노란색
            2,
        )

        # 2. 감지된 바운딩 박스 그리기
        for result in results:
            boxes = result.boxes

            for box in boxes:
                confidence = float(box.conf[0])
                if confidence < conf_threshold:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_id = int(box.cls[0])
                label = self.model.names[class_id]

                # 박스 그리기
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

                text = f"{label}: {confidence:.2f}"
                (text_width, text_height), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )

                text_y = max(y1, text_height + 10)
                cv2.rectangle(
                    image,
                    (x1, text_y - text_height - 10),
                    (x1 + text_width, text_y),
                    (0, 255, 0),
                    -1,
                )
                cv2.putText(
                    image,
                    text,
                    (x1, text_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    2,
                )
        return image

    def _process_stream(self, cap, window_name: str, conf: float = 0.5):
        """실시간 스트림 처리 (FPS 측정 포함)"""
        if not cap.isOpened():
            print(" 오류: 비디오 스트림을 열 수 없습니다.")
            return

        print(
            "▶️ 실시간 영상 탐지 시작! ('q' 키: 종료 / 's' 키: 현재 화면 캡처)"
        )

        prev_time = time.time()
        fps = 0.0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("영상 스트림이 종료되었거나 프레임을 읽을 수 없습니다.")
                break

            # --- 실시간 FPS 계산 ---
            current_time = time.time()
            time_diff = current_time - prev_time
            if time_diff > 0:
                fps = 1.0 / time_diff
            prev_time = current_time

            # --- YOLOv8 추론 ---
            # stream=True 옵션을 주면 메모리 효율을 극대화하여 실시간성에 유리합니다.
            results = self.model(frame, conf=conf, stream=True)

            # --- 시각화 ---
            annotated_frame = self._draw_boxes(
                frame, results, conf_threshold=conf, fps=fps
            )

            cv2.imshow(window_name, annotated_frame)

            # --- 키입력 처리 ---
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):  # 실시간 화면 스냅샷 캡처 기능
                filename = f"capture_{int(time.time())}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"📸 현재 화면이 저장되었습니다: {filename}")