import cv2
from .base_service import BaseYoloService


class WebcamDetectionService(BaseYoloService):

    def detect(
        self,
        camera_index: int = 0,
        conf: float = 0.5,
        width: int = 1280,
        height: int = 720,
    ):
        print("노트북 카메라 연결 중...")
        cap = cv2.VideoCapture(camera_index)

        # 실시간 성능 확보를 위한 해상도 및 버퍼 설정
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 버퍼 지연(Latency) 최소화

        try:
            self._process_stream(cap, "YOLOv8 - Realtime Webcam", conf)
        finally:
            if cap is not None and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()