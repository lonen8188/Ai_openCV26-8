import os
import time
import cv2
from .base_service import BaseYoloService

# OpenCV가 FFmpeg를 통해 RTSP 연결 시 TCP 방식을 사용하도록 강제 설정 (패킷 손실 방지)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


class IpcamDetectionService(BaseYoloService):

    def __init__(self, model_name: str = "yolov8n.pt"):
        super().__init__(model_name)
        self.ip_cameras = {
            "1": {"name": "IP Camera 1", "ip": "192.168.0.48"},
            "2": {"name": "IP Camera 2", "ip": "192.168.0.26"},
            "3": {"name": "IP Camera 3", "ip": "192.168.0.29"},
        }

    def _get_rtsp_url(
        self,
        ip: str,
        user: str = "",
        password: str = "",
        port: int = 554,
        stream_path: str = "stream1",
    ) -> str:
        """계정 정보 및 경로를 포함한 RTSP URL 생성"""
        # stream_path 맨 앞의 '/' 제거 처리
        clean_path = stream_path.lstrip("/")

        if user and password:
            return f"rtsp://{user}:{password}@{ip}:{port}/{clean_path}"
        return f"rtsp://{ip}:{port}/{clean_path}"

    def detect(self, cam_choice: str, conf: float = 0.5):
        if cam_choice not in self.ip_cameras:
            print(f"❌ 잘못된 카메라 선택입니다: {cam_choice}")
            return

        cam_info = self.ip_cameras[cam_choice]
        ip = cam_info["ip"]
        cam_name = cam_info["name"]

        print(f"\n [{cam_name}] ({ip}) 접속 정보를 입력하세요.")
        user = input("RTSP 계정 ID (엔터 시 미사용): ").strip()
        password = input("RTSP 비밀번호 (엔터 시 미사용): ").strip()
        stream_path = input(
            "스트림 경로 (기본값: stream1 / 예: live/ch0, Streaming/Channels/101): "
        ).strip()

        if not stream_path:
            stream_path = "stream1"

        rtsp_url = self._get_rtsp_url(
            ip=ip, user=user, password=password, stream_path=stream_path
        )

        # 터미널에 비밀번호가 노출되지 않도록 가린 URL 출력
        masked_url = (
            rtsp_url.replace(f":{password}@", ":******@")
            if password
            else rtsp_url
        )
        print(f"\n📡 [{cam_name}] RTSP 스트림 연결 시도 중...")
        print(f"URL: {masked_url}")

        # FFmpeg 백엔드 명시적 지정
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            print(f"\n 오류: [{cam_name}] ({ip}) 연결에 실패했습니다.")
            print("💡 체크해보세요:")
            print(" 1. VMS 설정 화면에서 카메라의 정확한 RTSP URL 및 포트를 확인했나요?")
            print(" 2. ID와 비밀번호가 올바른가요?")
            print(
                " 3. VLC 미디어 플레이어에서 '미디어 -> 네트워크 스트림 열기'로 주소가 작동하는지 검증해 보세요."
            )
            return

        window_name = f"YOLOv8 - {cam_name} ({ip})"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

        print(
            f"▶️ [{cam_name}] 실시간 객체 탐지 시작! ('q' 키: 종료 / 's' 키: 화면 캡처)"
        )

        prev_time = time.time()
        fps = 0.0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ 프레임을 읽을 수 없거나 연결이 끊겼습니다.")
                    break

                current_time = time.time()
                time_diff = current_time - prev_time
                if time_diff > 0:
                    fps = 1.0 / time_diff
                prev_time = current_time

                results = self.model(frame, conf=conf, stream=True)
                annotated_frame = self._draw_boxes(
                    frame, results, conf_threshold=conf, fps=fps
                )

                cv2.imshow(window_name, annotated_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    filename = f"ipcam_{ip}_{int(time.time())}.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    print(f"📸 현재 프레임이 저장되었습니다: {filename}")

        except Exception as e:
            print(f" IP 카메라 처리 중 오류 발생: {e}")

        finally:
            print(f"[{cam_name}] 자원 해제 중...")
            if cap is not None and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()