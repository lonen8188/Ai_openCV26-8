import time
import cv2
from .base_service import BaseYoloService


class VideoDetectionService(BaseYoloService):

    def detect(self, video_path: str, conf: float = 0.5):
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"❌ 오류: 동영상 파일을 열 수 없습니다. ({video_path})")
            return

        window_name = "YOLOv8 - Video Detection"

        # -------------------------------------------------------------
        # 1. 창 크기 고정 설정 (가로 1280, 세로 720 기준)
        # -------------------------------------------------------------
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

        print("▶️ 동영상 객체 탐지 시작! ('q' 키: 종료 / 's' 키: 화면 캡처)")

        prev_time = time.time()
        fps = 0.0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("동영상 재생이 완료되었습니다.")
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

                # 지정해둔 고정 크기 창에 출력
                cv2.imshow(window_name, annotated_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    filename = f"video_capture_{int(time.time())}.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    print(f"📸 현재 프레임이 저장되었습니다: {filename}")

        except Exception as e:
            print(f"❌ 동영상 처리 중 오류 발생: {e}")

        finally:
            print("[VideoDetectionService] 자원 해제 중...")
            if cap is not None and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()