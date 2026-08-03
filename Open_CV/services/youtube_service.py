import cv2
# pip install cap-from-youtube
from cap_from_youtube import cap_from_youtube
from .base_service import BaseYoloService

class YoutubeDetectionService(BaseYoloService):
    def detect(self, youtube_url: str, resolution: str = "720p", conf: float = 0.5):
        cap = None
        try:
            print("유튜브 영상 스트림 가져오는 중...")
            cap = cap_from_youtube(youtube_url, resolution)
            self._process_stream(cap, "YOLOv8 - YouTube Detection", conf)
        except Exception as e:
            print(f" 유튜브 영상 처리 중 오류 발생: {e}")
        finally:
            if cap is not None and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()