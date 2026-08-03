import cv2
from .base_service import BaseYoloService


class ImageDetectionService(BaseYoloService):

    def detect(self, image_path: str, conf: float = 0.5):
        image = cv2.imread(image_path)
        if image is None:
            print(f" 오류: 이미지를 불러올 수 없습니다. ({image_path})")
            return

        try:
            # 1. YOLOv8 추론
            results = self.model(image, conf=conf)

            # 2. 커스텀 바운딩 박스 시각화 (이미지는 FPS 표기 필요 없으므로 0으로 전달)
            annotated_image = self._draw_boxes(
                image, results, conf_threshold=conf, fps=0.0
            )

            # 3. 화면 표시 (저장 로직 제거)
            print("탐지 완료! (아무 키나 누르면 창이 닫힙니다.)")
            cv2.imshow("YOLOv8 - Image Detection", annotated_image)

            # 4. 키 입력 대기 후 창 닫기
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        except Exception as e:
            print(f"사진 처리 중 오류 발생: {e}")