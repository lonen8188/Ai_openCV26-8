# 파이썬에서 .venv를 사용하는 이유
# 프로젝트마다 파이썬의 버전이나 라이브러리 버전을 각각 따로 사용하려고 함
# 터미널에 들어가면 ps(파워쉘)로 나올 수 있는데 우리는 cmd로 변경해서 활용

# 수동으로 가상환경을 나오고 싶으면 : deactivate
# 가상환경으로 재진입하고 싶으면 : .venv\Scripts\activate
# 최신 pip 설치 : python -m pip install --upgrade pip
# 차후 배포용 코드 : pip freeze > requirements.txt
# -> 개발 후 배포시 pip install 했던 목록을 보관하고 재설치 용
# 재설치 : pip install -r requirements.txt

# opencv : ai Vision분야에 특화된 라이브러리 임
# 객체를 찾아 온 것을 박싱 해주는 역할과 이미지 처리를 담당함.

# ultralytics : yolo라는 ai Vision 모델을 파이썬에서 활용하게 함
# pip install opencv-python ultralytics

import cv2
from ultralytics import YOLO


def detect_objects_in_image(image_path: str, confidence_threshold: float = 0.5):
    # 1. YOLOv8 사전 학습 모델 로드 (nano 버전: 빠른 속도, 가벼움)
    # 더 높은 정확도를 원하시면 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt' 등을 사용하세요.
    model = YOLO("yolov8n.pt")

    # 2. 이미지 읽기
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: 이미지를 로드할 수 없습니다. 경로를 확인해주세요: {image_path}")
        return

    # 3. 모델 추론 (Inference)
    results = model(image, conf=confidence_threshold)

    # 4. 검출 결과 시각화
    for result in results:
        boxes = result.boxes  # 감지된 객체들의 바운딩 박스 정보

        for box in boxes:
            # 좌표 추출 (x1, y1, x2, y2)
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # 신뢰도 및 클래스 정보
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            label = model.names[class_id]

            # 바운딩 박스 그린 후 텍스트 표시
            # 박스 그리기 (초록색, 두께 2)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 라벨 및 신뢰도 문자열 생성
            text = f"{label}: {confidence:.2f}"

            # 텍스트 위치 및 배경 설정
            (text_width, text_height), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                image,
                (x1, y1 - text_height - 10),
                (x1 + text_width, y1),
                (0, 255, 0),
                -1,
            )
            cv2.putText(
                image,
                text,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
            )

    # 5. 결과 화면 출력 및 저장
    cv2.imshow("YOLOv8 Object Detection", image)
    cv2.imwrite("output_detected.jpg", image)  # 감지 결과 이미지 저장

    # 키 입력을 기다린 후 창 닫기
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # 검출하고 싶은 이미지 경로를 입력하세요.
    IMAGE_PATH = "sample.jpg"
    detect_objects_in_image(IMAGE_PATH)



