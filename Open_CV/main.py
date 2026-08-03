# main.py
# ├── .venv/
# ├── services/                  # 📂 서비스 모듈 패키지
# │   ├── __init__.py            # 클래스 내보내기 정의
# │   ├── base_service.py        # YOLO 모델 및 커스텀 박싱 공통 로직
# │   ├── image_service.py       # 1. 사진 탐지
# │   ├── video_service.py       # 2. 동영상 탐지
# │   ├── webcam_service.py      # 3. 노트북 CAM 탐지
# │   └── youtube_service.py     # 4. 유튜브 탐지
# ├── main.py                    # 🚀 메인 메뉴 실행 파일
# └── requirements.txt


import os
from services.image_service import ImageDetectionService
from services.ipcam_service import IpcamDetectionService
from services.video_service import VideoDetectionService
from services.webcam_service import WebcamDetectionService
from services.youtube_service import YoutubeDetectionService

def print_menu():
    print("\n" + "=" * 40)
    print(" YOLOv8 객체 탐지 시스템 ")
    print("=" * 40)
    print("1. 사진 객체 탐지")
    print("2. 동영상 파일 객체 탐지")
    print("3. 노트북 CAM 객체 탐지")
    print("4. 유튜브 영상 객체 탐지")
    print("5. IP CAM 객체 탐지 (RTSP)")
    print("0. 프로그램 종료")
    print("=" * 40)


def main():
    # 사용 모델 지정 (yolov8n.pt, yolov8s.pt, yolov8m.pt 등)
    MODEL_NAME = "yolov8n.pt"

    # 개별 서비스 클래스 인스턴스 생성
    print("서비스 모듈을 초기화하고 있습니다...")
    image_service = ImageDetectionService(MODEL_NAME)
    video_service = VideoDetectionService(MODEL_NAME)
    webcam_service = WebcamDetectionService(MODEL_NAME)
    youtube_service = YoutubeDetectionService(MODEL_NAME)
    ipcam_service = IpcamDetectionService(MODEL_NAME)

    while True:
        print_menu()
        choice = input("원하는 메뉴 번호를 선택하세요: ").strip()

        if choice == "1":
            image_path = input("이미지 파일 경로를 입력하세요 (예: sample.jpg): ").strip()
            if os.path.exists(image_path):
                image_service.detect(image_path)
            else:
                print(f" 파일이 존재하지 않습니다: {image_path}")

        elif choice == "2":
            video_path = input("동영상 파일 경로를 입력하세요 (예: sample.mp4): ").strip()
            if os.path.exists(video_path):
                video_service.detect(video_path)
            else:
                print(f" 파일이 존재하지 않습니다: {video_path}")

        elif choice == "3":
            print("노트북 카메라 탐지를 시작합니다...")
            webcam_service.detect(camera_index=0)

        elif choice == "4":
            url = input("유튜브 URL을 입력하세요: ").strip()
            if url:
                youtube_service.detect(url)
            else:
                print(" 올바른 URL을 입력해주세요.")

        elif choice == "5":
            print("\n" + "-" * 30)
            print("IP 카메라 선택")
            print("-" * 30)
            print("1. IP Camera 1 (320호_앞오른쪽)")
            print("2. IP Camera 2 (320호_앞왼쪽)")
            print("3. IP Camera 3 (320호_뒤오른쪽)")
            print("-" * 30)

            cam_choice = input("연결할 카메라 번호를 선택하세요 (1~3): ").strip()
            if cam_choice in ["1", "2", "3"]:
                ipcam_service.detect(cam_choice)
            else:
                print("잘못된 선택입니다. 1~3 사이의 숫자를 입력해주세요.")

        elif choice == "0":
            print("\n프로그램을 종료합니다. 이용해 주셔서 감사합니다!")
            break

        else:
            print(" 잘못된 선택입니다. 0~4 사이의 숫자를 입력해주세요.")


if __name__ == "__main__":
    main()