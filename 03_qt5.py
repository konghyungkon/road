"""
03_qt5.py
Road Extraction Project - 결과 확인용 GUI 프로그램

📌 특징
   1. 가장자리 보호: 이미지가 256 단위로 안 떨어져도, 검은 여백(Padding)을 붙여서 끝까지 예측함.
   2. 메모리 안전: 큰 이미지도 256x256 조각으로 잘라서 처리하므로 램 안 터짐.
   3. 모델 호환: 02번에서 만든 'road_unet_final.keras'를 불러옴.
"""

import sys
import numpy as np
import cv2
import tensorflow as tf
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QLabel, QFileDialog,
    QSizePolicy, QVBoxLayout, QHBoxLayout
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap, QFont
from tensorflow.keras.models import load_model
from PIL import Image
import os

# --- 환경 변수 설정 (QT 플러그인 충돌 방지) ---
try:
    if 'QT_QPA_PLATFORM_PLUGIN_PATH' in os.environ:
        del os.environ['QT_QPA_PLATFORM_PLUGIN_PATH']
except Exception as e:
    print(f"환경 변수 설정 중 오류: {e}")

# 📌 1, 2번 코드와 동일한 설정 (매우 중요)
IMG_SIZE = 256
MODEL_PATH = './road_unet_final.keras'


# ============================================================
# 0. 커스텀 함수 (모델 불러오기용)
# ============================================================
def dice_coef(y_true, y_pred, smooth=1e-7):
    """
    모델을 불러올 때 이 함수가 정의되어 있어야 에러가 안 남.
    (학습할 때 썼던 거랑 똑같아야 함)
    """
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
            tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


# ============================================================
# 1. 유틸리티 함수: 마스크 -> 이미지 변환
# ============================================================
def convert_mask_to_qt(mask_arr):
    """0과 1로 된 마스크 배열을 화면에 띄울 수 있는 그림으로 변환"""
    # 0/1 마스크 -> 0/255 흑백 이미지
    display_img = (mask_arr * 255).astype(np.uint8)

    # 흑백(2차원)이면 컬러(3차원) 포맷으로 변경 (Qt 호환성)
    if display_img.ndim == 2:
        display_img = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)

    h, w, c = display_img.shape
    bytes_per_line = c * w

    q_image = QImage(
        display_img.copy().data,
        w, h, bytes_per_line,
        QImage.Format_BGR888
    )

    return QPixmap.fromImage(q_image)


# ============================================================
# 2. 메인 화면 클래스
# ============================================================
class Exam(QWidget):
    def __init__(self):
        super().__init__()
        self.path = None
        self.model = None

        self._setup_dynamic_ui()  # 화면 꾸미기
        self.load_ai_model()  # 모델 불러오기

        # 버튼 연결
        self.pushButton_file.clicked.connect(self.button_slot)

    def _setup_dynamic_ui(self):
        """화면 레이아웃 구성"""
        self.setWindowTitle('도로 추출 AI (Road Extraction)')
        self.resize(2000, 1600)  # 창 크기 넉넉하게

        # 위젯(부품) 만들기
        self.pushButton_file = QPushButton("📂 이미지 불러오기")
        self.pushButton_dummy = QPushButton("비디오 기능 (준비중)")
        self.pushButton_dummy.setEnabled(False)  # 비활성화

        self.label_original = QLabel("좌측: 원본 이미지")
        self.label_mask = QLabel("우측: AI 분석 결과")
        self.label_status = QLabel("준비 완료: 이미지를 선택해주세요.")

        # 스타일 꾸미기
        for lbl in [self.label_original, self.label_mask]:
            lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            lbl.setScaledContents(True)  # 이미지 꽉 차게
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("border: 2px dashed #aaa;")  # 점선 테두리

        self.label_status.setFont(QFont("Arial", 14, QFont.Bold))
        self.label_status.setAlignment(Qt.AlignCenter)
        self.label_status.setStyleSheet("color: #333; margin: 10px;")

        # 레이아웃 조립
        main_layout = QVBoxLayout(self)
        btn_layout = QHBoxLayout()
        img_layout = QHBoxLayout()

        btn_layout.addWidget(self.pushButton_file)
        btn_layout.addWidget(self.pushButton_dummy)

        img_layout.addWidget(self.label_original, 1)  # 비율 1
        img_layout.addWidget(self.label_mask, 1)  # 비율 1

        main_layout.addLayout(btn_layout)
        main_layout.addLayout(img_layout, stretch=1)
        main_layout.addWidget(self.label_status)

    def load_ai_model(self):
        """저장된 모델(.keras) 불러오기"""
        if os.path.exists(MODEL_PATH):
            try:
                # custom_objects 필수!
                self.model = load_model(MODEL_PATH, custom_objects={'dice_coef': dice_coef})
                print(f"✅ 모델 로드 성공: {MODEL_PATH}")
                self.label_status.setText(f"✅ 모델 준비 완료! ({MODEL_PATH})")
            except Exception as e:
                print(f"❌ 모델 로드 실패: {e}")
                self.label_status.setText(f"🚨 모델 로드 실패: {e}")
        else:
            self.label_status.setText(f"🚨 모델 파일이 없습니다! 02번 코드를 실행하세요.")

    def button_slot(self):
        """파일 열기 버튼 눌렀을 때"""
        file_dialog = QFileDialog()
        self.path, _ = file_dialog.getOpenFileName(
            self, '이미지 선택', '', "Images (*.png *.jpg *.jpeg *.tif *.tiff)"
        )

        if self.path:
            self.label_status.setText('⏳ 분석 중입니다... 잠시만 기다려주세요.')
            QApplication.processEvents()  # 화면 멈춤 방지

            try:
                # 한글 경로 지원을 위해 PIL 사용
                img = Image.open(self.path).convert('RGB')

                # 원본 먼저 화면에 띄우기
                q_img = QImage(img.tobytes(), img.width, img.height, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(q_img)
                scaled_pixmap = pixmap.scaled(
                    self.label_original.width(),
                    self.label_original.height(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                self.label_original.setPixmap(scaled_pixmap)

                # AI 예측 시작
                self._run_prediction_with_padding(img)

            except Exception as e:
                self.label_status.setText(f'🚨 에러 발생: {e}')
                print(e)
        else:
            self.label_status.setText("파일 선택이 취소되었습니다.")

    def _run_prediction_with_padding(self, original_pil):
        """
        [핵심] 이미지를 조각내서 예측하되,
        가장자리가 잘리지 않도록 검은 여백(Padding)을 붙여서 처리함.
        """
        if self.model is None:
            return

        w, h = original_pil.size
        patch_size = IMG_SIZE

        # -----------------------------------------------------------
        # 1. 패딩 계산 (이미지가 256 배수가 아니면 여백 추가)
        # -----------------------------------------------------------
        pad_w = (patch_size - (w % patch_size)) % patch_size
        pad_h = (patch_size - (h % patch_size)) % patch_size

        # 여백 붙인 새 이미지 생성 (검은색 배경)
        img_padded = Image.new("RGB", (w + pad_w, h + pad_h), (0, 0, 0))
        img_padded.paste(original_pil, (0, 0))

        new_w, new_h = img_padded.size  # 패딩된 크기

        # 결과 담을 도화지 (마스크)
        full_mask = np.zeros((new_h, new_w), dtype=np.float32)

        # -----------------------------------------------------------
        # 2. 타일링 예측 (조각조각 처리)
        # -----------------------------------------------------------
        n_h = new_h // patch_size
        n_w = new_w // patch_size
        total_patches = n_h * n_w

        self.label_status.setText(f"🧩 총 {total_patches}개 조각 분석 중...")
        QApplication.processEvents()

        count = 0
        for i in range(n_h):
            for j in range(n_w):
                # 좌표 계산
                y1, x1 = i * patch_size, j * patch_size
                y2, x2 = y1 + patch_size, x1 + patch_size

                # 잘라내기
                patch = img_padded.crop((x1, y1, x2, y2))

                # 정규화 (0~255 -> 0~1) ★필수★
                patch_arr = np.array(patch, dtype=np.float32) / 255.0

                # 차원 추가: (256, 256, 3) -> (1, 256, 256, 3)
                patch_input = np.expand_dims(patch_arr, axis=0)

                # 예측
                pred = self.model.predict(patch_input, verbose=0)
                pred_mask = pred[0].squeeze()  # (256, 256)

                # 결과 붙여넣기
                full_mask[y1:y2, x1:x2] = pred_mask

                # 진행률 표시
                count += 1
                if count % 5 == 0:
                    prog = (count / total_patches) * 100
                    self.label_status.setText(f"분석 중... {prog:.1f}% ({count}/{total_patches})")
                    QApplication.processEvents()

        # -----------------------------------------------------------
        # 3. 마무리 (패딩 제거 & 화면 표시)
        # -----------------------------------------------------------
        # 아까 붙였던 검은 여백 다시 잘라내기
        final_mask = full_mask[:h, :w]

        # 0.5보다 크면 도로(1), 아니면 배경(0)
        binary_mask = (final_mask > 0.5).astype(np.uint8)

        # 화면에 띄우기 (👉 라벨 크기에 맞춰서 스케일링 추가)
        mask_pixmap = convert_mask_to_qt(binary_mask)

        # 🔽 여기서 라벨 크기에 맞춰 축소
        scaled_mask = mask_pixmap.scaled(
            self.label_mask.width(),
            self.label_mask.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.label_mask.setPixmap(scaled_mask)

        self.label_status.setText('✨ 도로 추출 완료!')
        print(f"분석 끝! 최종 마스크 크기: {binary_mask.shape}")


# 프로그램 실행
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Exam()
    window.show()
    sys.exit(app.exec_())