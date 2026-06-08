"""
02_deepLearningAndTraining.py

Road Extraction Project - U-Net 모델 학습 (최종_최종_Final.py)

📌 이 코드의 특징 (형님 컴퓨터 맞춤형 최적화)
   1. [램 보호] mmap_mode='r':
      - 수 기가바이트짜리 데이터를 램에 올리지 않고 하드디스크에 둔 채 연결만 합니다.
      - 램 8GB여도 절대 안 터집니다.

   2. [GPU 가속] Workers=4 & Memory Growth:
      - CPU가 데이터 준비하는 동안 GPU가 놀지 않도록 '일꾼 4명'을 투입합니다.
      - GPU 메모리 초기화 오류를 막기 위해 '필요한 만큼만 메모리를 쓰도록' 설정했습니다.

   3. [속도 향상] 제너레이터(Generator):
      - 학습할 때 딱 필요한 만큼(Batch 8개)만 꺼내서 처리하고 바로 버립니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import Sequence # 제너레이터(데이터 공급기) 부품
import gc # 메모리 청소부

# ============================================================
# [🔥 핵심 1] GPU 메모리 동적 할당 설정
# 이걸 안 하면 텐서플로우가 "나 혼자 그래픽카드 다 쓸래!" 하다가 뻗을 수 있음.
# ============================================================
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            # "메모리를 처음부터 다 잡지 말고, 필요할 때마다 조금씩 늘려가라"는 설정
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU {len(gpus)}개 감지 완료! (CUDA 가속 켜짐 🚀)")
    except RuntimeError as e:
        print(f"⚠ GPU 설정 오류: {e}")
else:
    print("⚠ GPU가 없습니다. CPU로 돌리면 많이 느릴 겁니다.")

# ============================================================
# [🔥 핵심 2] 커스텀 데이터 공급기 (제너레이터)
# 램 폭발을 막고, CPU가 데이터를 미리미리 준비하게 만드는 클래스
# ============================================================
class RoadGenerator(Sequence):
    def __init__(self, x_set, y_set, batch_size, shuffle=False):
        self.x, self.y = x_set, y_set # 원본 데이터 (하드디스크 연결본)
        self.batch_size = batch_size  # 한 번에 가져올 덩어리 크기 (예: 8개)
        self.shuffle = shuffle        # 데이터 섞기 여부
        self.indices = np.arange(len(self.x)) # 데이터 번호표 (0, 1, 2...)

        # 시작할 때 한 번 섞어줌 (골고루 학습하기 위해)
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        # "총 몇 번 가져가야 1 epoch(전체 공부)가 끝나냐?"에 대한 대답
        # 전체 데이터 / 배치 사이즈 (올림 처리)
        return int(np.ceil(len(self.x) / self.batch_size))

    def __getitem__(self, idx):
        """
        [가장 중요한 부분]
        학습 도중 실시간으로 데이터를 꺼내서 가공해주는 함수
        """
        # 1. 이번에 가져갈 데이터 번호표 8개를 고름
        indices = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]

        # 2. 하드디스크에서 딱 8장만 읽어옴 (아직 uint8이라 용량 작음)
        batch_x = self.x[indices]
        batch_y = self.y[indices]

        # 3. [여기서만 램 사용]
        #    가져온 8장을 실수형(float32)으로 바꾸고 255로 나눠서 정규화(0~1)
        #    사용 후에는 즉시 메모리에서 해제되므로 램이 항상 쾌적함!
        return batch_x.astype(np.float32) / 255.0, batch_y.astype(np.float32)

    def on_epoch_end(self):
        # 1 epoch 끝날 때마다 순서를 다시 섞어줌 (AI가 문제 순서 외우는 거 방지)
        if self.shuffle:
            np.random.shuffle(self.indices)

# ============================================================
# 2. 데이터 연결 (로딩 아님! 연결임!)
# ============================================================
print("Step 1: 데이터 파일 연결 중 (mmap 모드)...")

try:
    # mmap_mode='r':
    # 데이터를 램에 "복사"하는 게 아니라, 하드디스크 파일을 "참조"만 함.
    # 파일이 100GB여도 램은 거의 안 씀.
    X_train = np.load('./binary_X_train.npy', mmap_mode='r')
    Y_train = np.load('./binary_Y_train.npy', mmap_mode='r')
    X_test  = np.load('./binary_X_test.npy', mmap_mode='r')
    Y_test  = np.load('./binary_Y_test.npy', mmap_mode='r')

    print(f"   ✅ 데이터 연결 성공! (Train: {len(X_train)}장)")

    # 이미지 크기 정보만 살짝 읽어옴
    image_h, image_w, channels = X_train.shape[1], X_train.shape[2], X_train.shape[3]

except FileNotFoundError:
    print("❌ [오류] 01번 파일 먼저 돌려서 .npy 파일 만들어오세요!")
    exit()

# ============================================================
# 3. 공급기(Generator) 가동
# ============================================================
BATCH_SIZE = 8 # 램 8GB 기준 안전빵

# 학습용: 데이터를 랜덤으로 섞어서 공급
train_gen = RoadGenerator(X_train, Y_train, BATCH_SIZE, shuffle=True)
# 검증용: 데이터를 순서대로 공급
test_gen  = RoadGenerator(X_test, Y_test, BATCH_SIZE, shuffle=False)

# ============================================================
# 4. 모델 설계 (U-Net) & 평가 지표
# ============================================================
def dice_coef(y_true, y_pred, smooth=1e-7):
    # (설명) 도로처럼 얇은 걸 찾을 때 정확도보다 훨씬 믿을만한 점수표
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (
            tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )

def build_unet(input_shape):
    inputs = Input(shape=input_shape)

    # --- Encoder (압축 과정) ---
    c1 = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs); c1 = Conv2D(32, (3, 3), activation='relu', padding='same')(c1); p1 = MaxPooling2D((2, 2))(c1)
    c2 = Conv2D(64, (3, 3), activation='relu', padding='same')(p1); c2 = Conv2D(64, (3, 3), activation='relu', padding='same')(c2); p2 = MaxPooling2D((2, 2))(c2)
    c3 = Conv2D(128, (3, 3), activation='relu', padding='same')(p2); c3 = Conv2D(128, (3, 3), activation='relu', padding='same')(c3); p3 = MaxPooling2D((2, 2))(c3)

    # --- Bottleneck (핵심 특징) ---
    c4 = Conv2D(256, (3, 3), activation='relu', padding='same')(p3); c4 = Conv2D(256, (3, 3), activation='relu', padding='same')(c4); d4 = Dropout(0.5)(c4)

    # --- Decoder (복원 과정) ---
    u5 = UpSampling2D((2, 2))(d4); u5 = Conv2D(128, (2, 2), activation='relu', padding='same')(u5); m5 = concatenate([u5, c3]); c5 = Conv2D(128, (3, 3), activation='relu', padding='same')(m5); c5 = Conv2D(128, (3, 3), activation='relu', padding='same')(c5)
    u6 = UpSampling2D((2, 2))(c5); u6 = Conv2D(64, (2, 2), activation='relu', padding='same')(u6); m6 = concatenate([u6, c2]); c6 = Conv2D(64, (3, 3), activation='relu', padding='same')(m6); c6 = Conv2D(64, (3, 3), activation='relu', padding='same')(c6)
    u7 = UpSampling2D((2, 2))(c6); u7 = Conv2D(32, (2, 2), activation='relu', padding='same')(u7); m7 = concatenate([u7, c1]); c7 = Conv2D(32, (3, 3), activation='relu', padding='same')(m7); c7 = Conv2D(32, (3, 3), activation='relu', padding='same')(c7)

    outputs = Conv2D(1, (1, 1), activation='sigmoid')(c7)
    return Model(inputs, outputs, name="Road_UNet")

# ============================================================
# 5. 학습 시작 (일꾼 투입!)
# ============================================================
print("\nStep 2: 모델 생성 및 컴파일...")
model = build_unet((image_h, image_w, channels))
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', dice_coef])

checkpoint_path = './road_unet_final.keras'
callbacks = [
    ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True, verbose=1)
]

print("\nStep 3: 학습 시작! (일꾼 4명 투입 👷👷👷👷)")
gc.collect() # 시작 전 메모리 청소

# 🔥 [핵심 최적화 옵션]
# workers=4: 데이터 로딩을 4개의 스레드가 나눠서 함 (GPU 대기 시간 최소화)
# use_multiprocessing=False: 윈도우에서는 False가 에러 없이 안정적임
history = model.fit(
    train_gen,
    epochs=5,
    validation_data=test_gen,
    callbacks=callbacks,
    verbose=1
)

print("✅ 학습 완료! GPU야 고생했어!")

# ============================================================
# 6. 결과 그래프 확인
# ============================================================
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1); plt.plot(history.history['accuracy'], label='Train'); plt.plot(history.history['val_accuracy'], label='Val'); plt.title('Accuracy'); plt.legend()
plt.subplot(1, 3, 2); plt.plot(history.history['loss'], label='Train'); plt.plot(history.history['val_loss'], label='Val'); plt.title('Loss'); plt.legend()
plt.subplot(1, 3, 3); plt.plot(history.history['dice_coef'], label='Train'); plt.plot(history.history['val_dice_coef'], label='Val'); plt.title('Dice Score'); plt.legend()
plt.tight_layout(); plt.show()