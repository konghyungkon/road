"""
01_dataProcess.py

Road Extraction Project - 데이터 전처리 스크립트 (최종 수정 버전)

📌 주요 기능
1. 데이터 로드: train/val 폴더의 모든 이미지를 가져와서 섞는다 (Shuffle).
2. 메모리 최적화:
   - 데이터를 uint8(0~255) 상태로 유지해서 램 사용량을 1/4로 줄임.
   - CHUNK 시스템: 데이터를 리스트에 계속 쌓지 않고, 1000장 찰 때마다 임시 파일로 저장하고 비움.
3. 시각화: 잘라낸 패치가 제대로 도로인지 './check_patches' 폴더에 처음 20장을 저장해줌.
"""

from PIL import Image
import glob
import numpy as np
from sklearn.model_selection import train_test_split
import os
import shutil
import random  # 섞기 위해 필요

# -------------------------------------------------------------------
# 1. 기본 설정 (경로, 이미지 크기, 리스트 초기화)
# -------------------------------------------------------------------

# 경로 설정
base_dir = './archive/tiff/'
temp_dir = './temp_chunks/'     # 램 절약을 위해 임시로 저장할 폴더
categories = ['train', 'val']   # 가져올 폴더 목록

# 시각화 확인용 폴더 (잘 잘렸는지 눈으로 확인용)
save_img_check = './check_patches/images/'
save_mask_check = './check_patches/masks/'

# 폴더 초기화 (기존 파일 삭제 후 새로 생성)
for d in [temp_dir, save_img_check, save_mask_check]:
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)

# 📌 파라미터 설정
patch_size = 256  # 모델 입력 크기 (256x256)
step = 256        # 겹치지 않게 자름 (메모리 절약 & 중복 방지)
CHUNK_SIZE = 1000 # ✅ 1000장 모일 때마다 저장하고 메모리 비움!

print("🔄 파일 리스트 검색 및 셔플 중...")

# 1. 모든 파일 경로 가져오기 (train, val 폴더 합치기)
# glob을 사용하여 모든 .tiff, .tif 파일을 찾습니다.
all_img_files = sorted(glob.glob(base_dir + 'train/*.tiff') + glob.glob(base_dir + 'val/*.tiff'))
all_mask_files = sorted(glob.glob(base_dir + 'train_labels/*.tif') + glob.glob(base_dir + 'val_labels/*.tif'))

# 개수 확인
if len(all_img_files) != len(all_mask_files):
    print("🚨 [비상] 이미지와 마스크 파일 개수가 다릅니다! 경로를 확인하세요.")
    exit()

# 2. 파일 리스트 랜덤으로 섞기 (Shuffle)
# 학습 효과를 높이기 위해 데이터를 미리 섞습니다.
combined = list(zip(all_img_files, all_mask_files))
random.shuffle(combined)
all_img_files, all_mask_files = zip(*combined)

print(f"📂 총 {len(all_img_files)}개의 원본 이미지를 발견했습니다. 전처리 시작! 🚀")


# -------------------------------------------------------------------
# 2. 전처리 루프 (이미지 자르기 -> 필터링 -> 조각 저장)
# -------------------------------------------------------------------
X_buffer = []  # 임시 저장소 (1000개 차면 비움)
Y_buffer = []
chunk_idx = 0
saved_check_count = 0  # 확인용 이미지 저장 카운트

# tqdm이 없어도 진행 상황을 알 수 있게 i를 사용
for i, (img_path, mask_path) in enumerate(zip(all_img_files, all_mask_files)):
    try:
        # 1) 이미지 열기
        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L') # 마스크는 흑백

        # 2) 패딩 (이미지 크기가 256으로 딱 안 떨어지면 검은 여백 추가)
        w, h = img.size
        pad_w = (patch_size - (w % patch_size)) % patch_size
        pad_h = (patch_size - (h % patch_size)) % patch_size

        if pad_w > 0 or pad_h > 0:
            img_padded = Image.new("RGB", (w + pad_w, h + pad_h), (0, 0, 0))
            mask_padded = Image.new("L", (w + pad_w, h + pad_h), 0)
            img_padded.paste(img, (0, 0))
            mask_padded.paste(mask, (0, 0))
            img, mask = img_padded, mask_padded
            w, h = img.size

        # 3) 타일링 (이중 for문으로 조각조각 자르기)
        for y in range(0, h, step):
            for x in range(0, w, step):
                # 자르기 (Crop)
                img_patch = img.crop((x, y, x + patch_size, y + patch_size))
                mask_patch = mask.crop((x, y, x + patch_size, y + patch_size))

                # --- 마스크 전처리 및 필터링 ---
                mask_arr = np.array(mask_patch)
                # 0~255 값을 0과 1로 변환 (Thresholding)
                # uint8 타입을 유지해야 메모리가 절약됨!
                mask_arr = (mask_arr > 127).astype(np.uint8)
                mask_arr = mask_arr.reshape(patch_size, patch_size, 1)

                # [필터링] 도로(흰색, 1)가 너무 적으면(50픽셀 미만) 학습 데이터에서 뺌
                # 검은 배경만 배우는 것을 방지
                if np.sum(mask_arr) < 50:
                    continue

                # --- 버퍼에 추가 (아직 저장 안 함) ---
                X_buffer.append(np.array(img_patch, dtype=np.uint8))
                Y_buffer.append(mask_arr)

                # --- [확인용] 맨 처음 20장은 사진 파일로 저장해봄 ---
                if saved_check_count < 20:
                    check_name = f"check_{i}_{y}_{x}.png"
                    img_patch.save(os.path.join(save_img_check, check_name))

                    # 마스크는 0,1이라 눈에 안 보이니 255를 곱해서 저장
                    mask_vis = (mask_arr * 255).astype(np.uint8).squeeze()
                    Image.fromarray(mask_vis, mode='L').save(os.path.join(save_mask_check, check_name))
                    saved_check_count += 1

                # =======================================================
                # [🔥 핵심] 버퍼가 1000개 차면 임시 파일로 저장하고 비운다! (CHUNK)
                # =======================================================
                if len(X_buffer) >= CHUNK_SIZE:
                    # npy 파일로 저장 (uint8 상태 유지 -> 용량 작음)
                    x_np = np.array(X_buffer, dtype=np.uint8)
                    y_np = np.array(Y_buffer, dtype=np.uint8)

                    np.save(os.path.join(temp_dir, f"chunk_X_{chunk_idx}.npy"), x_np)
                    np.save(os.path.join(temp_dir, f"chunk_Y_{chunk_idx}.npy"), y_np)

                    print(f"   💾 [저장] Chunk {chunk_idx} 완료 (데이터 1,000개 누적)")

                    # 메모리 초기화
                    X_buffer = []
                    Y_buffer = []
                    chunk_idx += 1

        if i % 10 == 0:
            print(f"▶ {i}번째 원본 이미지 처리 중...")

    except Exception as e:
        print(f"🚨 에러 발생 ({i}번 파일): {e}")

# -------------------------------------------------------------------
# 3. 마무리 (남은 데이터 저장 및 합치기)
# -------------------------------------------------------------------

# 반복문이 끝났는데 버퍼에 남은 데이터가 있다면 마지막으로 저장
if len(X_buffer) > 0:
    x_np = np.array(X_buffer, dtype=np.uint8)
    y_np = np.array(Y_buffer, dtype=np.uint8)
    np.save(os.path.join(temp_dir, f"chunk_X_{chunk_idx}.npy"), x_np)
    np.save(os.path.join(temp_dir, f"chunk_Y_{chunk_idx}.npy"), y_np)
    print(f"💾 마지막 Chunk {chunk_idx} 저장 완료")

print("\n🔄 흩어진 조각 파일들을 하나로 합치는 중... (Merge)")

# 저장된 조각 파일 불러오기
chunk_X_files = sorted(glob.glob(os.path.join(temp_dir, "chunk_X_*.npy")))
chunk_Y_files = sorted(glob.glob(os.path.join(temp_dir, "chunk_Y_*.npy")))

if len(chunk_X_files) > 0:
    try:
        # 하나로 합치기 (Concatenate)
        # uint8 상태로 합치므로 8GB 램에서도 비교적 안전함
        X_final = np.concatenate([np.load(f) for f in chunk_X_files], axis=0)
        Y_final = np.concatenate([np.load(f) for f in chunk_Y_files], axis=0)

        print(f"✅ 합체 완료! 전체 데이터 Shape: {X_final.shape}")
        print("   (참고: 데이터는 0~255 정수형입니다. 학습 때 255로 나눠야 합니다.)")

        # Train / Test 분리 (9:1 비율)
        print("✂️ Train/Test 데이터 분리 중...")
        X_train, X_test, Y_train, Y_test = train_test_split(X_final, Y_final, test_size=0.1, random_state=777)

        # 최종 파일 저장
        np.save('./binary_X_train.npy', X_train)
        np.save('./binary_X_test.npy', X_test)
        np.save('./binary_Y_train.npy', Y_train)
        np.save('./binary_Y_test.npy', Y_test)

        print("🎉 모든 전처리 완료! 임시 폴더를 삭제합니다.")
        shutil.rmtree(temp_dir)

        print("\n✅ 다음 단계: 02_deepLearningAndTraining.py를 실행하세요!")
        print("💡 주의: 02번 코드 데이터 로드 부분에 'X_train / 255.0'이 있는지 꼭 확인하세요!")

    except MemoryError:
        print("🚨 [비상] 합치는 과정에서 램이 부족합니다!")
        print("   -> 해결책: 데이터를 합치지 말고 Generator 방식을 써야 합니다.")
else:
    print("❌ 생성된 데이터가 없습니다. 경로 설정을 확인하세요.")