
# Conformal Triage — Public Datasets Edition

본 패키지는 더미 데이터 없이 **공개 데이터셋**으로 바로 실행 가능하도록 구성했습니다.

- **EHR (Sepsis 조기 예측)**: *PhysioNet 2019 Early Prediction of Sepsis* (공개, 파일 단위 PSV) → 전처리 스크립트로 CSV 생성.  
- **Chest X‑ray (다중라벨)**: 학습/검증은 **CheXpert**(`train.csv`, `valid.csv`) 사용, **OOD 테스트**는 **NIH ChestX‑ray14**로 교차 데이터셋 평가.

> ⚠️ 임상 사용 금지(연구용). 각 데이터셋의 이용 약관/인용 규칙을 준수하십시오.

## 1) 환경 세팅
```bash
conda env create -f environment.yml
conda activate conformal-triage-public
```

## 2) 데이터 준비 & 전처리

### 2.1 Chest X‑ray (CheXpert → 학습/ID, NIH14 → OOD)
- **CheXpert**: 신청 후 다운로드 (루트에 `train.csv`, `valid.csv`, `CheXpert-v1.0/train/..., CheXpert-v1.0/valid/...`)  
- **NIH ChestX‑ray14**: NIH Box/Google Cloud 등에서 다운로드(이미지와 `Data_Entry_2017_v2020.csv`).

> 경로가 준비되면 아래 스크립트를 실행하여 **절대 경로 CSV**를 생성합니다.
```bash
# CheXpert: train/calib/id_test CSV 생성
python scripts/prepare_chexpert_splits.py   --chexpert_root /PATH/TO/CheXpert-v1.0   --out_dir data/xray   --labels Atelectasis Cardiomegaly Consolidation Edema Pleural_Effusion   --calib_frac 0.1

# NIH14: OOD 테스트 CSV 생성
python scripts/prepare_nih14_ood.py   --nih_images_root /PATH/TO/NIH/images   --nih_labels_csv /PATH/TO/Data_Entry_2017_v2020.csv   --out_csv data/xray/nih14_ood_test.csv   --labels Atelectasis Cardiomegaly Consolidation Edema Pleural_Effusion   --max_per_label 8000  # 선택: OOD 샘플 수 제한
```

### 2.2 EHR (PhysioNet 2019 Sepsis)
- Challenge 페이지에서 **Training set** 디렉토리를 다운로드(환자별 `.psv` 파일).  
- 아래 스크립트로 **6시간 horizon** 조기예측용 피처 CSV 생성(Train/Calib/ID/OOD split).
```bash
python scripts/prepare_physionet_sepsis2019.py   --train_dir /PATH/TO/training_set   --out_dir data/ehr   --horizon 6   --test_frac 0.2 --calib_frac 0.2 --ood_by_time true
```

## 3) 학습/평가 실행

### 3.1 EHR (Sepsis 6h)
```bash
python -m src.train.train_ehr --config configs/ehr_sepsis2019.yaml
```

### 3.2 Chest X‑ray (CheXpert 학습 + NIH OOD)
```bash
python -m src.train.train_xray --config configs/xray_chexpert_nih.yaml
```

## 4) 결과 보기
```bash
python -m src.train.evaluate --exp_dir experiments/ehr_sepsis2019
python -m src.train.evaluate --exp_dir experiments/xray_chexpert_nih
```

## 인용 & 출처
- **CheXpert**: Irvin et al., AAAI 2019; Datasheet (Garbin et al., 2021).  
- **MIMIC‑CXR‑JPG**(선택적 확장): Johnson et al., PhysioNet.  
- **NIH ChestX‑ray14**: Wang et al., CVPR 2017.  
- **PhysioNet 2019 Sepsis Challenge**: Reyna et al., 2020.
