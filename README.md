# 香菇裙邊二元語意分割（UNet + SegFormer-B0）

使用 Roboflow 標註資料訓練 UNet（segmentation_models_pytorch + ResNet34 encoder）或
Hugging Face Transformers SegFormer-B0，對香菇照片中的裙邊（`mushroom_skirt`）做二元語意分割。
環境由 [uv](https://docs.astral.sh/uv/) 管理。

## 專案結構

```
├── data/processed/     # 統一格式：images/ + masks/ + splits.json
├── src/
│   ├── download_data.py  # 從 Roboflow 取得資料；version 模式在此 COCO → 二值遮罩
│   ├── dataset.py        # PyTorch Dataset + albumentations 增強
│   ├── model.py          # SMP UNet + SegFormer-B0 + DiceBCE loss
│   ├── train.py          # 訓練迴圈（AMP、早停、存最佳權重）
│   ├── predict.py        # 推論：輸出遮罩 PNG + 綠色疊圖
│   ├── compare.py        # validation split 比較與報告
│   └── utils.py
├── tests/                # pytest 測試
│   ├── conftest.py
│   ├── test_model.py
│   ├── test_train.py
│   ├── test_predict.py
│   └── test_compare.py
├── checkpoints/          # UNet：best.pt / last.pt
│   └── segformer_b0/     # SegFormer-B0：best.pt / last.pt
├── outputs/              # UNet 訓練曲線、預測結果
│   └── segformer_b0/     # SegFormer-B0 訓練曲線、summary
└── .env                  # ROBOFLOW_API_KEY（勿外洩、勿 commit）
```

## 常用指令（皆在專案根目錄執行）

```bash
# 1. 取得資料：抓取 Roboflow 上「目前已標註」的圖片（標註中也能用，會自動切 train/valid）
uv run python src/download_data.py --mode annotated

# 1'. 正式訓練建議：在 Roboflow 網頁按 Generate 產生 dataset version 後，改用 version 匯出
uv run python src/download_data.py --mode version --version 1

# 2. 訓練（預設 100 epochs、batch 8、512x512、早停 patience 15）
uv run python src/train.py

# 3. 推論（單張或整個資料夾）
uv run python src/predict.py --input 香菇照片/pb0207.jpg
uv run python src/predict.py --input 香菇照片/ --output-dir outputs/predictions
```

## SegFormer-B0 實驗

NVlabs 的舊版 SegFormer repository 使用舊的 MMSegmentation/mmcv 相依套件，
本專案不沿用那套環境，改用 Hugging Face Transformers 的 SegFormer-B0 實作。
模型只載入 NVIDIA `nvidia/mit-b0` 的 ImageNet encoder 權重；SegFormer decoder 與
one-channel classifier 皆為全新初始化，不載入 ADE20K head。

### 安裝與執行

目前 checkout 已在 `pyproject.toml` 宣告並在 `uv.lock` 鎖定 `transformers` 與 `pytest`。
下列 `uv add` 僅供較舊 checkout 缺少這些相依套件時的一次性復原使用；新的 checkout
不需要重跑。

```bash
# 舊 checkout 的一次性復原步驟；目前 checkout 不需要重跑
uv add transformers
uv add --dev pytest

# 以與既有 UNet checkpoint 相同的訓練預算訓練 SegFormer-B0
uv run python src/train.py \
  --model segformer_b0 \
  --epochs 20 \
  --batch-size 8 \
  --lr 1e-4 \
  --patience 15 \
  --img-size 512 \
  --num-workers 4 \
  --seed 42

# 比較既有 UNet checkpoint 與 SegFormer-B0
uv run python src/compare.py

# 對新圖片執行 SegFormer 推論
uv run python src/predict.py \
  --model segformer_b0 \
  --input 香菇照片/pb0207.jpg \
  --output-dir outputs/predictions/segformer_b0
```

SegFormer 的預設輸出路徑為 `checkpoints/segformer_b0/` 與
`outputs/segformer_b0/`。既有的 UNet 無參數訓練指令仍使用 `checkpoints/` 與
`outputs/`，不會覆寫到 SegFormer 的路徑。上述 SegFormer 推論範例另外指定
`outputs/predictions/segformer_b0/`，避免覆寫共用的 prediction artifacts；既有推論預設
`outputs/predictions/` 維持不變。

比較結果會寫入 `outputs/comparison/`：

```
outputs/comparison/
├── metrics.json
├── report.md
├── unet/
│   ├── *_mask.png
│   └── *_overlay.jpg
├── segformer_b0/
│   ├── *_mask.png
│   └── *_overlay.jpg
└── panels/             # 每張 validation 圖片的並排比較圖
    └── *.jpg
```

比較報告目前使用 `valid` split 的 20 張圖片，僅代表 validation 結果，並不是獨立的
test set。

推論（`predict.py`）與比較（`compare.py`）流程都會將二元 mask 以 nearest-neighbor
interpolation 還原為原始影像尺寸。

### 比較結果

`src/compare.py` 以 threshold `0.5` 在 `valid` split 上重新推論，逐張計算 Dice、IoU
與 Dice+BCE loss，再取每張圖片的平均值（mean Dice、mean IoU、mean loss）。報告同時
記錄 parameter count、best epoch、checkpoint Dice 與 inference ms/image。

SegFormer 的 training duration 取自 `outputs/segformer_b0/summary.json`；既有 UNet 的
歷史 training duration 為 `not recorded`。此 duration 是 epoch-loop duration，包含 validation
與 checkpoint I/O，但不包含初始化、預訓練權重下載、繪圖與 summary 寫入。SegFormer decoder 與 one-channel classifier
皆為全新初始化，只載入 `nvidia/mit-b0` 的 ImageNet encoder 權重，不載入 ADE20K head。

## 訓練細節

| 項目 | 設定 |
|---|---|
| 模型 | UNet + ResNet34（ImageNet 預訓練）；SegFormer-B0 + `nvidia/mit-b0` ImageNet encoder（binary head 全新初始化） |
| 輸入 | `A.Resize` 強制將影像與 mask resize/warp 為 512×512 方形（aspect ratio 可能改變） |
| Loss | BCE + Dice |
| Optimizer | AdamW（lr 1e-4、weight decay 1e-4）+ CosineAnnealingLR |
| 增強 | 水平/垂直翻轉、90° 旋轉、±15° 仿射、亮度對比 |
| 精度 | AMP 混合精度（CUDA） |
| 選模 | val Dice 最高者存 `checkpoints/best.pt`（UNet）或 `checkpoints/segformer_b0/best.pt`（SegFormer-B0） |

## 注意事項

- `.env` 內的 API key 具備帳號完整權限，建議定期到 Roboflow 後台 regenerate。
- `--mode annotated` 直接取用 Roboflow 渲染的遮罩 PNG；`--mode version` 則由
  `download_data.py` 將 COCO polygon 重新生成遮罩，兩者輸出格式一致（`data/processed/`），
  訓練程式不需改動。
- 訓練會在建立 DataLoader、設定 seed 或建立輸出目錄等副作用前，先驗證 `splits.json` 列出的
  image/mask 檔案；若 mask 缺少、無法讀取或與影像尺寸不一致，會立即失敗。合法的全 0 mask
  允許存在。
- 比較使用相同的嚴格檢查，缺少、無法讀取或與影像尺寸不一致的 validation mask 都會被拒絕。
- 保留 `ultralytics` 相依套件是為了支援既有 YOLO artifacts/experiments；若只使用
  UNet/SegFormer pipeline，則不需要此套件。
