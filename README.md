# Pipeline Pra-Deployment: Deteksi Manipulasi Digital Citra e-KTP

Implementasi skrip penelitian skripsi **"Rancang Bangun Sistem Deteksi Manipulasi Digital Citra e-KTP Berbasis Web Menggunakan MobileNetV2 dengan Modul CBAM dan Error Level Analysis"** (Rifki Destrizal Nugraha, 2304034) **khusus untuk fase sebelum *Deployment*** (tidak termasuk aplikasi web Flask & uji *black-box*).

---

## Struktur Proyek

```text
project-skripsi/
├── configs/
│   └── config.yaml                  # Konfigurasi terpusat (path, ELA, ambang kualitas, hiperparameter, skenario robustness)
├── src/
│   ├── utils.py                     # Seed, device, config/JSON/checkpoint helper
│   ├── preprocessing.py             # Quality check ("tidak dapat dinilai"), estimasi kualitas JPEG, OpenCV crop & perspektif, ELA (Pillow+NumPy Q95), degradasi
│   ├── cbam.py                      # Modul CBAM (diadaptasi dari PyTorch resmi Jongchan/attention-module)
│   ├── model.py                     # MobileNetV2 + CBAM (input 6 channel RGB+ELA & opsi ablation: rgb_only, ela_only, dual_stream)
│   ├── datasets.py                  # Dataset CASIA v2 & e-KTP (augmentasi online hanya train + hitung ulang ELA, class weight / oversampling)
│   ├── gradcam.py                   # Grad-CAM (Selvaraju et al.) + overlay + pointing game
│   └── metrics.py                   # Confusion matrix, Accuracy, Precision, Recall, F1, FAR, FRR, threshold validasi (FAR <= 2.0%), ROC-AUC
├── scripts/
│   ├── 01_data_understanding.py     # Inspeksi & dokumentasi CASIA v2 dan e-KTP raw
│   ├── 02_anonymize_and_control.py  # Anonimisasi nama berkas, hapus EXIF, & buat citra asli kontrol (JPEG 75%–95%)
│   ├── 03_prepare_ektp_dataset.py   # Quality check, cropping OpenCV, ELA preview, manifest & 5-fold split per source_id
│   ├── 04_pretrain_casia.py         # Tahap 1 training: Pre-training MobileNetV2+CBAM pada CASIA v2
│   ├── 05_finetune_ektp.py          # Tahap 2 training: Fine-tuning 5-fold CV pada dataset lokal e-KTP
│   ├── 06_evaluate.py               # Evaluasi agregat 5-fold (CM, Acc, Prec, Rec, F1, FAR, FRR, ROC, breakdown varian)
│   ├── 07_robustness_test.py        # Uji ketahanan terhadap kompresi JPEG ulang & perubahan resolusi
│   ├── 08_efficiency_benchmark.py   # Benchmark parameter, FLOPs, memori (RAM/VRAM), & waktu inferensi
│   └── 09_generate_gradcam.py       # Visualisasi panel Grad-CAM (RGB, ELA, Heatmap, Overlay) untuk TP/TN/FP/FN
├── data/                            # Folder lokal dataset (diabaikan git untuk privasi)
├── outputs/                         # Output eksperimen, checkpoint, CSV, JSON, dan grafik
├── requirements.txt
└── .gitignore
```

---

## Instalasi

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Catatan GPU:** Jika menggunakan GPU NVIDIA, pasang `torch` dan `torchvision` sesuai versi CUDA lokal Anda sebelum menjalankan `pip install -r requirements.txt`.

---

## Persiapan Folder Data

Letakkan data secara lokal (folder `data/` tidak di-track git):

1. **CASIA v2** (Tahap 1 Pre-training):
   ```text
   data/casia_v2/
   ├── Au/   # Citra asli
   └── Tp/   # Citra manipulasi
   ```
   *(Folder `Groundtruth` jika ada akan otomatis diabaikan.)*

2. **e-KTP Lokal** (Tahap 2 Fine-tuning & Evaluation):
   ```text
   data/ektp_raw/
   ├── original_named/  # Berkas asli awal (sebelum dianonimisasi)
   ├── original/        # Hasil anonimisasi & bebas EXIF (KTP_001.jpg, ...)
   ├── control/         # Citra asli kontrol (KTP_001_ctrl_q75.jpg, ...)
   └── manipulated/     # Splicing & retouching Photoshop (KTP_001_splice_01_q85.jpg, KTP_001_retouch_01_q90.jpg, ...)
   ```

> **Konvensi nama berkas** `KTP_XXX_<varian>_q<kualitas>.jpg` memungkinkan skrip otomatis mengenali `source_id` (`KTP_XXX`) agar seluruh variasi dari satu identitas e-KTP selalu berada pada *fold* yang sama (tanpa *data leakage*).

---

## Urutan Menjalankan Skrip (CRISP-DM Pra-Deployment)

### 1. Data Understanding
Inspeksi dan dokumentasikan resolusi, rasio aspek, estimasi kualitas JPEG, perangkat (EXIF), kecerahan, dan ketajaman:
```powershell
python scripts/01_data_understanding.py --target both
```
Output: `outputs/data_understanding/*_inspection.csv`, `*_summary.json`, dan `*_distributions.png`.

### 2. Anonimisasi & Citra Asli Kontrol
Hapus metadata EXIF dan anonimisasi nama berkas (mapping disimpan di `data/private_mapping/` yang di-gitignore):
```powershell
python scripts/02_anonymize_and_control.py anonymize `
    --input_dir data/ektp_raw/original_named `
    --output_dir data/ektp_raw/original
```
Buat citra **asli kontrol** dengan kompresi ulang JPEG kualitas yang sama (75%–95%) tanpa diedit:
```powershell
python scripts/02_anonymize_and_control.py make_control `
    --original_dir data/ektp_raw/original `
    --output_dir data/ektp_raw/control
```
*(Setelah itu, lakukan pembuatan variasi `splicing` foto wajah dan `retouching` teks NIK di Adobe Photoshop pada kualitas JPEG 75%–95% dan simpan di `data/ektp_raw/manipulated/`.)*

### 3. Data Preparation (QC, OpenCV Crop, ELA Preview, 5-Fold Split)
```powershell
python scripts/03_prepare_ektp_dataset.py --save_ela_preview
```
- Citra yang gagal ambang resolusi, estimasi kualitas JPEG, atau blur ditandai **`tidak dapat dinilai`**.
- Area kartu dipotong & dikoreksi perspektif menggunakan OpenCV, lalu disimpan sebagai PNG *lossless* agar tidak menambah generasi kompresi JPEG.
- Dataset dibagi menjadi **5 fold berdasarkan `source_id`** (`data/ektp_processed/folds.csv`).

### 4. Tahap 1 Training — Pre-training pada CASIA v2
```powershell
python scripts/04_pretrain_casia.py
```
Untuk konfirmasi skema input (mis. ablation di tahap Modeling):
```powershell
python scripts/04_pretrain_casia.py --input_mode rgb_only --save_dir outputs/pretrain_rgb_only
python scripts/04_pretrain_casia.py --input_mode ela_only --save_dir outputs/pretrain_ela_only
python scripts/04_pretrain_casia.py --input_mode dual_stream --save_dir outputs/pretrain_dual_stream
```

### 5. Tahap 2 Training — Fine-tuning 5-Fold CV pada Dataset Lokal e-KTP
```powershell
python scripts/05_finetune_ektp.py --pretrain_ckpt outputs/pretrain_casia/best_model.pt
```
- Di setiap putaran *fold* `k`: `fold == k` menjadi **data uji**, `fold == (k+1)%5` menjadi **data validasi**, dan 3 fold sisanya menjadi **data latih** (nol kebocoran identitas).
- Augmentasi (kompresi JPEG ulang & perubahan resolusi) hanya diterapkan pada data latih, dan **ELA dihitung ulang setelah augmentasi**.
- *Threshold* keputusan dipilih pada **data validasi** agar **FAR ≤ 2,0%**.

### 6. Evaluasi Kinerja Klasifikasi 5-Fold
```powershell
python scripts/06_evaluate.py
```
Menghasilkan Confusion Matrix, Accuracy, Precision, Recall, F1-score, FAR, FRR (rata-rata ± std serta *pooled* OOF), breakdown per varian (`original`, `control`, `splicing`, `retouching`), kurva ROC, dan kurva FAR–FRR.

### 7. Uji Robustness (Simulasi Kompresi Ulang & Perubahan Resolusi)
```powershell
python scripts/07_robustness_test.py
```
Menguji semua skenario degradasi pada `configs/config.yaml` (JPEG Q90–Q50, resize 75%/50%, serta simulasi aplikasi pesan `max_side` 1600/1280/1024 + kompresi JPEG) dengan menghitung ulang ELA dan memakai *threshold* validasi dari masing-masing fold.

### 8. Pengukuran Efisiensi Komputasi
```powershell
python scripts/08_efficiency_benchmark.py --checkpoint outputs/finetune_ektp/fold_0/best_model.pt
```
Mengukur jumlah parameter, FLOPs/MACs, memori (ukuran bobot, RAM proses, VRAM GPU puncak), dan waktu inferensi per citra (`forward_only`, `preprocessing_ela`, `end_to_end_no_gradcam`, dan `forward_plus_gradcam`).

### 9. Visualisasi Heatmap Grad-CAM
```powershell
python scripts/09_generate_gradcam.py --fold 0
```
Opsional dengan CSV koordinat area edit (`sample_id,x1,y1,x2,y2` dalam koordinat hasil crop) untuk menghitung *pointing game accuracy*:
```powershell
python scripts/09_generate_gradcam.py --fold 0 --bbox_csv data/ektp_processed/edit_bboxes.csv
```

---

## Catatan Konvensi FAR & FRR

- Label kelas: `0` = **Asli**, `1` = **Manipulasi**.
- **FAR (False Acceptance Rate)** = proporsi e-KTP manipulasi yang salah diterima sebagai asli = `FN / (TP + FN)`.
- **FRR (False Rejection Rate)** = proporsi e-KTP asli yang salah ditolak sebagai manipulasi = `FP / (TN + FP)`.
- *Threshold* ditentukan pada data validasi (bukan data uji) agar `FAR_val <= 2,0%`.

## Catatan Privasi

- Jangan pernah mengunggah atau men-commit folder `data/ektp_raw/`, `data/ektp_processed/`, `data/private_mapping/`, maupun `outputs/`.
- Hapus seluruh data e-KTP dan tabel mapping secara permanen setelah dinyatakan lulus sesuai batasan penelitian.
