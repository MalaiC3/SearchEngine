# SearchEngine — ค้นหารูปภาพสถานที่สำคัญด้วย CLIP + FAISS

Image Search Engine แบบ **ค้นหาด้วยรูปภาพ (Content-Based Image Retrieval)** อัปโหลดรูปหนึ่งรูป แล้วระบบจะหารูปที่เป็น "สถานที่เดียวกัน" จากคลังภาพสถานที่สำคัญของโลก 18 แห่ง

ระบบแปลงรูปภาพเป็นเวกเตอร์ (embedding) ด้วยโมเดล **OpenAI CLIP (ViT-B/32)** เก็บและค้นหาเวกเตอร์ด้วย **FAISS** โดยวัดความคล้ายแบบ cosine similarity และแสดงผลผ่านเว็บที่สร้างด้วย **Streamlit**

---

## สารบัญ

- [ฟีเจอร์](#ฟีเจอร์)
- [หลักการทำงาน](#หลักการทำงาน)
- [Tech Stack](#tech-stack)
- [โครงสร้างโปรเจกต์](#โครงสร้างโปรเจกต์)
- [ชุดข้อมูล](#ชุดข้อมูล)
- [การติดตั้งและใช้งาน](#การติดตั้งและใช้งาน)
- [วิธีใช้งานหน้าเว็บ](#วิธีใช้งานหน้าเว็บ)
- [การสร้าง Index ใหม่](#การสร้าง-index-ใหม่)
- [การประเมินผล (evaluate.py)](#การประเมินผล-evaluatepy)
- [การตั้งค่า](#การตั้งค่า)
- [ข้อควรทราบ](#ข้อควรทราบ)

---

## ฟีเจอร์

- **ค้นหาด้วยรูปภาพ** อัปโหลดรูป `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp` แล้วได้รูปสถานที่เดียวกันจากคลังภาพ
- **ปรับ threshold ได้** เลือกค่าความคล้ายขั้นต่ำ (10%–100%, ค่าเริ่มต้น 80%) เพื่อคุมจำนวนผลลัพธ์
- **แสดงเปอร์เซ็นต์ความคล้าย** ของรูปผลลัพธ์แต่ละรูป เรียงจากคล้ายมากไปน้อย
- **มีรูปตัวอย่าง** 18 รูปบนหน้าเว็บ (สถานที่ละ 1 รูป) ให้ลองดาวน์โหลดไปค้นหา
- **Index สร้างไว้แล้ว** มีไฟล์ embedding และ FAISS index ใน repo เปิดแอปแล้วค้นหาได้ทันที
- **สร้าง Index อัตโนมัติ** ถ้าไม่มีไฟล์ index แอปจะสแกนโฟลเดอร์รูปแล้วสร้างให้เอง
- **รองรับ GPU** ใช้ CUDA อัตโนมัติถ้ามี ถ้าไม่มีจะใช้ CPU
- **สคริปต์ประเมินผล** วัดความแม่นยำของระบบด้วย Mean Precision@K

---

## หลักการทำงาน

```
         ┌──────────── สร้าง Index (ครั้งแรก) ────────────┐
         │                                                 │
data/train/*/*.jpg ──► CLIP ViT-B/32 ──► เวกเตอร์ 512 มิติ ──► L2 normalize ──► FAISS IndexFlatIP
                                                                                   │
         ┌──────────── ค้นหา ───────────────────────────────┐                     │
         │                                                 ▼                     ▼
รูปที่อัปโหลด ──► CLIP ViT-B/32 ──► เวกเตอร์ ──► L2 normalize ──► ค้นหาเทียบทุกรูป ──► กรองตาม threshold ──► แสดงผล
```

1. **Embedding:** CLIP image encoder แปลงรูปแต่ละรูปเป็นเวกเตอร์ 512 มิติที่เก็บความหมายของภาพไว้
2. **Normalize:** ทำ L2 normalization ให้ทุกเวกเตอร์มีความยาวเท่ากับ 1 ผลคูณภายใน (inner product) จึงเท่ากับ **cosine similarity**
3. **Indexing:** เก็บเวกเตอร์ทั้งหมดใน `faiss.IndexFlatIP` ซึ่งค้นหาแบบ exact (brute-force) ได้ผลถูกต้อง 100% และเร็วพอสำหรับคลังขนาดหลักพันรูป
4. **Search:** แปลงรูปที่อัปโหลดเป็นเวกเตอร์ เทียบกับทุกรูปในคลัง แล้วเก็บเฉพาะรูปที่มีความคล้าย ≥ threshold
5. **กรองรูปซ้ำ:** ตัดผลลัพธ์ที่ความคล้าย ≥ 0.9999 ออก (คือรูปเดียวกับที่อัปโหลด)

---

## Tech Stack

| ส่วน | เทคโนโลยี |
|------|-----------|
| ภาษา | Python 3.11 |
| Web UI | Streamlit 1.39 |
| โมเดล | OpenAI CLIP ViT-B/32 (ผ่านแพ็กเกจ `clip-anytorch`) |
| Deep Learning | PyTorch 2.4 + torchvision |
| Vector Search | FAISS (`faiss-cpu`) |
| จัดการรูปภาพ | Pillow (รองรับการหมุนรูปตาม EXIF และไฟล์ที่เสียบางส่วน) |
| คำนวณ | NumPy |
| Dev Environment | GitHub Codespaces / Dev Container |

---

## โครงสร้างโปรเจกต์

```
SearchEngine/
├── app.py                    # เว็บแอป Streamlit (โหลดโมเดล, สร้าง/โหลด index, หน้าค้นหา)
├── evaluate.py               # สคริปต์วัดผล Mean Precision@K
├── requirements.txt          # Python dependencies
├── clip_embeddings.npy       # เวกเตอร์ของรูปทั้งหมด (2,872 × 512, float32)
├── clip_filenames.npy        # path ของรูปแต่ละเวกเตอร์ (relative กับ data/train)
├── clip_image_index.faiss    # FAISS index ที่สร้างไว้แล้ว
├── data/
│   ├── train/                # คลังภาพสำหรับค้นหา แยกโฟลเดอร์ตามสถานที่ (18 คลาส)
│   └── test/                 # รูปตัวอย่างที่แสดงบนหน้าเว็บ (18 รูป)
└── .devcontainer/
    └── devcontainer.json     # ตั้งค่า Codespaces ให้ติดตั้งแพ็กเกจและรันแอปอัตโนมัติ
```

---

## ชุดข้อมูล

คลังภาพใน `data/train/` มีรูปทั้งหมด **2,872 รูป** แบ่งเป็น 18 โฟลเดอร์ ชื่อโฟลเดอร์คือชื่อคลาส (สถานที่)

| # | สถานที่ | # | สถานที่ |
|---|---------|---|---------|
| 1 | Antarctica | 10 | Niagara Falls |
| 2 | Burj Khalifa - UAE | 11 | Pyramids Of Giza - Egypt |
| 3 | Chich-n Itz - Mexico | 12 | Roman Colosseum - Rome |
| 4 | Christ the Reedemer Statue | 13 | Santorini |
| 5 | Eiffel Tower - Paris | 14 | Statue Of Liberty - NYC |
| 6 | Giant-s Causeway | 15 | Stonehenge |
| 7 | Great Wall Of China - China | 16 | Taj Mahal - India |
| 8 | Himalaya - India | 17 | The Blue Grotto - Capri |
| 9 | Machu Pichu | 18 | Venezuela Angel Falls |

`data/test/` มีรูปตัวอย่าง 18 รูป (สถานที่ละ 1 รูป) แสดงบนหน้าเว็บให้ผู้ใช้ทดลองค้นหา

---

## การติดตั้งและใช้งาน

### วิธีที่ 1: GitHub Codespaces (ง่ายที่สุด)

1. เปิด repo บน GitHub แล้วกด **Code → Codespaces → Create codespace on main**
2. Dev Container จะติดตั้งแพ็กเกจจาก `requirements.txt` และรัน `streamlit run app.py` ให้อัตโนมัติ
3. แอปจะเปิดที่พอร์ต **8501** ในแท็บ Preview

### วิธีที่ 2: รันบนเครื่องตัวเอง

ต้องมี Python 3.11 (แนะนำ) และ Git

```bash
# 1. Clone โปรเจกต์
git clone https://github.com/MalaiC3/SearchEngine.git
cd SearchEngine

# 2. สร้าง virtual environment (.venv อยู่ใน .gitignore แล้ว)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. ติดตั้ง dependencies
pip install -r requirements.txt

# 4. รันเว็บแอป
streamlit run app.py
```

เปิด [http://localhost:8501](http://localhost:8501)

> ตอนรันครั้งแรก CLIP จะดาวน์โหลดน้ำหนักโมเดล ViT-B/32 (ประมาณ 340 MB) และเก็บ cache ไว้ที่ `~/.cache/clip`

> ถ้ามี GPU NVIDIA และต้องการใช้ CUDA ให้ติดตั้ง PyTorch เวอร์ชัน CUDA ตาม [pytorch.org](https://pytorch.org/get-started/locally/) ก่อนติดตั้ง `requirements.txt`

---

## วิธีใช้งานหน้าเว็บ

1. รอให้แอปโหลดโมเดลและ index เสร็จ (มีข้อความ `load success` บอกจำนวนรูปในคลัง)
2. ดูรายชื่อสถานที่ 18 แห่งและรูปตัวอย่าง
3. กด **"choose picture you want to find."** เพื่ออัปโหลดรูปสถานที่
4. ปรับ slider **threshold** ตามต้องการ
   - ค่าสูง (เช่น 0.85–0.90) ได้ผลลัพธ์น้อย แต่แม่นยำ
   - ค่าต่ำ (เช่น 0.60–0.70) ได้ผลลัพธ์มาก แต่อาจมีสถานที่อื่นปนมา
5. ระบบแสดงรูปต้นฉบับ และรูปผลลัพธ์ทั้งหมดในตาราง 4 คอลัมน์ พร้อมเปอร์เซ็นต์ความคล้ายและชื่อไฟล์

---

## การสร้าง Index ใหม่

ถ้าเพิ่ม ลบ หรือเปลี่ยนรูปใน `data/train/` ต้องสร้าง index ใหม่:

```bash
# ลบไฟล์ index เดิม
rm clip_embeddings.npy clip_filenames.npy clip_image_index.faiss

# รันแอป ระบบจะสแกนโฟลเดอร์และสร้าง index ใหม่ให้อัตโนมัติ
streamlit run app.py
```

ระหว่างสร้างจะมี progress bar แสดงความคืบหน้า ไฟล์ที่เปิดไม่ได้จะถูกข้ามพร้อมแสดงคำเตือน เมื่อเสร็จระบบจะบันทึกไฟล์ทั้ง 3 ไฟล์ไว้ใช้ครั้งต่อไป

ไฟล์ `clip_filenames.npy` เก็บ path แบบ relative กับโฟลเดอร์รูป (เช่น `Eiffel Tower - Paris/001.jpg`) จึงย้ายโปรเจกต์ไปเครื่องอื่นได้โดยไม่ต้องสร้าง index ใหม่

---

## การประเมินผล (evaluate.py)

`evaluate.py` วัดความแม่นยำของระบบด้วย **Mean Precision@K** (ค่าเริ่มต้น K = 100)

**วิธีคำนวณ**
1. อ่านรูปทั้งหมดใน `data/val/` เป็น query โดยใช้ชื่อโฟลเดอร์แม่เป็นคลาสเฉลย
2. ค้นหา K+1 อันดับแรกของแต่ละ query จาก index
3. นับจำนวนผลลัพธ์ที่คลาสตรงกับเฉลย (ไม่นับรูปที่เป็นไฟล์เดียวกับ query)
4. Precision@K = จำนวนที่ถูก ÷ K แล้วหาค่าเฉลี่ยของทุก query

**วิธีรัน**

```bash
# เตรียมชุดทดสอบให้อยู่ในรูปแบบ data/val/<ชื่อสถานที่>/<รูป>.jpg
# ชื่อโฟลเดอร์ต้องตรงกับชื่อโฟลเดอร์ใน data/train/
python evaluate.py
```

ตัวอย่างผลลัพธ์ที่สคริปต์พิมพ์ออกมา:

```
สรุปผลการประเมิน Clip
จำนวนรูปที่ใช้ทดสอบ: <จำนวน query>
จำนวนอันดับที่พิจารณา:   100
Mean Precision: xx.xx %
```

> **ต้องติดตั้ง `tqdm` เพิ่ม** (มีใน `requirements.txt` แล้ว)

---

## การตั้งค่า

| ค่า | ที่อยู่ | ค่าเริ่มต้น | คำอธิบาย |
|-----|---------|-------------|----------|
| `DATA_DIR` | environment variable (`app.py`) | `data/train` | โฟลเดอร์คลังภาพที่ใช้สร้าง index และแสดงผล |
| `VALID_EXT` | `app.py` | `.jpg .jpeg .png .bmp .webp` | นามสกุลไฟล์ที่รับ |
| `threshold` | slider บนหน้าเว็บ | `0.80` | ความคล้ายขั้นต่ำของผลลัพธ์ |
| `K` | `evaluate.py` | `100` | จำนวนอันดับที่ใช้วัด Precision@K |
| `VAL_PATH` | `evaluate.py` | `data/val` | โฟลเดอร์ชุดทดสอบ |

ตัวอย่างการใช้คลังภาพอื่น:

```bash
# macOS / Linux
DATA_DIR=/path/to/images streamlit run app.py

# Windows PowerShell
$env:DATA_DIR="C:\path\to\images"; streamlit run app.py
```

> ถ้าเปลี่ยน `DATA_DIR` ต้องลบไฟล์ index เดิมก่อน เพราะแอปจะโหลดไฟล์ index ที่มีอยู่โดยไม่ตรวจว่าตรงกับโฟลเดอร์ใหม่หรือไม่

---

## ข้อควรทราบ

- **ไม่มีโฟลเดอร์ `data/val/` ใน repo** ต้องเตรียมเองก่อนรัน `evaluate.py` ส่วน `data/test/` ใช้แทนไม่ได้ เพราะรูปไม่ได้แยกโฟลเดอร์ตามคลาส
- **ใช้หน่วยความจำพอสมควร** โมเดล CLIP + PyTorch ใช้ RAM ประมาณ 1–2 GB ถ้า deploy บนเครื่องสเปกต่ำอาจโหลดช้า
- **ค้นหาเทียบทุกรูป** แอปเรียก `index.search(q, index.ntotal)` เพื่อกรองตาม threshold ใช้ได้ดีกับคลังหลักพันรูป แต่ถ้าคลังโตถึงหลักแสนรูปขึ้นไป ควรเปลี่ยนไปใช้ `range_search` หรือ index แบบ approximate (เช่น `IndexIVFFlat`, `IndexHNSWFlat`)
