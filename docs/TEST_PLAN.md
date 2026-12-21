# Test Plan — Underspecification Analysis Tool (SHAPV5)

| Item | Detail |
|---|---|
| Version under test | SHAPV5 (`PIPELINE.py`, `UTILS.py`, `Ollama.py`) — ยังไม่ได้ push ขึ้น repo (repo ยังเป็น LIMEV9) |
| Test code | `tests/unit/`, `tests/integration/`, `tests/system/` |
| Total | 20 test cases (Unit 11 / Integration 5 / System 3 / LLM 1) |
| Owner | QA |

---

## 1. Objective
1. สูตร **Underspecification Degree (cosine distance)** และการสร้าง mask ของ LIME/SHAP ต้องถูกต้อง เพราะเป็นผลวิจัยหลัก
2. pipeline ต้องไม่ crash กลางทาง เพราะรันครั้งหนึ่งใช้เวลานาน
3. รันซ้ำด้วย input เดิมต้องได้ผลเดิม (reproducible)
4. JSON output ต้องถูกต้องและครบ
5. คำตอบ LLM ต้องมี format ที่ report ใช้ได้

## 2. Scope
**In scope:** cosine distance, LIME mask, SHAP mask, การแยก binary / multi-class, CLI arguments (`--lime`, `--shap`, `--llm`, `--method`), JSON output, การรับมือตอน Ollama ล่ม, การรันจริงผ่าน CLI, format คำตอบ LLM

**Out of scope:**
- ความแม่นยำของ model เอง
- เนื้อหาคำตอบ LLM แบบคำต่อคำ (`TEMPERATURE = 1` ไม่ deterministic)
- Performance / memory: ยังไม่มีเกณฑ์ผ่าน
- สีของ overlay, layout ของ grid, `encode_image`, ค่าเวลาใน JSON: ความเสี่ยงต่ำ

## 3. Test Levels

| Level | ใช้อะไร | รันเมื่อไร | เวลา |
|---|---|---|---|
| Unit | numpy array เล็ก ๆ, fake object | ทุกครั้งที่แก้โค้ด | ไม่กี่วินาที |
| Integration | model จิ๋ว (สร้างในเทส), LLM ปลอม, รัน `PIPELINE.py` จริง | ทุกครั้งที่แก้โค้ด | ประมาณ 20 วินาที |
| System | model จริง (xception, resnet) ผ่าน CLI | ก่อนส่งงาน / ก่อน demo | นาน (หลายนาที) |

## 4. Test Environment
- Python 3.10.11, TensorFlow 2.15.0, lime 0.2.0.1, shap 0.49.1, pytest
- ข้อมูลจริงอยู่ในโฟลเดอร์ SHAPV5 แล้ว: `models/xception.h5`, `models/resnet.h5` (224x224, binary cat/dog), `images/dog.avif`, `images/cat.jpg`, `labels/*.txt`
- System test จะ copy ข้อมูลไปไว้ในโฟลเดอร์ชั่วคราว จึงไม่มีอะไรถูกเขียนลงโฟลเดอร์ SHAPV5
- LLM-01: เปิด Ollama ที่มี `gemma4:12b` (ถ้าไม่มีจะ skip)

## 5. How to Run
วิธีรันแบบละเอียด (Docker / Python ในเครื่อง), คำอธิบายเทสแต่ละตัว และสิ่งที่ dev ต้องทำเมื่อแก้โค้ด อยู่ใน [TESTING_GUIDE.md](TESTING_GUIDE.md)

ชี้ไปที่โฟลเดอร์ที่มี `PIPELINE.py` ด้วย `UNDERSPEC_APP_DIR` (ถ้าไม่ตั้ง จะใช้ root ของ repo ซึ่งใช้ได้หลังจาก dev push SHAPV5 แล้ว)

```powershell
pip install pytest
$env:UNDERSPEC_APP_DIR = "C:\Users\trainee.itdev\Downloads\SHAPV5\SHAPV5"
pytest -m "not system"     # unit + integration (เร็ว)
pytest -m system           # system test (model จริง)
```
อ่านผล:
- `passed` = ผ่าน
- `xfailed` = defect ที่รู้อยู่แล้ว ยังไม่ได้แก้ (ดูข้อ 8) ไม่ถือว่า fail
- `XPASS(strict)` แสดงเป็น **failed** = dev แก้ defect แล้ว ให้ลบ `@pytest.mark.xfail` ของเทสนั้นออก
- `skipped` = ไม่มีข้อมูลจริง / ไม่มี `gemma4:12b` / ไม่ใช่ Windows

## 6. Entry / Exit Criteria
**Entry:** ติดตั้ง dependencies ครบ
**Exit:** ไม่มี `failed`; defect ที่ยัง `xfailed` อยู่ต้องมีคนรับไปแก้ หรือทีมตกลงว่ายอมรับได้

## 7. Test Cases
P = Priority (H = High, M = Medium)

### 7.1 Unit — `tests/unit/test_unit.py`

| ID | Function | Scenario | Input | Expected | P | Defect |
|---|---|---|---|---|---|---|
| UT-01 | `compute_cosine_distance` | mask เหมือนกัน | `[1,1,0,0]` vs `[1,1,0,0]` | ≈ 0 | H | |
| UT-02 | `compute_cosine_distance` | ไม่ทับกันเลย | `[1,0,0,0]` vs `[0,1,0,0]` | 1 | H | |
| UT-03 | `compute_cosine_distance` | ทับกันครึ่งหนึ่ง | `[1,1,0,0]` vs `[1,0,1,0]` | 0.5 | H | |
| UT-04 | `compute_cosine_distance` | symmetry + range | สุ่ม 100 คู่ (8x8) | d(a,b) = d(b,a) และ 0 ≤ d ≤ 1 | H | |
| UT-05 | `compute_cosine_distance` | mask ว่าง | all-False vs `[1,0,0,0]` | `ValueError` | H | D-03 |
| UT-06 | `get_lime_mask` | แยก pos / neg | weights `{0:.5, 1:-.3, 2:.2, 3:-.1}`, segments `[[0,1],[2,3]]` | pos `[[T,F],[T,F]]`, neg `[[F,T],[F,T]]` | H | |
| UT-07 | `get_lime_mask` | เก็บแค่ top 5 | 10 บวก + 10 ลบ | pos = 5 ตัวที่ weight สูงสุด, neg = 5 ตัวที่ติดลบที่สุด, ไม่ทับกัน | H | |
| UT-08 | `get_shap_mask` | เฉลี่ย RGB แล้วเฉลี่ยต่อ super-pixel | segment บน: pixel เฉลี่ย 1.0 กับ -0.2; segment ล่าง: -0.5 กับ 0.1 | segment บน = positive, segment ล่าง = negative | H | |
| UT-09 | `num_class_call` | binary / multi-class | output shape `(None,1)`, `(None,10)` | `(1, True)`, `(10, False)` | H | |
| UT-10 | `parse_arg` | ขาด argument ที่บังคับ | ไม่มี `--models` / `--images` / ไม่มีเลย | exit code 2 + แสดง usage | M | |
| UT-11 | `parse_arg` + `DISTANCE_METHOD_DICT` | `--method other` | `--method other` | ต้องปฏิเสธตั้งแต่ CLI หรือมีฟังก์ชันรองรับจริง | H | D-10 |

### 7.2 Integration — `tests/integration/test_integration.py`
ทุกเคสรัน `PIPELINE.py` จริงด้วย model จิ๋ว (input 32x32), `NUM_SAMPLES = 50` และ LLM ปลอม

| ID | Scenario | Steps | Expected | P | Defect |
|---|---|---|---|---|---|
| IT-01 | Model เหมือนกัน 2 ตัว (LIME + SHAP) | copy model เป็น a, b แล้วรันโดยไม่ใส่ flag | JSON มี `lime` กับ `shap`, คู่ a-b, distance ทั้ง instance-level และ class-level ≈ 0 | H | |
| IT-02 | Model ขนาด input ต่างกัน | 32x32 vs 64x64, `--lime` | เทียบกันได้ ได้ distance | M | D-02 |
| IT-03 | Labels file สั้นกว่าจำนวน class | model 3 class, labels 2 บรรทัด | error ที่บอกว่า labels ไม่พอ | M | D-05 |
| IT-04 | Ollama ล่ม | `--lime --llm`, LLM raise `ConnectionError` | run ไม่ crash, report มี `[LLM Error]`, ได้ไฟล์ JSON | H | |
| IT-05 | Path แบบ Windows (เฉพาะ Windows) | `--models models\m.h5` | report ชื่อ `result_LIME_m_img.png` | H | D-04 |

### 7.3 System — `tests/system/test_system.py`

| ID | Scenario | Command | Expected | P |
|---|---|---|---|---|
| ST-01 | Happy path LIME + SHAP | `python PIPELINE.py --models models/xception.h5 models/resnet.h5 --images images/dog.avif images/cat.jpg --labels labels/xception_labels.txt labels/resnet_labels.txt` | exit 0; report 8 รูป (`result_{LIME,SHAP}_{model}_{image}.png`); `combined_lime_results.png`, `combined_shap_results.png`; JSON มีคู่ xception-resnet, ค่าอยู่ใน 0–1, class-level = ค่าเฉลี่ย instance-level | H |
| ST-02 | Model เดียว + `--lime` | `--models models/xception.h5 --images images/cat.jpg --lime` | exit 0, แจ้ง "must be from 2 models", JSON `lime` = `shap` = null, มีแค่ report ของ LIME | M |
| ST-03 | Reproducibility | รันคำสั่ง ST-01 ซ้ำ | distance ทุกภาพทุกวิธีเท่าเดิม (±1e-6) | H |

### 7.4 LLM — `tests/system/test_system.py`

| ID | Scenario | Steps | Expected | P |
|---|---|---|---|---|
| LLM-01 | Format คำตอบ | ส่ง report ของ LIME และ SHAP จาก ST-01 ไป `gemma4:12b` อย่างละ 2 ครั้ง | ทุกครั้งมี `Model Name:`, `Positive Feature Set`, `Negative Feature Set` | H |

## 8. Known Defects

| ID | Severity | Finding | Location | Test |
|---|---|---|---|---|
| D-01 | High | Repo ยังเป็น LIMEV9 แต่ README อธิบาย SHAPV5; README ของ SHAPV5 ยังไม่มี `--llm`, `--method` และไม่ได้บอกว่า LLM ปิดเป็นค่าเริ่มต้น | `README.md` | Doc review |
| D-02 | Medium | Model ที่ input size ต่างกัน → mask คนละขนาด → crash ที่ `np.dot` ตอนท้าย (model ของทีมเป็น 224 ทั้งหมด จึงยังไม่เจอ) | `UTILS.compute_cosine_distance` | IT-02 |
| D-03 | High | LIME/SHAP ไม่เจอ positive feature → `ValueError` ทำให้ทั้ง run ล้ม | `UTILS.compute_cosine_distance` | UT-05 |
| D-04 | High | แยกชื่อด้วย `split("/")` → path แบบ Windows ได้ชื่อผิดและ save report ไม่ได้ ยืนยันบน Windows 11 แล้ว: `FileNotFoundError: 'results\run_...\result_LIME_models\m_images\img.png'` | `PIPELINE.py` | IT-05 |
| D-05 | Medium | Labels file สั้นกว่าจำนวน class → `IndexError` | `PIPELINE.py` | IT-03 |
| D-07 | Medium | README บอกเฉลี่ยเฉพาะภาพที่ทั้งสอง model ทายถูก แต่โค้ดเฉลี่ยทุกภาพ ต้องถามอาจารย์ว่าตั้งใจแบบไหน | `PIPELINE.py` | Doc review |
| D-08 | Low | `plt.show()` ค้างตอนรันอัตโนมัติ (เทสแก้โดยตั้ง `MPLBACKEND=Agg`) | `UTILS.combine_results_to_grid` | — |
| D-10 | High | `--method other` ผ่าน argparse แต่ map ไปที่ `None` → รัน LIME/SHAP จนเสร็จแล้ว crash ด้วย `TypeError` | `UTILS.DISTANCE_METHOD_DICT` | UT-11 |
| D-11 | Medium | ไม่ห้ามเทียบ model ที่ทำงานคนละแบบ (เช่น xception 2 class กับ dense_imgnette 10 class) → ได้ตัวเลขที่ไม่มีความหมาย | `PIPELINE.py` | Doc review |
| D-12 | Low | `instance_level_time` วัดรวมเวลา print ลงจอด้วย | `PIPELINE.py` | — |

## 9. Deliverables
- Test plan (ไฟล์นี้)
- BDD spec: `tests/features/*.feature`
- Test code: `tests/unit/`, `tests/integration/`, `tests/system/`, `tests/conftest.py`, `pytest.ini`
- Defect report + Test summary report (หลังรันรอบแรก)
