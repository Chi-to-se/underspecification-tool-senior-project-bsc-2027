# Testing Guide

คู่มือนี้สำหรับ dev และ QA: วิธีรันเทส, เทสแต่ละตัวตรวจอะไร, ทำไมต้องตรวจ และต้องทำอะไรเมื่อเทสแจ้งผล
รายละเอียด test case และ defect ทั้งหมดอยู่ใน [TEST_PLAN.md](TEST_PLAN.md)

---

## 1. Quick start

### 1.1 โค้ดที่ถูกเทส
เทสเขียนไว้สำหรับ **SHAPV5** (`PIPELINE.py`, `UTILS.py`, `Ollama.py`)
- ถ้าไฟล์เหล่านี้อยู่ที่ root ของ repo แล้ว ไม่ต้องตั้งค่าอะไร
- ถ้ายังอยู่ที่อื่น ให้ชี้ด้วย `UNDERSPEC_APP_DIR`:
  ```powershell
  $env:UNDERSPEC_APP_DIR = "C:\path\to\SHAPV5"
  ```
- ถ้าหา `PIPELINE.py` ไม่เจอ pytest จะหยุดและบอกให้ตั้งค่านี้

### 1.2 วิธี A: Docker (แนะนำ ได้ environment เหมือนกันทุกเครื่อง)
```powershell
docker build -t underspec-qa tests          # ครั้งแรกครั้งเดียว (~ 5 นาที)

docker run --rm -e UNDERSPEC_APP_DIR=/app_code `
  -v "${PWD}:/app" -v "C:\path\to\SHAPV5:/app_code:ro" `
  -w /app underspec-qa python -m pytest -m "not system" -v
```
- `:ro` = อ่านอย่างเดียว เทสจะเขียนอะไรลงโฟลเดอร์โค้ดไม่ได้
- รัน system test: เปลี่ยนท้ายคำสั่งเป็น `-m system`
- ถ้าจะให้ LLM-01 ต่อ Ollama ในเครื่อง ให้เพิ่ม `-e OLLAMA_HOST=http://host.docker.internal:11434`
- ข้อจำกัด: ใน container ไม่ใช่ Windows เทส IT-05 จึงถูก skip

### 1.3 วิธี B: Python ในเครื่อง
ต้องเป็น **Python 3.10** (TensorFlow 2.15 ใช้กับ 3.12 ขึ้นไปไม่ได้)
```powershell
winget install --id Python.Python.3.10 --scope user      # ถ้ายังไม่มี (เช็คด้วย py -0)

# สร้าง venv ไว้ที่ path สั้น ๆ นอก repo (เหตุผลอยู่ด้านล่าง)
py -3.10 -m venv $HOME\venvs\underspec
& $HOME\venvs\underspec\Scripts\Activate.ps1
pip install tensorflow==2.15.0 shap==0.49.1 matplotlib==3.10.9 tqdm scikit-image==0.25.2 `
            langchain-ollama==1.1.0 langchain==1.3.13 lime==0.2.0.1 rich==15.0.0 requests pytest

# กลับมาที่โฟลเดอร์ repo แล้วรัน
$env:UNDERSPEC_APP_DIR = "C:\path\to\SHAPV5"
pytest -m "not system" -v
```
**ทำไมไม่สร้าง `.venv` ใน repo:** Windows จำกัดความยาว path ไว้ 260 ตัวอักษร (ถ้า `LongPathsEnabled` ไม่ได้เปิด) path ของ repo ยาวอยู่แล้ว และไฟล์ข้างใน TensorFlow ซ้อนกันลึก pip จึงติดตั้งไม่ได้ ขึ้น `OSError: [Errno 2] No such file or directory` ทางแก้มี 2 ทาง: สร้าง venv ที่ path สั้นแบบข้างบน หรือให้ admin เปิด long paths (`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled = 1`)

**ทางลัด:** หลังติดตั้ง venv แล้ว รันคำสั่งเดียวจาก root ของ repo ได้เลย ไม่ต้อง activate หรือตั้ง `$env:` เอง
```powershell
.\run_tests.ps1               # unit + integration
.\run_tests.ps1 -System       # system test
.\run_tests.ps1 -All          # ทั้งหมด
.\run_tests.ps1 -k ut05       # argument อื่นส่งต่อให้ pytest
```
ค่าเริ่มต้น: venv ที่ `$HOME\venvs\underspec` และโค้ดที่ `$HOME\Downloads\SHAPV5\SHAPV5` ถ้าอยู่ที่อื่น ให้ตั้ง `$env:UNDERSPEC_VENV` / `$env:UNDERSPEC_APP_DIR` ไว้ก่อนรัน

ข้อควรระวัง: option ของ pytest ที่ขึ้นต้นด้วย `-s` หรือ `-a` ตัวเดียว (เช่น `-s`) PowerShell จะตีความเป็น `-System` / `-All` ให้ใช้ชื่อเต็มแทน เช่น `--capture=no`

### 1.4 ควรรันอะไรเมื่อไร

| สถานการณ์ | คำสั่ง | เวลา |
|---|---|---|
| แก้โค้ดทุกครั้ง / ก่อน commit | `pytest -m "not system"` | ~20 วินาที |
| ก่อน merge, ก่อนส่งงาน, ก่อน demo | `pytest -m system` | ~12 นาที (CPU) |
| รันเทสเดียว | `pytest -k ut05 -v` | — |
| ดูว่าทำไม skip / xfail | `pytest -rxXs` | — |

### 1.5 อ่านผล

| ผล | ความหมาย | ต้องทำอะไร |
|---|---|---|
| `PASSED` | ผ่าน | — |
| `XFAIL` | บั๊กที่รู้อยู่แล้ว ยังไม่ได้แก้ | — (ดู defect ID ใน reason) |
| `FAILED ... XPASS(strict)` | **บั๊กนั้นถูกแก้แล้ว** | ลบบรรทัด `@pytest.mark.xfail(...)` ของเทสนั้น แล้วอัปเดต TEST_PLAN ข้อ 8 |
| `SKIPPED` | ไม่มีของที่ต้องใช้ (Windows, model จริง, `gemma4:12b`) | ตรวจดู reason |
| `FAILED` แบบอื่น | **regression หรือบั๊กใหม่** | แก้โค้ด หรือเปิด defect |

---

## 2. โครงสร้างไฟล์

```
pytest.ini                         marker "system"
tests/
  Dockerfile                       environment สำหรับรันเทส
  conftest.py                      ตัวช่วยที่ใช้ร่วมกัน (ข้อ 3)
  unit/test_unit.py                UT-01..UT-11  ทีละฟังก์ชัน ไม่ต้องใช้ model จริง
  integration/test_integration.py  IT-01..IT-05  รัน PIPELINE.py จริงด้วย model จิ๋ว
  system/test_system.py            ST-01..ST-03, LLM-01  ใช้ model จริงผ่าน CLI
  features/*.feature               BDD spec (Given/When/Then) ID ตรงกับเทส
docs/
  TEST_PLAN.md                     test case + defect ทั้งหมด
  TESTING_GUIDE.md                 ไฟล์นี้
```

ทุกเทสมี ID (เช่น `UT-05`) ที่ตรงกันทั้งใน TEST_PLAN, ชื่อฟังก์ชันเทส และ comment ในไฟล์ `.feature` จึงไล่ย้อนกันได้

---

## 3. ตัวช่วยใน `conftest.py`

| ตัวช่วย | ทำอะไร | ทำไม |
|---|---|---|
| `make_model()` | สร้าง Keras model จิ๋ว (input 32x32) แล้ว save เป็น `.h5`; `favor_class` บังคับให้ทาย class นั้น | model จริงใหญ่ (~100 MB) และช้า ตัวจิ๋วรันได้ในไม่กี่วินาที |
| `make_image()` | รูป 4 สีมี noise | ให้ LIME/SHAP แบ่ง super-pixel ได้หลายชิ้น ได้ผลแน่นอนทุกครั้ง |
| `workdir` | ทำงานในโฟลเดอร์ชั่วคราวที่ว่างเปล่า | เทสไม่ปนกัน และไม่ทิ้งไฟล์ใน repo |
| `fake_llm()` | LLM ปลอม ตอบข้อความเดิม | ไม่ต้องรอ Ollama และผลไม่สุ่ม |
| `run_pipeline()` | รัน `PIPELINE.py` จริง โดยลด LIME เหลือ 50 samples และใช้ LLM ปลอม | ทดสอบโค้ดจริงทั้งเส้นได้ในไม่กี่วินาที |
| `read_result()` | อ่าน JSON ผลลัพธ์ | — |

ตั้ง `MPLBACKEND=Agg` ไว้ให้แล้ว เพราะ `plt.show()` ใน `combine_results_to_grid` จะค้างถ้ารันแบบอัตโนมัติ (D-08)

---

## 4. เทสแต่ละตัว: ตรวจอะไร และทำไม

### 4.1 Unit

| ID | ตรวจอะไร | ทำไมสำคัญ | แนวคิด |
|---|---|---|---|
| UT-01..03 | cosine distance ของ mask ที่คำนวณคำตอบด้วยมือไว้แล้ว: เหมือนกัน = 0, ไม่ทับ = 1, ทับครึ่ง = 0.5 | ตัวเลขนี้คือผลวิจัย ถ้าสูตรผิด ผลทั้งหมดผิด | Known-answer |
| UT-04 | สุ่ม 100 คู่: d(a,b) = d(b,a) และ 0 ≤ d ≤ 1 | จับบั๊กที่ไม่มีใครคิดเคสไว้ | Property-based |
| UT-05 | mask ว่างต้องได้ `ValueError` | ล็อกพฤติกรรมเดิมไว้ ถ้าเปลี่ยนจะได้รู้ (ดู D-03) | Negative / boundary |
| UT-06, 07 | `get_lime_mask` แยกบวก/ลบถูก และเก็บแค่ top 5 | mask คือ input ของสูตร distance | Known-answer + boundary |
| UT-08 | `get_shap_mask` เฉลี่ย RGB แล้วเฉลี่ยต่อ super-pixel ถูก | เหมือนกัน สำหรับฝั่ง SHAP | Known-answer |
| UT-09 | `num_class_call` แยก binary (1 output) กับ multi-class | binary ต้องแปลงเป็น 2 column ก่อนส่งให้ LIME/SHAP | Equivalence partitioning |
| UT-10 | ขาด `--models` / `--images` ต้อง exit 2 พร้อม usage | ผู้ใช้ต้องรู้ว่าพิมพ์ผิดตรงไหน | Negative |
| UT-11 | `--method` ทุกค่าที่ CLI รับต้องมีฟังก์ชันจริง | ตอนนี้ `other` → `None` แล้ว crash หลังรันไปนาน (D-10) | Defect-as-test |

ตัวอย่าง UT-03: `[1,1,0,0]·[1,0,1,0] = 1`, ความยาว √2 × √2 = 2 → similarity 0.5 → distance **0.5**

### 4.2 Integration

| ID | ตรวจอะไร | ทำไมสำคัญ | แนวคิด |
|---|---|---|---|
| IT-01 | model เหมือนกัน 2 ตัว → distance ≈ 0 ทั้ง LIME และ SHAP และ JSON มีโครงสร้างถูก | ไม่รู้ว่าคำตอบที่ถูกคือเท่าไร แต่รู้แน่ว่าของเหมือนกันต้องได้ 0 ถ้าไม่ใช่ แปลว่า pipeline ต่อกันผิดหรือมีความสุ่มรั่ว | Metamorphic |
| IT-02 | model input 32 กับ 64 ต้องเทียบกันได้ | ตอนนี้ crash ที่ `np.dot` ตอนท้าย (D-02) | Defect-as-test |
| IT-03 | labels สั้นกว่าจำนวน class ต้องได้ error ที่อ่านแล้วเข้าใจ | ตอนนี้ได้ `IndexError` (D-05) | Defect-as-test |
| IT-04 | LLM ล่ม (`--llm`) แล้ว run ยังจบ, report มี `[LLM Error]` และได้ JSON | Ollama ล่มบ่อย ไม่ควรทำให้งานหลายนาทีหายไป | Fault injection + Spy |
| IT-05 | path แบบ `models\m.h5` บน Windows | ทีมใช้ Windows ตอนนี้ชื่อไฟล์ผิดและ save ไม่ได้ (D-04) | Defect-as-test, compatibility |

### 4.3 System

| ID | ตรวจอะไร | ทำไมสำคัญ | แนวคิด |
|---|---|---|---|
| ST-01 | รัน CLI จริงด้วย xception + resnet และ dog + cat: ได้ report 8 รูป, grid 2 รูป, JSON ถูก, class-level = ค่าเฉลี่ย | เป็นเส้นทางที่ผู้ใช้ใช้จริง | Black-box E2E |
| ST-02 | model เดียว + `--lime`: ไม่ crash, JSON ได้ null, ไม่มีรูปของ SHAP | flag และกรณีขอบทำงานตามที่บอก | Boundary |
| ST-03 | รัน ST-01 ซ้ำแล้วต้องได้ตัวเลขเดิม (±1e-6) | งานวิจัยต้องทำซ้ำได้ | Reproducibility / regression |
| LLM-01 | คำตอบ `gemma4:12b` ต้องมีหัวข้อครบ (ทั้ง mode LIME และ SHAP) | `TEMPERATURE=1` ทำให้คำตอบไม่เหมือนกันทุกครั้ง จึงเช็คแค่โครงสร้าง | Format validation |

system test จะ copy model และรูปไปไว้ในโฟลเดอร์ชั่วคราวก่อนรัน ข้อมูลต้นฉบับจึงไม่ถูกแตะ

---

## 5. แนวคิดที่ใช้

- **Test pyramid:** unit เยอะและเร็ว (รันทุกครั้ง) → integration รองลงมา → system น้อยแต่ช้า (รันก่อนส่งงาน)
- **Risk-based selection:** มีแค่ 20 เคส โดยเลือกจุดที่พังแล้วเสียหายมาก: สูตรที่เป็นผลวิจัย, crash หลังรันนาน, ผลที่ทำซ้ำไม่ได้ ส่วนสีของ overlay หรือ layout ของ grid ไม่ได้เทส เพราะความเสี่ยงต่ำ
- **Test doubles:** ใช้ของปลอมแทนของจริงที่ช้าหรือคุมไม่ได้
  - fake: `fake_llm`
  - stub: `SimpleNamespace` แทน explanation หรือ model
  - spy: ดักดูว่า `plot_and_save_lime_comparison` ได้ข้อความอะไร
- **AAA pattern:** ทุกเทสแบ่งเป็น Arrange (เตรียม) → Act (เรียกโค้ด) → Assert (เช็คผล)
- **Defect-as-test (`xfail(strict=True)`):** บั๊กที่รู้แล้วถูกเขียนเป็นเทสที่บอกว่าพฤติกรรมที่ถูกต้องควรเป็นอย่างไร พอแก้บั๊กแล้ว เทสจะเป็น XPASS และ fail เพื่อเตือนให้ลบ marker ไม่ต้องจำเองว่าบั๊กไหนแก้แล้ว
- **BDD:** ไฟล์ `.feature` เขียนแบบ Given / When / Then ให้คนที่ไม่เขียนโค้ด (อาจารย์, ทีม) อ่านแล้วเข้าใจว่าระบบควรทำอะไร ตอนนี้เป็นเอกสาร spec ยังไม่ได้ผูกกับ `pytest-bdd`

---

## 6. สำหรับ dev: เมื่อแก้โค้ด

1. **แก้บั๊กที่มี xfail อยู่:** รันเทส จะเห็น `XPASS(strict)` ให้ลบ `@pytest.mark.xfail` แล้วอัปเดต TEST_PLAN ข้อ 8
2. **เปลี่ยนชื่อไฟล์หรือฟังก์ชัน** (เช่น `plot_and_save_lime_comparison`, `UNDERSPECDEG_PATH`): เทสจะ fail ให้แก้ชื่อในเทสด้วย
3. **เปลี่ยนรูปแบบ JSON:** แก้ IT-01, ST-01..03
4. **เพิ่ม distance method ใหม่:** เพิ่ม known-answer test แบบ UT-01..03 สำหรับ method นั้น และ UT-11 จะช่วยเช็คว่าทุกค่าที่ CLI รับมีฟังก์ชันจริง
5. **เพิ่มเทสใหม่:** ตั้ง ID ต่อจากเลขเดิม เพิ่มแถวใน TEST_PLAN และใส่ scenario ในไฟล์ `.feature`

## 7. ข้อจำกัดที่รู้อยู่
- LLM-01 ต้องมี `gemma4:12b` ใน Ollama (`ollama pull gemma4:12b`, ~8 GB) ไม่มีจะ skip
- IT-05 รันได้เฉพาะบน Windows
- system test ใช้เวลา ~12 นาทีบน CPU
