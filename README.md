# NeuroPain AI

**Real vaqtli yuz biomexanikasi, og‘riq/nevrologik skrining va shaxsiy 1:1 3D Digital Twin platformasi**

NeuroPain AI — oddiy veb-kamera orqali inson yuzining `478` ta 3D nuqtasi, `52` ta ARKit blendshape mimikasi, qo‘shimcha yonoq/jag‘/lab harakatlari, yurak urish tezligi (rPPG), teri rangi (CIELAB), og‘riq intensivligi (PSPI) va yuz asimmetriyasini **to‘liq lokal (offline-first)** rejimda tahlil qiluvchi hamda foydalanuvchining real harakatlarini 1:1 takrorlovchi 3D avatar yaratuvchi gibrid tizimdir.

> **Maxfiylik (Privacy-First):** Hech qanday kamera kadri, yuz tasviri yoki shaxsiy avatar profili tashqi serverga yuborilmaydi. Barcha hisob-kitoblar kompyuterning o‘zida (C++20 backend + brauzer WebGL/WASM) bajariladi; avatar profillari faqat lokal `IndexedDB` da, tekshiruv tarixi esa lokal `SQLite` da saqlanadi.

---

## Hozir nima vazifalarni bajaradi?

### 1. Real vaqtli 1:1 3D Avatar (ARKit-52 + 9 ta Extra Morph)
- **Rigged ARKit-52 3D bosh modeli (`facecap.glb`):** Ko‘zlar, yuqori/pastki tishlar, til, og‘iz bo‘shlig‘i, qoshlar va soch bilan to‘liq bosh modeli (`frontend/public/models/facecap.glb` — kerak bo‘lsa boshqa ARKit-52 GLB bilan almashtirish mumkin).
- **Yagona koordinata va ko‘zgu tizimi (`coords.ts`):** Kamera tasviri, MediaPipe nuqtalari, bosh burilishi (yaw/pitch/roll), ko‘z nigohi, tish/jag‘ harakati va tekstura proyeksiyasi yagona chap/o‘ng qoida (`MIRROR_PREVIEW`) bo‘yicha ishlaydi (`L/R tekshiruv` o‘z-o‘zini sinash tugmasi bor).
- **Landmark-fitted Blendshape Solver (`solver.ts`):** MediaPipe blendshape og‘irliklarini real 3D yuz nuqtalariga moslab, har kadrda `<= 1.5 ms` byudjet ichida aniqlashtiradi (`OneEuroFilter` bilan silliqlangan).
- **9 ta qo‘shimcha mimika kanali (`extraMorphs.ts`):** `cheekPuffLeft/Right` (chap/o‘ng yonoq shishirish), `cheekSuckLeft/Right` (yonoqlarni ichga tortish), `lipRollInUpper/Lower` (labni ichga o‘rash), `nasolabialDeepen`, `chinRaiseDimple`, `jawClench`.
- **Ko‘zlar, tishlar va til:** Iris nuqtalaridan (`468–477`) nigoh kuzatuvi, yorug‘likka mos qorachiq kengayishi, qovoq o‘rash cheklovi (`0.00 mm` kesishish — ko‘zlar qovoqdan teshib chiqmaydi), yopiq/o‘ralgan lab ortida tishlarni yashirish, jag‘ bilan harakatlanuvchi pastki tishlar va til, hamda tracking yo‘qolganda tabiiy auto-blink va nafas harakati.
- **Avtomatik shaxsiy avatar quruvchi (`autoBuilder.ts`):** Foydalanuvchi roziligi bilan fonda sekin-asta turli burchakdagi kadrlarni yig‘ib, Web Worker orqali shaxsiy bosh shakli (`shapeFit.ts`, `silhouetteIoU.ts`), Linear RGB ko‘p burchakli teri atlasi (`bakeWorker.ts`, `textureBake.ts`) va visual-hull soch (`hair.ts`) yaratadi. Agar shaxsiy model sifati me’yordan past bo‘lsa, **Safety Net** avtomatik ravishda umumiy ARKit bosh modelida qoldiradi.

### 2. Klinik-tahliliy skanerlash va biometrika
- **PainMeter (Og‘riq intensivligi — PSPI):**
  $$\text{PSPI} = AU4 + \max(AU6, AU7) + \max(AU9, AU10) + AU43$$
- **NeuroScan (Yuz asimmetriyasi va parez skriningi):** Ko‘p bosqichli yo‘naltirilgan protokollar (*Tinch holat*, *Keng tabassum*, *Qosh ko‘tarish*, *Ko‘zni qisish*, *Jag‘/bo‘yin*, *Qo‘l tremori — 7-bosqich*, *Oyoq* va h.k.), ko‘zga xalaqit bermaydigan pastki ko‘rsatma paneli va jonli tekshiruv chiplari (`yorug‘lik / yuz markazda / masofa / harakatsiz`).
- **Halol ma’lumotlar (Data Honesty):** POS rPPG puls (`BPM`) va yosh bahosi (`genderage.onnx`) faqat barqaror yorug‘lik va tinch frontal yuzda ko‘rsatiladi; past signal yoki bosh harakatida soxta qiymat o‘rniga halol **`—`** ko‘rsatiladi.
- **Teri tahlili (CIELAB D65):** Yonoq va peshona zonalaridan qosh/ko‘zoynak/yaltiroq nuqtalarni chetlab o‘tgan holda real teri rangini o‘lchaydi.
- **Kamera barqarorligi (V4L2):** Statik, kesilmagan va zoom/pan qilinmagan to‘liq kadrli jonli ko‘rish (`object-contain`), statik chiziqli doira yo‘riqnomasi, startda V4L2 PTZ nazoratlarini default holatga qaytarish, `exposure_dynamic_framerate=0`, past yorug‘likda gisterezisli Gamma 1.35 + 4×4 CLAHE yoritish, va POSIX Shared Memory (`/dev/shm/neuropain_cam_frame`).
- **Ko‘p tilli interfeys va eksport:** O‘zbek (`UZ`), Rus (`RU`), Ingliz (`EN`); Qorong‘i/Yorug‘ mavzu; 3D model surati bilan **PDF** va **CSV** hisobot eksporti; avatar profilini JSON eksport qilish va o‘chirish.

---

## Arxitektura (Qaysi joyi qanday ishlaydi?)

```mermaid
flowchart LR
    CAM["/dev/video0 (V4L2 YUYV/MJPG)"] --> CN["C++20 camera_node\n(SHM + Gamma/CLAHE + PTZ reset)"]
    CN -->|/ws/v4l2-preview| FE["Next.js 14 Frontend (:3000)\nCameraScanner + MediaPipe WASM"]
    CN -->|/camera/image_raw| VC["vision_c_core_node\n(FaceBoxes + 3DDFA-V2 + 6DRepNet)"]
    CN -->|/camera/image_raw| DA["depth_ai_node\n(Depth Anything V2 Small)"]
    CN -->|/camera/image_raw| BT["biometrics_telemetry_node\n(POS rPPG + CIELAB + PSPI + GenderAge)"]
    FE <-->|WebSocket /ws & REST :8000| WB["web_bridge_node + history_db_node (SQLite)"]
    VC --> WB
    DA --> WB
    BT --> WB
    FE --> THREE["Three.js / R3F 3D Viewer\nARKit-52 + Solver + ExtraMorphs + Hair"]
    FE --> IDB["Local IndexedDB\n(Shaxsiy Avatar Profillari)"]
```

| Qism | Papka / Asosiy fayllar | Vazifasi |
|---|---|---|
| **C++20 Native ROS 2 Engine (`:8000`)** | `backend_cpp/src/*.cpp`, `backend_cpp/include/*.hpp`, `backend_cpp/core/neuropain_core.c` | Python GIL siz 6 ta mustaqil node: `camera_node`, `vision_c_core_node`, `depth_ai_node`, `biometrics_telemetry_node`, `history_db_node`, `web_bridge_node`. ONNX Runtime C++ (`dlopen`), OpenMP, FFTW3, libturbojpeg, SQLite3 bilan ishlaydi. |
| **Frontend UI va Kamera (`:3000`)** | `frontend/app/page.tsx`, `frontend/components/CameraScanner.tsx`, `frontend/lib/p0TelemetryClient.ts`, `frontend/lib/cameraRoi.ts` | Statik to‘liq kadrli kamera ko‘rish oynasi, MediaPipe `FaceLandmarker` (30 Hz gacha, 480px), faqat 7-bosqichda yuklanadigan `HandLandmarker`, yo‘naltirilgan skanerlash va telemetriya ulanishi. |
| **3D Avatar & Shaders** | `frontend/components/Face3DViewer.tsx`, `frontend/components/NeuroHeadTwinScene.tsx`, `frontend/lib/face3d/arkitHeadModule.ts` | `facecap.glb` yuklash, `Float32` normallar, PBR teri shaderi, ko‘z/tish/til/og‘iz animatsiyasi, `Teri / To'r / Konturlar / Z-depth / Tiklash` va avto-sifat (`Q3_ULTRA → Q0_LOW`). |
| **Shaxsiy Avatar & 1:1 Mimika** | `frontend/lib/avatar/{coords,solver,extraMorphs,eyeSockets,shapeFit,silhouetteIoU,textureBake,bakeWorker,hair,autoBuilder,profileStore,avatarDebug}.ts` | Koordinata yagonaligi, `<=1.5 ms` solver, 9 ta extra morph, ko‘z qovoq o‘rash (`0.00 mm`), Web Worker UV atlas pishirish, visual-hull soch, IndexedDB saqlash va debug panellari. |
| **Yagona sxemalar** | `shared/metric_schema.json`, `shared/face_regions.json`, `shared/generate_region_headers.py` | C++ va TypeScript o‘rtasida 12 ta yuz zonasi hamda metrika JSON shartnomasini 1:1 bir xil ushlab turadi. |
| **Legacy / Python yordamchi** | `backend/*.py`, `ros2_nodes/*.py`, `neuropain_c_core/` | Asl Python FastAPI/Py-Feat va model yuklash yordamchi modullari (asosiy ishga tushirishda C++20 `neuropain_engine` ishlatiladi). |

---

## Ishlatilgan kutubxonalar va texnologiyalar

### Frontend (`frontend/package.json`)
- **Framework & UI:** `next@14.2.18`, `react@18.3.1`, `tailwindcss@3.4.15`, `lucide-react@0.460.0`, `typescript@5.6.3`
- **3D Rendering:** `three@0.169.0`, `@react-three/fiber@8.17.10`, `@react-three/drei@9.117.3` (GLTFLoader, MeshoptDecoder, DRACOLoader, KTX2Loader, RoomEnvironment)
- **Brauzer AI/CV:** `@mediapipe/tasks-vision@0.10.18` (FaceLandmarker, HandLandmarker, ImageSegmenter), `@vladmandic/face-api@^1.7.15` (lokal yuz deskriptori / yosh fallback)
- **Eksport:** `jspdf@^2.5.2`, `html2canvas@^1.4.1`

### C++20 Backend (`backend_cpp/Makefile`)
- **Kompilyator va parallelizm:** `g++` (C++20), `gcc` (C11), **OpenMP** (`-fopenmp`), ixtiyoriy CUDA (`nvcc` bo‘lsa)
- **Tizim kutubxonalari:** `libsqlite3`, `libturbojpeg`, `libpng16`, `libfftw3f`, `libcurl`, `openssl`, `zlib`, Linux **V4L2** (`<linux/videodev2.h>`), POSIX Shared Memory (`-lrt`)
- **AI Inference:** **ONNX Runtime C++** (`libonnxruntime.so`, dinamik `dlopen` orqali yuklanadi — `CPUExecutionProvider` yoki `CUDAExecutionProvider`)
- **Testlar:** GoogleTest (`gtest` / `gtest_main`) va Node.js built-in test runner (`node --test`)

### AI Modellari
- **Frontend ichida tayyor (`frontend/public/models/` va `wasm/`):** `facecap.glb` (326 KB), `face_landmarker.task` (3.6 MB), `hand_landmarker.task` (7.5 MB), `selfie_multiclass_256x256.tflite` (16 MB), `age_gender_model.bin` (420 KB), MediaPipe WASM.
- **Backend ONNX modellari (`scripts/download_models.py` orqali yuklanadi):**
  - `deepghs/insightface` → `buffalo_l/genderage.onnx`
  - `onnx-community/depth-anything-v2-small` → `onnx/model_quantized.onnx`
  - `Stable-Human/3ddfa_v2` → `FaceBoxesProd.onnx`, `mb1_120x120.onnx`
  - `AxVxRxA/headpose-6drepnet` → `pose_estimator.onnx`

---

## O‘rnatish (Install) va Ishga Tushirish (Run)

> **Tizim talablari:** Linux (Ubuntu/Debian/Arch va boshqalar — V4L2 kamera uchun), Node.js `>= 20`, Python `>= 3.10`, `g++` (C++20), veb-kamera (`/dev/video0`).

### 1. Repozitoriyni klonlash

```bash
git clone git@github.com:mominxoja515/neuropain.git
cd neuropain
```

### 2. Linux tizim kutubxonalarini o‘rnatish

**Ubuntu / Debian:**
```bash
sudo apt update && sudo apt install -y \
  build-essential pkg-config git python3 python3-venv \
  libsqlite3-dev libturbojpeg0-dev libpng-dev libfftw3-dev \
  libcurl4-openssl-dev libssl-dev zlib1g-dev libgtest-dev
```

**Arch Linux / Manjaro:**
```bash
sudo pacman -S --needed \
  base-devel pkgconf git python \
  sqlite libjpeg-turbo libpng fftw curl openssl zlib gtest
```

### 3. ONNX Runtime va 5 ta ONNX modelni yuklab olish

C++20 engine `libonnxruntime.so` ni tizimdan yoki avtomatik ravishda `backend/venv/lib` ichidan topadi:

```bash
python3 -m venv backend/venv
backend/venv/bin/pip install --upgrade pip
backend/venv/bin/pip install onnxruntime huggingface-hub
backend/venv/bin/python scripts/download_models.py
```

*(Ixtiyoriy: agar eski Python FastAPI backendini ham sinamoqchi bo‘lsangiz, `backend/requirements.txt` ni o‘rnatishingiz mumkin, lekin asosiy C++20 tizim uchun yuqoridagi 2 ta paket yetarli.)*

### 4. C++20 Engine ni kompilyatsiya qilish

```bash
make -C backend_cpp -j$(nproc)
```

Muvaffaqiyatli yig‘ilganda `backend_cpp/build/neuropain_engine` yaratiladi.

### 5. Frontend paketlarini o‘rnatish va build qilish

```bash
cd frontend
npm install
npm run build
cd ..
```

### 6. Loyihani ishga tushirish

**Tavsiya etilgan (Production — eng yuqori FPS):**
```bash
./start.sh
```

**Development rejimida (kod o‘zgartirish uchun):**
```bash
./start.sh --dev
```

**Alohida qo‘lda ishga tushirish (2 ta terminalda):**
```bash
# 1-terminal — C++20 backend (:8000)
./backend_cpp/build/neuropain_engine --host 0.0.0.0 --port 8000

# 2-terminal — Next.js frontend (:3000)
cd frontend && npm run start
```

Brauzerda (Chrome / Brave) oching: **`http://localhost:3000`**
Backend health tekshiruvi: **`http://localhost:8000/api/health`**

---

## Testlarni ishga tushirish

```bash
# C++20 GoogleTest (9 ta test: SHM, PSPI, CIELAB, Data Honesty, Low-Light CLAHE/Gamma)
make -C backend_cpp test

# Frontend TypeScript va Node unit testlar (15 ta test: coords L/R, Part A/B avatar, solver, ROI)
cd frontend
npx tsc --noEmit
npm test
```

---

## Foydali tugmalar va mayda detallar

| Tugma / Element | Vazifasi |
|---|---|
| **`D`** | Jonli **Performance Profiler overlay** (FPS, Camera, MediaPipe Face/Hand, WS Decode, Three.js draw calls/triangles, Quality Tier). |
| **`V`** | 3D ko‘rish rejimlarini almashtirish: `Final → Albedo → Normals → UV Check → Depth → Eye Heat → Silhouette`. |
| **`B`** yoki **`A`** | **Avatar Debug & Bisect** paneli (shape/atlas/hair/extraShaders/eye qatlamlarini alohida yoqib-o‘chirish, D4 ko‘z-Z probe, solver xatosi `Raw → Solved mm`, `[approx]` yonoq kanallari). |
| **`L/R tekshiruv`** | 10 soniyalik avtomatik chap/o‘ng ko‘zgu sinovi (ko‘z yumish, bosh burish, bir tomonlama tabassum). |
| **`Teri / To'r / Konturlar / Z-depth / Tiklash`** | 3D bosh ko‘rinishi, sim to‘r, kontur, chuqurlik va kamerani tiklash boshqaruvlari. |
| **`Avatarni aniqlashtirish` / `Eksport` / `O‘chirish`** | Shaxsiy avatarni qo‘lda kalibrlash, JSON faylga saqlash yoki lokal `IndexedDB` dan butunlay o‘chirish. |

### Avtomatik sifat boshqaruvi (Quality Scaling)
Oddiy noutbuk GPU (masalan Intel i7 + NVIDIA MX130) da FPS `24` dan 2 soniya pastga tushsa, tizim avtomatik ravishda `Q3_ULTRA → Q2_HIGH → Q1_MED → Q0_LOW` bosqichlariga tushib FPS ni saqlaydi (`>40 FPS` 5 soniya ushlab turilsa qayta ko‘tariladi).

### Ko‘p uchraydigan muammolar va yechimlar
- **Kamera ochilmasa (`/dev/video0` permission denied):** Foydalanuvchini `video` guruhiga qo‘shing (`sudo usermod -aG video $USER`) va qayta kiring; kamera boshqa dasturda ochiq emasligini tekshiring.
- **`libonnxruntime.so not found` ogohlantirishi:** `backend/venv/bin/pip install onnxruntime` bajarilganiga va `./start.sh` loyiha ildiz papkasidan ishga tushirilganiga ishonch hosil qiling.
- **Faqat brauzer kamerasi bilan sinash:** C++20 backend ishlamasa ham frontend `http://localhost:3000` brauzer `getUserMedia` fallback rejimida ishlaydi (lekin V4L2 raw/SHM va C++ Depth/3DDFA o‘chiq bo‘ladi).
- **Port `3000` yoki `8000` band bo‘lsa:** `./start.sh --backend-port 8001 --frontend-port 3001` orqali boshqa port bering.

---

## Loyiha tuzilmasi

```text
neuropain-ai/
├── start.sh                      # Bir buyruqli ishga tushirgich (C++20 + Next.js)
├── README.md                     # Ushbu hujjat
├── .gitignore                    # Katta keshlar, venv, node_modules, lokal DB va .env ni yashiradi
├── scripts/
│   └── download_models.py        # 5 ta ONNX modelni backend/models_cache/ ga yuklab oladi
├── shared/
│   ├── face_regions.json         # 12 ta anatomik yuz zonasi (C++ & TS yagona manba)
│   ├── metric_schema.json        # Metrika envelope JSON sxemasi
│   └── generate_region_headers.py
├── backend_cpp/                  # Asosiy C++20 6-node ROS 2 engine (:8000)
│   ├── Makefile
│   ├── assets/bfm_compact.bin
│   ├── core/                     # C99/OpenMP + ixtiyoriy CUDA yadro
│   ├── include/                  # Node headerlari
│   ├── src/                      # camera, vision_c_core, depth_ai, biometrics, history_db, web_bridge
│   └── tests/                    # GoogleTest unit testlar (9 ta)
├── frontend/                     # Next.js 14 + React + Three.js + MediaPipe (:3000)
│   ├── app/                      # Asosiy sahifa va /mobile-cam
│   ├── components/               # CameraScanner, Face3DViewer, NeuroHeadTwinScene, Avatar*
│   ├── lib/                      # avatar/*, face3d/*, cameraRoi, p0TelemetryClient, perfProfiler
│   ├── public/                   # facecap.glb, MediaPipe tasks & WASM, draco, basis
│   └── tests/                    # Node unit testlar (15 ta)
└── backend/                      # Legacy Python yordamchi skriptlar va requirements.txt
```
