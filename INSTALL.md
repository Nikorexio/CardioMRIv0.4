# Установка окружений CardioMRI v0.3.2

Оба venv созданы и заполнены (состояние на 2026-09-28): `.venv` — torch 2.9.0+cu129, numpy 2.5.3,
scipy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.11.2, interpret-core 0.7.8;
`.venv-cpu` — torch 2.14.0+cpu. Команды ниже — для переустановки на другой машине.

| venv | путь | назначение |
|---|---|---|
| GPU | `.venv` | основной: обучение и инференс на RTX 5070 Ti **и** эталонный CPU-прогон (`--device cpu`) тем же билдом torch |
| CPU | `.venv-cpu` | опциональный: проверка, что пайплайн работает вообще без CUDA |

---

## 0. Коротко: установка по файлам зависимостей

Точные версии пакетов обоих окружений закреплены в `requirements-gpu.txt` и `requirements-cpu.txt`
(сняты с рабочих `.venv` и `.venv-cpu` 2026-10-13):

```bash
.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

```bash
.venv-cpu\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

`requirements-gpu.txt` берёт torch из индекса PyTorch cu129 и закрепляет torch 2.9.0+cu129 (иначе
зависимости nnU-Net подтянут свежий torch без CUDA; см. `configs/constraints_torch.txt`). Ниже — те же шаги
вручную, с пояснениями.

## 1. GPU-окружение (обязательно)

**Шаг 1 — PyTorch с CUDA.** RTX 5070 Ti — это Blackwell (`sm_120`), он поддерживается
только сборками **cu128 и новее**. Ставим cu129:

```bash
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu129 torch
```

Размер: **~3.6 ГБ** (колесо `torch-2.x.x+cu129-cp313-cp313-win_amd64.whl`; на этой машине — 2.9.0).
`torchvision` **не нужен** — пайплайн его не использует.

**Шаг 2 — научный стек** (с PyPI, ~100 МБ суммарно):

```bash
.venv\Scripts\python.exe -m pip install numpy scipy pandas scikit-learn matplotlib pyyaml
```

`scipy` нужен тестам эквивалентности (GPU-EDT сверяется с `scipy.ndimage.distance_transform_edt`)
и постобработке (связные компоненты рубца). `scikit-learn` — классификатор компонент.

**Шаг 2б — EBM** (для сравнения классификаторов компонент рубца; 15.6 МБ):

```bash
.venv\Scripts\python.exe -m pip install interpret-core==0.7.8
```

**Шаг 3 — проверка:**

```bash
.venv\Scripts\python.exe -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

Ожидаемый вывод: `2.9.0+cu129 True NVIDIA GeForce RTX 5070 Ti (12, 0)` (версия может отличаться).

Если `torch.cuda.is_available()` вернёт `False` или появится
`no kernel image is available for execution on the device` — значит,
поставилась не та сборка (проверьте, что в имени пакета есть `+cu129`).

---

## 2. CPU-окружение (опционально)

```bash
.venv-cpu\Scripts\python.exe -m pip install torch numpy scipy pandas scikit-learn matplotlib pyyaml
```

Размер: **~241 МБ** torch + ~100 МБ остальное.

> **Важно для чистоты сравнения.** Итоговое сопоставление CPU ↔ GPU я буду делать
> **не** этим окружением, а основным (`.venv`) с флагом `--device cpu`: один и тот же
> билд PyTorch, один и тот же код, одни и те же ядра — разница тогда объясняется
> устройством, а не сборкой. `.venv-cpu` нужен только как проверка «запускается
> ли пайплайн на машине без CUDA вообще».

---

## 3. Если скачивание рвётся

`pip` не умеет докачивать. При обрыве — просто повторите команду: уже скачанное
лежит в HTTP-кеше pip (`C:\Users\<user>\AppData\Local\pip\cache`) и повторно
по сети не пойдёт, если файл был скачан целиком.

Альтернатива при плохом канале — скачать колесо любым менеджером загрузок
с докачкой и поставить локально:

```bash
.venv\Scripts\python.exe -m pip install "C:\путь\к\torch-2.9.0+cu129-cp313-cp313-win_amd64.whl"
```

Прямая ссылка:
`https://download.pytorch.org/whl/cu129/torch-2.9.0%2Bcu129-cp313-cp313-win_amd64.whl` (подставьте нужную версию)

---

## 4. Что запускать после установки

```bash
.venv\Scripts\python.exe scripts\validate_parity.py
```

(сверка операторов GPU ↔ CPU ↔ scipy), затем прогоны обучения — см. `README.md`.
