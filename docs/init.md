# холодный старт

## Вариант 1. Самый простой и надёжный (рекомендую)

Используем **Miniconda** как «контейнер» для Python, а ML‑пакеты ставим через `pip` (именно так у тебя всё заработало).

### Шаг 1. Установи Miniconda на Windows
1. Скачай установщик для Windows с официального сайта: `conda.io/miniconda`.
2. Выбери версию **Miniconda3-latest-Windows-x86_64.exe** (для обычных ПК).
3. Запусти установщик:
   * Прими лицензию.
   * Выбери **«Just Me»** (не «All Users») — не нужны права админа.
   * Путь установки: без пробелов и спецсимволов (например, `C:\Users\taras\miniconda3`).
   * **Важно:** сними галочку **«Add Miniconda3 to my PATH…»**.
4. Дождись завершения.

### Шаг 2. Создай и активируй окружение
Открой PowerShell и выполни:

```powershell
# Создаём чистое окружение на Python 3.11
C:\Users\taras\miniconda3\Scripts\activate.bat
conda create -n ml-win-pure python=3.11 --yes

# Активируем его
conda activate ml-win-pure
```

> Путь `C:\Users\taras\miniconda3\Scripts\activate.bat` может отличаться — подставь свой.

### Шаг 3. Обнови `pip` и поставь ML‑стек
```powershell
python -m pip install --upgrade pip
pip install torch transformers sentence-transformers faiss-cpu scikit-learn ipykernel
```

Это поставит всё, что нужно: `torch` (с правильными DLL), `sentence-transformers`, `faiss`, `scikit-learn` и `ipykernel` для Jupyter.

### Шаг 4. Проверь, что всё работает
```powershell
python -c "import torch, sentence_transformers, sklearn, faiss; print('OK'); print('torch:', torch.__version__)"
```
Если видишь `OK` и версию `torch` — отлично.

### Шаг 5. Подключи окружение к Jupyter
```powershell
python -m ipykernel install --user --name=ml-win-pure --display-name="Python (ML Pure)"
```
Теперь в Jupyter появится ядро **Python (ML Pure)**.

---

## Вариант 2. Если хочешь без Miniconda (чистый Python + venv)

Подходит, если не хочешь ставить conda вообще.

1. **Установи Python 3.11** с python.org (выбери «Add Python to PATH»).
2. Создай виртуальное окружение:
   ```powershell
   python -m venv ml-win-pure
   .\ml-win-pure\Scripts\Activate.ps1
   ```
3. Обнови pip и поставь пакеты:
   ```powershell
   python -m pip install --upgrade pip
   pip install torch transformers sentence-transformers faiss-cpu scikit-learn ipykernel
   ```
4. Проверь и подключи к Jupyter — команды те же, что в Варианте 1 (шаги 4–5).

---

## Важные нюансы под твой контекст

- **Nexus и `pip.ini`.** У тебя локально поднят Nexus с анонимным доступом. Для этого ML‑окружения **не используй** перенаправление `pip` на Nexus. Пусть `pip` тянет пакеты с официального PyPI — иначе могут снова появиться битые колёса и ошибки DLL. Если в системе есть глобальный `pip.ini`, либо удали его, либо создай в папке проекта `.config/pip/pip.conf` с явным указанием индекса (но проще просто не класть `pip.ini` рядом с этим проектом).
- **Твой основной стек.** Окружение `ml-win-pure` — только для ML‑задач. Твой основной `.venv` (для Fastify, TypeScript, Zod) не трогай — они живут параллельно.
- **Фиксация версий.** Чтобы потом быстро поднять такое же окружение, сразу после установки сделай:
  ```powershell
  pip freeze > requirements-ml.txt
  ```
  Этот файл — твоя «страховка» от будущих конфликтов версий.

---

## Что делать, если что-то пойдёт не так

- **Ошибка `No module named ipykernel`** — значит, ты пропустил шаг с `pip install ipykernel`. Просто установи его в активированном окружении.
- **`torch` не ставится или падает с DLL‑ошибками** — убедись, что ставишь через `pip`, а не через `conda install pytorch`. На Windows именно `pip` даёт стабильные колёса.
- **Конфликт каналов** — не смешивай `conda install` и `pip install` в одном окружении для одних и тех же пакетов. Для этого проекта всё ставь через `pip`.

