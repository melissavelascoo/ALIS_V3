# ALIS — Asistente para la Lengua de Señas Boliviana (V3)

Plataforma web bidireccional de apoyo a la comunicación entre personas sordas y oyentes basada en visión por computadora y redes neuronales profundas sobre *landmarks* extraídos con **MediaPipe**.

> **Repositorio oficial:** `https://github.com/melissavelascoo/ALIS_V3.git`
> **Repositorio ALIS V2:** `https://github.com/melissavelascoo/ALIS_V2.git`
> **Repositorio ALIS V1:** `https://github.com/melissavelascoo/ALIS_V1.git`

---

## Arquitectura del sistema

ALIS desacopla los *pipelines* de procesamiento y entrenamiento (`slr/`) del servidor web y la interfaz (`web/`), centralizando las rutas compartidas en `paths.py` y el empaquetado editable en `pyproject.toml`:

* **Módulo estático (MLP):** clasifica señas estáticas (deletreo) a partir de coordenadas normalizadas de mano (`63` características) mediante una red *Multilayer Perceptron* entrenada en TensorFlow/Keras.
* **Módulo dinámico (Bi-LSTM):** clasifica señas con movimiento temporal sobre secuencias de `30` cuadros y `454` características espaciotemporales mediante una red *Bidirectional LSTM* (`Input(30, 454)` con regularización y capas bidireccionales).
* **Servicio web (`FastAPI` + frontend HTML/CSS/JS):** carga los modelos entrenados (`.h5`) y etiquetas (`labels.txt`) en memoria, expone los *endpoints* bajo `/api` y sirve la interfaz web bidireccional con controles de estabilización temporal y registro de sesiones de prueba.

---

## Estructura del repositorio

```text
ALIS_V3/
├── paths.py                         # Fuente única de rutas del proyecto
├── pyproject.toml                   # Configuración de paquete editable (`alis`)
├── requirements.txt                 # Dependencias unificadas (Python 3.11)
├── .gitignore                       # Exclusión de entornos, datasets pesados y logs
├── slr/
│   ├── pipelines/
│   │   ├── static_signs/            # Extracción, limpieza, partición, entrenamiento y evaluación (MLP)
│   │   └── dynamic_signs/           # Extracción, partición, entrenamiento, evaluación y latencia (Bi-LSTM)
│   ├── models/
│   │   ├── static_signs/            # `model.h5` y `labels.txt` del módulo estático
│   │   └── dynamic_signs/           # `model.h5` y `labels.txt` del módulo dinámico
│   └── reports/
│       ├── static_signs/            # Reportes, curvas y matrices de evaluación estática
│       └── dynamic_signs/           # Reportes, curvas y resultados de validación dinámica
└── web/
    ├── backend/
    │   ├── app/
    │   │   ├── api/                 # Rutas HTTP (`/api/health`, `/api/model-status`, `/api/predict`, `/api/reset`, `/api/test-session/...`)
    │   │   ├── core/                # Configuración y umbrales (`config.py`)
    │   │   └── services/            # Inferencia, procesamiento de landmarks y registro de pruebas
    │   └── tests/                   # Pruebas unitarias con `pytest` (`test_hand_processing.py`)
    └── frontend/                    # Interfaz web (`index.html`, `assets/css/`, `assets/js/`)
```

---

## Requisitos e instalación

* **Python:** `3.11` (probado en `3.11.9`; `tensorflow==2.15.1` requiere `numpy<2` y `mediapipe==0.10.21`).

Clona el repositorio, crea y activa tu entorno virtual y luego instala las dependencias junto con el paquete local en modo editable:

```powershell
git clone [https://github.com/melissavelascoo/ALIS_V3.git](https://github.com/melissavelascoo/ALIS_V3.git)
cd ALIS_V3
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-build-isolation -e .
```

---

## Ejecución de la aplicación web

Con el entorno virtual activado desde la raíz del repositorio:

```powershell
uvicorn app.main:app --app-dir web/backend --reload --port 8000
```

Una vez iniciado el servidor:
* Interfaz web: `http://127.0.0.1:8000/`
* Estado de modelos cargados: `http://127.0.0.1:8000/api/model-status`

---

## Pruebas y *pipelines*

* **Ejecutar pruebas unitarias:**
  ```powershell
  python -m pytest -v
  ```
* **Ejecutar *scripts* del módulo SLR:** cada *script* dentro de `slr/pipelines/static_signs/` y `slr/pipelines/dynamic_signs/` puede invocarse con Python desde la raíz del proyecto utilizando las rutas definidas en `paths.py`.

---

## Contexto académico y autoría

* **Proyecto:** ALIS — Asistente para la Lengua de Señas Boliviana (Versión 3)
* **Asignatura:** IND-260
* **Autora:** Melissa Velasco (`@melissavelascoo`)
