## Instrucciones de Instalación

Siga estos pasos exactos para configurar el entorno en su máquina.

### 1. Preparar el Entorno Virtual

Es altamente recomendable utilizar un entorno virtual para no afectar su instalación base de Python. Abra su terminal o línea de comandos en la carpeta del proyecto y ejecute:

**En Windows:**
python -m venv venv

## Activar entorno virtual
.\venv\Scripts\activate

## Instalar Dependencias
Con el entorno virtual activado, instale las librerías necesarias ejecutando:
pip install -r requirements.txt

Este comando instalará automáticamente: streamlit, scikit-learn, scikit-image, numpy, joblib y pillow.

## Ejecución de la Aplicación
El proyecto ya incluye un modelo entrenado en la carpeta data/, por lo que no es necesario realizar entrenamientos previos.
Asegúrese de que el entorno virtual siga activo.
Ejecute el siguiente comando:

streamlit run app.py

El sistema abrirá automáticamente una pestaña en su navegador (usualmente en http://localhost:8501).
Suba una imagen para ver el diagnóstico y la visualización técnica.
