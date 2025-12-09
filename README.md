README – Práctica 2: Clasificación de Contaminación Ambiental
Link del repositorio: https://github.com/MauryQV/practica_dos_ia.git
### Instalacion y ejecucion desde el punto 4
### 1. Descripción del Proyecto

Este proyecto implementa un sistema de clasificación binaria para determinar si una imagen muestra un entorno limpio o contaminado.
El modelo utiliza un conjunto de características combinadas:

Histogram of Oriented Gradients (HOG)

Estadísticas de color (media y desviación estándar por canal)

Con estas características se entrena un clasificador SVM capaz de distinguir patrones visuales asociados a contaminación ambiental.

El repositorio entregado incluye un modelo ya entrenado, así como el código completo para volver a entrenarlo si el docente desea reproducir los resultados.

### 2. Tecnologías utilizadas

-Python 3.10+, imprescindible para el proyecto, descargar desde : https://www.python.org/downloads/
-scikit-learn
-scikit-image
-NumPy
-Joblib
-Streamlit

### 3. Estructura del proyecto

practica_dos_ia/
│
├── app.py # Aplicación Streamlit para pruebas
├── main.py # Entrenamiento y evaluación del modelo
├── requirements.txt # Dependencias del proyecto
├── README.md # Este documento
│
├── data/
│ ├── modelo_entrenado.pkl # Modelo SVM ya entrenado y listo para usar
│ ├── hog/ # Vectores procesados (opcional)
│ └── raw/ # No utilizado en esta versión
│
├── datasets_contaminacion/ # Dataset incluido en el CD
│ ├── limpio/
│ └── contaminado/
│
├── notebooks/ # Cuadernos opcionales
│
└── src/
├── config.py # Configuración de rutas
├── dataset.py # Carga del dataset
├── preprocessing.py # Extracción de características HOG + color
├── train.py # Entrenamiento del clasificador
└── evaluate.py # Métricas de rendimiento

### 4. Instalación

4.1. Crear entorno virtual
Ejecutar:

python -m venv venv

y luego:

venv\Scripts\activate # Windows

**.4.2. Instalar dependencias.**

pip install -r requirements.txt

### 5. Ejecutar la aplicación Streamlit

El modelo ya entrenado se encuentra en:

data/modelo_entrenado.pkl

Para iniciar la interfaz gráfica:

streamlit run app.py

Esto abrirá la aplicación en el navegador.
El usuario puede subir cualquier imagen JPG/PNG y ver:

Predicción (limpio o contaminado).

Imagen original.

Imagen procesada con HOG.

Primeros valores del vector numérico utilizado por el modelo.

### 6. Reentrenamiento del modelo (opcional)

Si se desea entrenar el modelo desde cero con las imágenes del dataset incluido, ejecutar:

python main.py

El script realiza los siguientes pasos:

Carga del dataset desde datasets_contaminacion/.

Extracción de características (HOG + estadísticas de color).

División en entrenamiento y prueba.

Entrenamiento del clasificador SVM.

Evaluación mediante:

Exactitud (accuracy)

Matriz de confusión

F1-score

Guardado del modelo entrenado en:

data/modelo_entrenado.pkl

La aplicación Streamlit utilizará automáticamente este archivo.

### 7. Dataset incluido en la entrega

El CD contiene el dataset clasificado en:

datasets_contaminacion/
limpio/
contaminado/

Este dataset es pequeño (aprox. 20 MB) para cumplir con los requisitos de la entrega y permitir reproducibilidad total del proyecto.

### 8. Consideraciones

No se incluye la carpeta venv/ para evitar peso innecesario.

El modelo está listo para usar sin necesidad de reentrenamiento.

Las rutas están configuradas de forma relativa, de modo que el proyecto funciona al copiarse directamente desde el CD.

### 9. Autor

Práctica desarrollada para la asignatura de Inteligencia Artificial.
A disposición de la docente para evaluación y reproducción del experimento.

