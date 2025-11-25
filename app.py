import streamlit as st
import joblib
import numpy as np
import os
from PIL import Image
# Importamos TAMBIEN la nueva funcion de visualizacion
from src.preprocessing import extract_hog, get_hog_visuals_for_app

st.set_page_config(page_title="Practia 2 IA", layout="wide")

st.markdown("""
    <style>
    .big-font { font-size:20px !important; }
    .stProgress > div > div > div > div { background-color: #4CAF50; }
    h3 {text-align: center;}
    </style>
    """, unsafe_allow_html=True)

st.title("Deteccion de Contaminacion")
st.markdown("Sube una imagen para ver como la procesa el modelo SVM internamente.")
st.write("---")

@st.cache_resource
def cargar_modelo():
    ruta = os.path.join("data", "modelo_entrenado.pkl")
    if os.path.exists(ruta):
        return joblib.load(ruta)
    return None

model = cargar_modelo()

if model is None:
    st.error("Error: No se encuentra el modelo. Ejecuta main.py primero.")
else:
    archivo = st.file_uploader("Sube imagen (JPG, PNG, WEBP)", type=["jpg", "png", "jpeg", "webp"])

    if archivo is not None:
        # Guardar temporalmente
        temp_path = "temp_image.jpg"
        Image.open(archivo).save(temp_path)

        if st.button("Iniciar Escaneo Completo", type="primary"):
            with st.spinner('Procesando HOG y vectores...'):
                
                # 1. Obtener caracteristicas para PREDICCION (Lo que usa el cerebro)
                features_for_model = extract_hog(temp_path)
                
                # 2. Obtener imagenes para VISUALIZACION (Lo que ven nuestros ojos)
                img_original, hog_visual, shape_hog = get_hog_visuals_for_app(temp_path)

                if features_for_model is not None and hog_visual is not None:
                    
                    # --- SECCION DE RESULTADOS (Arriba) ---
                    prediction = model.predict([features_for_model])[0]
                    probabilities = model.predict_proba([features_for_model])[0]
                    clases = model.classes_
                    index_pred = np.where(clases == prediction)[0][0]
                    confianza = probabilities[index_pred]

                    st.write("### Resultado del Diagnostico")
                    if prediction == "limpio":
                        st.success(f"Lugar limpio (Confianza: {confianza:.1%})")
                    else:
                        st.error(f"CONTAMINADO (Confianza: {confianza:.1%})")
                        st.warning("El modelo detecto patrones de bordes caoticos o colores sospechosos.")
                    
                    st.write("---")
                    
                    # --- SECCION DE "RAYOS X" (Las 3 columnas) ---
                    st.write("### Como se trata la imagen internamente")
                    
                    # Creamos 3 columnas iguales
                    st.write("### 1. Imagen Original")
                    st.image(img_original, use_column_width=True)
                    st.info(f"Dimensiones reales: {img_original.shape}")

                    st.write("---")

                    st.write("### 2. Visión HOG (Bordes y Gradientes)")
                    st.image(hog_visual, use_column_width=True)
                    st.caption("Representación de bordes y orientaciones que usa el modelo.")

                    st.write("---") 

                    st.write("### 3. Vector Numérico del Modelo")
                    n_features = len(features_for_model)
                    st.write(f"El modelo usa **{n_features} valores** como entrada.")

                    st.write("Muestra de los primeros 20 valores del vector:")
                    st.dataframe(features_for_model[:20], height=150)

                else:
                    st.error("Error al procesar la imagen internamente.")
                
            if os.path.exists(temp_path):
                os.remove(temp_path)