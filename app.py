import os
import time

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


# Configuración de la aplicación
st.set_page_config(
    page_title="Clasificador CIFAR-10",
    page_icon="🖼️",
    layout="wide"
)

CLASES = [
    "Avión",
    "Automóvil",
    "Pájaro",
    "Gato",
    "Ciervo",
    "Perro",
    "Rana",
    "Caballo",
    "Barco",
    "Camión"
]

CARPETA_MODELOS = os.path.join(os.path.dirname(__file__), "modelos")

MODELOS = {
    "Modelo inicial": {
        "archivo": "modelo_inicial_compatible.keras",
        "tipo": "keras"
    },
    "Modelo mejorado": {
        "archivo": "modelo_mejorado.keras",
        "tipo": "keras"
    },
    "Modelo optimizado (TFLite)": {
        "archivo": "modelo_optimizado.tflite",
        "tipo": "tflite"
    }
}


# Carga de modelos Keras
@st.cache_resource
def cargar_modelo_keras(ruta):
    return tf.keras.models.load_model(ruta, compile=False)


# Carga del modelo TensorFlow Lite
@st.cache_resource
def cargar_modelo_tflite(ruta):
    interprete = tf.lite.Interpreter(model_path=ruta)
    interprete.allocate_tensors()
    return interprete


# Preprocesamiento de la imagen
def preparar_imagen(imagen):
    imagen = imagen.convert("RGB")
    imagen = imagen.resize((32, 32))

    arreglo = np.asarray(imagen, dtype=np.float32) / 255.0
    arreglo = np.expand_dims(arreglo, axis=0)

    return arreglo


# Convierte la salida del modelo en probabilidades
def obtener_probabilidades(salida):
    salida = np.asarray(salida, dtype=np.float32).reshape(-1)

    if not np.all(np.isfinite(salida)):
        raise ValueError("El modelo generó valores no válidos.")

    # Si la salida ya corresponde a probabilidades, se conserva.
    if (
        np.all(salida >= 0)
        and np.all(salida <= 1)
        and np.isclose(np.sum(salida), 1.0, atol=0.02)
    ):
        return salida

    # Si son valores sin normalizar, se aplica softmax.
    salida = salida - np.max(salida)
    exp_salida = np.exp(salida)

    return exp_salida / np.sum(exp_salida)


# Ejecuta la clasificación con un modelo Keras
def predecir_keras(ruta, imagen):
    modelo = cargar_modelo_keras(ruta)

    inicio = time.perf_counter()
    salida = modelo.predict(imagen, verbose=0)
    tiempo = (time.perf_counter() - inicio) * 1000

    probabilidades = obtener_probabilidades(salida)

    return probabilidades, tiempo


# Ejecuta la clasificación con el modelo TFLite
def predecir_tflite(ruta, imagen):
    interprete = cargar_modelo_tflite(ruta)

    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]

    datos_entrada = imagen.astype(entrada["dtype"])

    # Compatibilidad con entradas cuantizadas.
    escala, punto_cero = entrada["quantization"]
    if np.issubdtype(entrada["dtype"], np.integer) and escala > 0:
        datos_entrada = np.round(imagen / escala + punto_cero)
        limites = np.iinfo(entrada["dtype"])
        datos_entrada = np.clip(
            datos_entrada, limites.min, limites.max
        ).astype(entrada["dtype"])

    interprete.set_tensor(entrada["index"], datos_entrada)

    inicio = time.perf_counter()
    interprete.invoke()
    tiempo = (time.perf_counter() - inicio) * 1000

    resultado = interprete.get_tensor(salida["index"])

    # Compatibilidad con salidas cuantizadas.
    escala_salida, cero_salida = salida["quantization"]
    if np.issubdtype(resultado.dtype, np.integer) and escala_salida > 0:
        resultado = (
            resultado.astype(np.float32) - cero_salida
        ) * escala_salida

    probabilidades = obtener_probabilidades(resultado)

    return probabilidades, tiempo


# Clasificación según el tipo de modelo
def clasificar(nombre_modelo, imagen):
    configuracion = MODELOS[nombre_modelo]
    ruta = os.path.join(CARPETA_MODELOS, configuracion["archivo"])

    if not os.path.exists(ruta):
        raise FileNotFoundError(
            f"No se encontró el archivo: {configuracion['archivo']}"
        )

    if configuracion["tipo"] == "keras":
        return predecir_keras(ruta, imagen)

    return predecir_tflite(ruta, imagen)


# Presentación de resultados
def mostrar_resultado(nombre_modelo, probabilidades, tiempo):
    indice = int(np.argmax(probabilidades))
    categoria = CLASES[indice]
    confianza = float(probabilidades[indice]) * 100

    st.subheader(nombre_modelo)
    st.metric("Categoría predicha", categoria)
    st.metric("Confianza estimada", f"{confianza:.2f}%")
    st.metric("Tiempo de inferencia", f"{tiempo:.2f} ms")


# Interfaz principal
st.title("Clasificador de imágenes CIFAR-10")

st.write(
    "Aplicación para clasificar imágenes utilizando los modelos "
    "desarrollados durante la evaluación."
)

st.info(
    "La confianza representa la estimación del modelo y no garantiza "
    "que la clasificación sea correcta."
)

archivo = st.file_uploader(
    "Selecciona una imagen",
    type=["jpg", "jpeg", "png"]
)

if archivo is not None:
    imagen_original = Image.open(archivo).convert("RGB")

    st.subheader("Imagen seleccionada")
    st.image(imagen_original, caption="Imagen original", width=300)

    imagen_procesada = preparar_imagen(imagen_original)

    st.caption(
        "La imagen se convierte a RGB, se ajusta a 32 × 32 píxeles "
        "y se normaliza entre 0 y 1."
    )

    st.divider()

    modo = st.radio(
        "Selecciona el tipo de evaluación:",
        ["Evaluar un modelo", "Comparar los tres modelos"],
        horizontal=True
    )

    if modo == "Evaluar un modelo":
        nombre = st.selectbox(
            "Selecciona el modelo:",
            list(MODELOS.keys())
        )

        if st.button("Clasificar imagen", type="primary"):
            try:
                probabilidades, tiempo = clasificar(
                    nombre, imagen_procesada
                )

                st.divider()
                st.subheader("Resultado de la clasificación")
                mostrar_resultado(nombre, probabilidades, tiempo)

            except Exception as error:
                st.error(f"No se pudo realizar la clasificación: {error}")

    else:
        if st.button("Comparar modelos", type="primary"):
            st.divider()
            st.subheader("Comparación de resultados")

            columnas = st.columns(3)

            for columna, nombre in zip(columnas, MODELOS.keys()):
                with columna:
                    try:
                        probabilidades, tiempo = clasificar(
                            nombre, imagen_procesada
                        )

                        mostrar_resultado(
                            nombre, probabilidades, tiempo
                        )

                    except Exception as error:
                        st.error(f"{nombre}: {error}")
