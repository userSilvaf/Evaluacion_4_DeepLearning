import numpy as np
import pytest
import tensorflow as tf
from pathlib import Path



RUTA_MODELO = (
    Path(__file__).resolve().parent.parent
    / "modelos"
    / "modelo_mejorado.keras"
)


@pytest.fixture(scope="module")
def modelo():
    """Carga el modelo una sola vez para las pruebas."""

    assert RUTA_MODELO.exists(), (
        "No se encontró el archivo modelo_mejorado.keras"
    )

    modelo_cargado = tf.keras.models.load_model(
        RUTA_MODELO,
        compile=False
    )

    return modelo_cargado


def test_existencia_y_carga_modelo(modelo):
    """Comprueba que el modelo exista y pueda cargarse."""

    assert modelo is not None
    assert len(modelo.outputs) > 0


def test_entrada_imagen_32x32x3(modelo):
    """Comprueba el procesamiento de una imagen válida."""

    imagen = np.random.random(
        (1, 32, 32, 3)
    ).astype(np.float32)

    prediccion = modelo(
        imagen,
        training=False
    ).numpy()

    assert imagen.shape == (1, 32, 32, 3)
    assert prediccion.shape == (1, 10)


def test_predicciones_validas(modelo):
    """Comprueba que genere diez valores finitos."""

    imagen = np.random.random(
        (1, 32, 32, 3)
    ).astype(np.float32)

    prediccion = modelo(
        imagen,
        training=False
    ).numpy()

    assert prediccion.shape[1] == 10
    assert np.all(np.isfinite(prediccion))


def test_clase_predicha_valida(modelo):
    """Comprueba que la clase esté entre 0 y 9."""

    imagen = np.random.random(
        (1, 32, 32, 3)
    ).astype(np.float32)

    prediccion = modelo(
        imagen,
        training=False
    ).numpy()

    clase = int(np.argmax(prediccion[0]))

    assert 0 <= clase <= 9
