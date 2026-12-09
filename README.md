# Evaluación 4 - Optimización e implementación de Deep Learning

## Descripción

Proyecto desarrollado para la Evaluación Sumativa 4 de Deep Learning.

Se utiliza una red neuronal convolucional (CNN) para clasificar imágenes
del conjunto de datos CIFAR-10, compuesto por diez categorías.

## Tecnologías utilizadas

- Python 3.11
- TensorFlow 2.21.0
- NumPy
- Pytest
- Git y GitHub
- GitHub Actions

## Estructura del proyecto

- modelos/: archivos de los modelos entrenados.
- tests/: pruebas automatizadas.
- .github/workflows/: configuración de integración continua.
- requirements.txt: dependencias del proyecto.

## Instalación

1. Instalar Python 3.11.
2. Clonar el repositorio.
3. Crear un entorno virtual.
4. Instalar las dependencias.

Comandos:

    python -m venv venv

En Windows:

    venv\Scripts\activate

Instalar dependencias:

    pip install -r requirements.txt

## Ejecución de pruebas

Ejecutar el siguiente comando:

    python -m pytest tests/ -v

Las pruebas comprueban:

- Existencia y carga correcta del modelo.
- Procesamiento de imágenes de 32x32x3.
- Generación de diez valores de predicción finitos.
- Identificación de una clase entre 0 y 9.

## Integración continua

Se utiliza GitHub Actions para ejecutar automáticamente
las pruebas ante actualizaciones del repositorio (push)
y solicitudes de cambios (pull request) dirigidas a main.

El flujo instala las dependencias y ejecuta pytest.

## Modelos

El modelo mejorado se encuentra en la carpeta modelos.

Los modelos inicial y optimizado se incorporarán
para su utilización en la aplicación de la actividad 8.

## Autores

Integrantes:
- Nicolas Ignacio Silva Fuentealba
- Adolfo Araya

Asignatura: Deep Learning
Evaluación Sumativa 4.

