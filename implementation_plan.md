# Implementation Plan - Pipeline 1: Preprocesamiento

Este plan detalla la implementación del primer bloque del sistema de recomendación: la preparación de los datos.

## Proposed Changes

### [Backend / Data Engineering]

#### [NEW] [pipeline_preprocesado.py](file:///c:/Proyecto4_sistema_recomendacion/pipeline_preprocesado.py)
Script principal que realizará las siguientes tareas:
- **Carga de datos:** Lectura de [pelis_mas_500_votos.csv](file:///c:/Proyecto4_sistema_recomendacion/datos/pelis_mas_500_votos.csv).
- **Limpieza:** Manejo de valores nulos en `genres`, `keywords` y `title`.
- **Ingeniería de Características:**
    - Transformar `genres` y `keywords` de strings (separados por `|`) a listas.
    - Crear una columna `bag_of_features` que combine géneros y palabras clave para el análisis de contenido.
- **Vectorización:**
    - Utilizar `TfidfVectorizer` de `scikit-learn` para convertir el texto en vectores numéricos.
    - Configurar el vectorizador para ignorar palabras comunes (Stop words en español e inglés).
- **Persistencia:**
    - Guardar el DataFrame procesado (`df_clean.pkl`).
    - Guardar el modelo TF-IDF y la matriz resultante (`tfidf_model.joblib`, `tfidf_matrix.joblib`).

## Verification Plan

### Automated Tests
Para verificar que el pipeline funciona correctamente, ejecutaré el script y comprobaré lo siguiente:
1. **Existencia de archivos:** Confirmar que se generan `df_clean.pkl`, `tfidf_model.joblib` y `tfidf_matrix.joblib`.
2. **Integridad de datos:**
    ```python
    import pandas as pd
    df = pd.read_pickle('df_clean.pkl')
    assert 'bag_of_features' in df.columns
    assert not df['bag_of_features'].isnull().any()
    print("Verificación de integridad: PASADA")
    ```
3. **Dimensiones de la matriz:**
    ```python
    from joblib import load
    matrix = load('tfidf_matrix.joblib')
    assert matrix.shape[0] == len(df)
    print("Verificación de dimensiones: PASADA")
    ```

### Manual Verification
- Revisar las primeras 5 filas del `df_clean` para asegurar que el `bag_of_features` contiene los datos esperados de géneros y keywords combinados.
