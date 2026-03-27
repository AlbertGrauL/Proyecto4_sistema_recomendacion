# Implementation Plan - Recomendador Cruzado Películas → Libros

Este plan detalla la transición de un recomendador de películas a uno que sugiere LIBROS basándose en el perfil cinematográfico del usuario, utilizando **Embeddings Semánticos**.

## Proposed Changes

### [Backend / AI Engineering]

#### [NEW] [pipeline_preprocesado_libros.py](file:///c:/Proyecto4_sistema_recomendacion/pipeline_preprocesado_libros.py)
Script para procesar el catálogo de libros:
- **Carga:** Leer [Books.csv](file:///c:/Proyecto4_sistema_recomendacion/datos/Books.csv) (manejando la duplicidad de la columna `title`).
- **Feature Engineering:** Crear una columna `book_soup` que combine `genres`, `keywords_enhanced`, `setting_vibe`, `emotional_tone` y `mood_atmosphere`.
- **Deep Learning:** 
    - Cargar el modelo `all-MiniLM-L6-v2` de **Sentence-Transformers**.
    - Generar embeddings para cada libro (~4,200 registros).
- **Persistencia:** Guardar `df_books_clean.pkl` y `book_embeddings.joblib`.

#### [NEW] [recomendador_libros_ui.py](file:///c:/Proyecto4_sistema_recomendacion/recomendador_libros_ui.py)
Script principal de recomendación:
1. **Perfil de Usuario:** Carga las 3 películas seleccionadas ([preferencias.json](file:///c:/Proyecto4_sistema_recomendacion/procesado/preferencias.json)).
2. **Vectorización de Películas:** Convierte el `bag_of_features` de las películas (géneros + keywords) en un vector semántico promediado.
3. **Cálculo de Similitud:**
    - Busca los 20 libros más cercanos en el espacio de embeddings.
4. **Ranking con Boosting:**
    - Aplicar un bono de relevancia si el título de una de las 3 películas aparece en la columna `cinematic_analogies` del libro.
5. **Salida Formateada:** Mostrar Top-10 libros con autor, género y la "Analogía Cinematográfica" (si existe).

## Verification Plan

### Automated Tests
- Verificar que el modelo de embeddings se carga correctamente.
- Asegurar que la forma de los vectores (embeddings) coincide (ej. dim=384).
- Confirmar que un libro con la analogía "The Godfather" aparece primero si el usuario seleccionó "The Godfather".

### Manual Verification
- Probar el flujo completo con la selección actual (Forrest Gump, Fight Club, Goodfellas) y validar que los libros recomendados tengan un tono "Drama/Crime/Dark".
