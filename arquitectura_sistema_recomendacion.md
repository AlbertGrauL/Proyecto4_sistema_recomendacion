# Arquitectura del Sistema de Recomendación de Películas

## Contexto del Dataset

El archivo [pelis_mas_500_votos.csv](file:///c:/Proyecto4_sistema_recomendacion/datos/pelis_mas_500_votos.csv) contiene **6.721 películas** con las siguientes columnas relevantes:

| Columna | Tipo | Ejemplo |
|---|---|---|
| `movie_id` | int | `278` |
| `title` | str | `The Shawshank Redemption` |
| `release_year` | int | `1994` |
| `vote_average` | float | `8.71` |
| `vote_count` | int | `29830` |
| `popularity` | float | `35.76` |
| `genres` | str (pipe-sep) | `Drama\|Crime` |
| `keywords` | str (pipe-sep) | `prison\|friendship\|hope` |
| `overview` | str | Descripción larga |
| `narrative_countries` | str | `United States` |

---

## Visión General de la Arquitectura

```
┌──────────────────────────────────────────────────────────────────┐
│                      SISTEMA DE RECOMENDACIÓN                    │
│                                                                  │
│  [CSV]──►[Pipeline 1: Preprocesamiento]──►[Catálogo Limpio]     │
│                          │                        │              │
│                          ▼                        ▼              │
│          [Pipeline 2: Captura de Preferencias]                   │
│                          │                                       │
│                          ▼                                       │
│          [Pipeline 3: Análisis de Selección]                     │
│                          │                                       │
│                          ▼                                       │
│          [Pipeline 4: Generación y Presentación]                 │
└──────────────────────────────────────────────────────────────────┘
```

---

## Pipeline 1 — Preprocesamiento de Datos

**Propósito:** Transformar el CSV crudo en un catálogo limpio, enriquecido y listo para búsquedas y cálculos de similitud.

### Entrada
- [datos/pelis_mas_500_votos.csv](file:///c:/Proyecto4_sistema_recomendacion/datos/pelis_mas_500_votos.csv)

### Transformaciones Principales

#### 1.1 Carga e inspección
- Leer el CSV con `pandas.read_csv()`.
- Detectar nulos por columna. Las columnas clave (`genres`, `keywords`, `title`) se rellenan con cadena vacía o se descartan.

#### 1.2 Explosión de listas (parsing pipe-separated)
```
genres:   "Drama|Crime"     →  ["Drama", "Crime"]
keywords: "prison|hope|..."  →  ["prison", "hope", ...]
```
Esto genera dos columnas de tipo `list` (`genres_list`, `keywords_list`).

#### 1.3 Construcción del "bag of features" por película
Concatenar géneros + keywords en una sola cadena de texto por película:
```
"Drama Crime prison friendship hope redemption ..."
```
Esta cadena se usará para calcular similitud textual.

#### 1.4 Vectorización TF-IDF
- Aplicar `TfidfVectorizer` de scikit-learn sobre la columna `bag_of_features`.
- Resultado: **matriz de similitud** `(N_películas × vocab_size)`.

#### 1.5 Cálculo de similitud coseno
- Pre-calcular `cosine_similarity(tfidf_matrix)` → **matriz `(N × N)`** guardada como referencia o calculada bajo demanda.

#### 1.6 Extracción del catálogo de géneros únicos
- `all_genres = sorted(set(g for lista in df.genres_list for g in lista))`
- Se usará en el Pipeline 2 para presentar opciones al usuario.

### Salida
| Artefacto | Descripción |
|---|---|
| `df_clean` | DataFrame limpio con columnas parseadas |
| `tfidf_matrix` | Matriz TF-IDF esparsa |
| `cosine_sim` | Matriz de similitud coseno (o función lazy) |
| `genres_catalog` | Lista de géneros únicos |
| `title_to_idx` | Diccionario `{título: índice_fila}` |

### Tecnologías
- `pandas` — carga, limpieza, parsing
- `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`)
- `numpy` — operaciones matriciales
- `pickle` / `joblib` — serialización opcional del modelo para evitar recalcular

---

## Pipeline 2 — Captura de Preferencias del Usuario

**Propósito:** Recoger los gustos del usuario en dos pasos: (a) géneros preferidos, (b) 3 películas concretas.

### Entrada
- `genres_catalog` (del Pipeline 1)
- `df_clean` filtrado por géneros elegidos

### Transformaciones Principales

#### 2.1 Presentación de géneros
Mostrar la lista de géneros disponibles con índice numérico:
```
[1] Action    [2] Animation   [3] Comedy
[4] Crime     [5] Drama       [6] Fantasy ...
```
El usuario selecciona uno o varios géneros (e.g., `1, 4, 5`).

#### 2.2 Validación de géneros
- Verificar que las entradas sean índices válidos.
- Rechazar entradas vacías o fuera de rango.

#### 2.3 Filtrado del catálogo
```python
mask = df_clean['genres_list'].apply(
    lambda lista: any(g in lista for g in user_genres)
)
filtered_df = df_clean[mask]
```
Presenta las N películas mejor valoradas (`vote_average` descendente) dentro de esos géneros.

#### 2.4 Selección de 3 películas
El usuario introduce 3 identificadores (índices o títulos) de las películas mostradas.

#### 2.5 Validación de selección
- Verificar que los 3 títulos/IDs existen en `df_clean`.
- Desduplicar si el usuario elige la misma película más de una vez.

### Salida
```python
{
  "user_genres": ["Action", "Crime", "Drama"],
  "selected_movies": [
      {"movie_id": 278, "title": "The Shawshank Redemption", "idx": 0},
      {"movie_id": 238, "title": "The Godfather",            "idx": 2},
      {"movie_id": 155, "title": "The Dark Knight",          "idx": 5}
  ]
}
```

### Tecnologías
- `pandas` — filtrado
- **UI:** `input()` + CLI simple (fase inicial), o `ipywidgets` en Jupyter, o interfaz web con `Flask`/`Streamlit`

---

## Pipeline 3 — Análisis de la Selección

**Propósito:** Extraer el "perfil de gusto" del usuario a partir de las 3 películas seleccionadas.

### Entrada
- `selected_movies` (3 películas con sus índices)
- `df_clean` — para extraer géneros y keywords de cada película
- `tfidf_matrix` / `cosine_sim` — para puntuar candidatos

### Transformaciones Principales

#### 3.1 Extracción de características de las 3 películas
Para cada película seleccionada:
```python
genres_i   = df_clean.loc[idx, 'genres_list']    # e.g. ["Drama", "Crime"]
keywords_i = df_clean.loc[idx, 'keywords_list']  # e.g. ["prison", "hope"]
```

#### 3.2 Construcción del perfil agregado (vector de usuario)
- **Ponderación de géneros:** contar la frecuencia de cada género en las 3 películas → géneros más comunes = mayor peso.
- **Unión de keywords:** concatenar todas las keywords, con frecuencia como peso implícito.
- **Vector promedio TF-IDF:** promediar los 3 vectores TF-IDF de las películas seleccionadas.

```python
user_vector = tfidf_matrix[idx_1] + tfidf_matrix[idx_2] + tfidf_matrix[idx_3]
user_vector = user_vector / 3   # vector promedio
```

#### 3.3 Puntuación de similitud contra todo el catálogo
```python
sim_scores = cosine_similarity(user_vector, tfidf_matrix)
# Resultado: array de shape (1, N_películas)
```

#### 3.4 Exclusión de las películas ya seleccionadas
```python
sim_scores[:, [idx_1, idx_2, idx_3]] = -1  # penalizar para no re-recomendar
```

#### 3.5 Ajuste por popularidad y calificación (score compuesto)
Combinar la similitud coseno con métricas de calidad objetiva:
```
score_final = 0.70 × sim_coseno + 0.20 × vote_avg_norm + 0.10 × popularity_norm
```
Los pesos son configurables. Normalizar `vote_average` y `popularity` con `MinMaxScaler`.

### Salida
```python
{
  "user_profile": {
      "top_genres":   ["Drama", "Crime", "Action"],
      "top_keywords": ["prison", "gangster", "corruption", ...],
      "user_vector":  <scipy sparse array>
  },
  "scored_catalog": pd.Series(score_final, index=df_clean.index)  # puntuación por película
}
```

### Tecnologías
- `numpy`, `scipy.sparse` — álgebra vectorial
- `scikit-learn` (`cosine_similarity`, `MinMaxScaler`)
- `pandas` — manipulación del catálogo

---

## Pipeline 4 — Generación y Presentación de Recomendaciones

**Propósito:** Seleccionar las mejores recomendaciones y presentarlas al usuario de forma clara.

### Entrada
- `scored_catalog` (Series con score final por película)
- `df_clean` (para recuperar metadatos de las películas a recomendar)
- `user_profile` (para generar explicaciones)

### Transformaciones Principales

#### 4.1 Ranking y selección Top-N
```python
top_n = scored_catalog.nlargest(10)  # Top 10 recomendaciones
recommendations = df_clean.loc[top_n.index]
```

#### 4.2 Enriquecimiento del resultado
Para cada recomendación, añadir:
- Géneros que coinciden con el perfil del usuario (`matched_genres`)
- Keywords en común con las películas seleccionadas (`matched_keywords`)
- Score de similitud ajustado

```python
def explain(row, user_profile):
    matched_g = set(row['genres_list']) & set(user_profile['top_genres'])
    matched_k = set(row['keywords_list']) & set(user_profile['top_keywords'])
    return matched_g, matched_k
```

#### 4.3 Formateo de salida
Construir una tabla de resultados con columnas:
```
Rank | Título                    | Año  | Géneros         | Rating | Similitud | Por qué te lo recomendamos
-----|---------------------------|------|-----------------|--------|-----------|----------------------------
  1  | The Silence of the Lambs  | 1991 | Crime, Thriller | 8.35   |   0.87    | Comparte: Crime, Thriller; Keywords: prison, corruption
  2  | Goodfellas                | 1990 | Crime, Drama    | 8.45   |   0.84    | Comparte: Crime, Drama; Keywords: gangster, mafia
  ...
```

### Salida Final al Usuario
- **Tabla de recomendaciones** (consola, DataFrame, o interfaz web)
- **Resumen del perfil inferido:**
  - "Basado en tus selecciones, inferimos que te gustan: `Drama`, `Crime`, temas de `prison`, `redemption`, `organized crime`"

### Tecnologías
- `pandas` — construcción y formateo del resultado
- `tabulate` — presentación tabular en consola
- *(Futuro)* `Streamlit` o `Flask` para interfaz web interactiva

---

## Diagrama Completo de Flujo

```
pelis_mas_500_votos.csv
         │
         ▼
┌─────────────────────────────┐
│  PIPELINE 1: PREPROCESADO   │
│                             │
│  • Parseo genres/keywords   │
│  • Bag of features          │
│  • TF-IDF vectorization     │
│  • Cosine similarity matrix │
└────────────┬────────────────┘
             │ df_clean, tfidf_matrix, cosine_sim, genres_catalog
             ▼
┌─────────────────────────────┐
│  PIPELINE 2: PREFERENCIAS   │
│                             │
│  • Mostrar géneros          │
│  • Usuario elige géneros    │
│  • Filtrar catálogo         │
│  • Usuario elige 3 pelis    │
└────────────┬────────────────┘
             │ selected_movies [idx1, idx2, idx3]
             ▼
┌─────────────────────────────┐
│  PIPELINE 3: ANÁLISIS       │
│                             │
│  • Extraer features x3      │
│  • Vector promedio usuario  │
│  • Calcular similitudes     │
│  • Score compuesto          │
└────────────┬────────────────┘
             │ scored_catalog, user_profile
             ▼
┌─────────────────────────────┐
│  PIPELINE 4: RECOMENDACIÓN  │
│                             │
│  • Top-N ranking            │
│  • Explicaciones            │
│  • Presentación formateada  │
└────────────┬────────────────┘
             │
             ▼
     🎬 Recomendaciones al usuario
```

---

## Resumen de Tecnologías por Pipeline

| Pipeline | Librería Principal | Rol |
|---|---|---|
| 1 – Preprocesado | `pandas`, `scikit-learn` | Limpieza, TF-IDF, similitud |
| 2 – Preferencias | `pandas`, `input()` / `streamlit` | Interacción usuario |
| 3 – Análisis | `numpy`, `scipy`, `scikit-learn` | Vectores, scoring |
| 4 – Recomendación | `pandas`, `tabulate` | Formateo y salida |

### Dependencias del proyecto (`requirements.txt` sugerido)
```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
scipy>=1.11
tabulate>=0.9
# Opcional para interfaz:
streamlit>=1.30
```

---

## Consideraciones de Diseño

> [!NOTE]
> **Columnas más relevantes para la similitud:** `genres` y `keywords` son las más discriminantes. `overview` podría añadirse en una segunda iteración con un peso menor.

> [!TIP]
> **Optimización:** Pre-calcular y serializar la matriz TF-IDF con `joblib.dump()` para que sólo se recalcule si el CSV cambia. En cada ejecución basta con cargar el modelo en ~milisegundos.

> [!IMPORTANT]
> **Cold-start:** El sistema necesita que el usuario seleccione exactamente 3 películas. Si selecciona menos, el vector promedio puede ser menos representativo. Se puede compensar repitiendo la película única para dar más peso.
