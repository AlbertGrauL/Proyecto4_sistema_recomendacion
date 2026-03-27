import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import json
import os
from tabulate import tabulate

def run_cross_media_recommendation():
    print("--- Pipeline 4: Motor de Recomendación Cruzada (Películas -> Libros) ---")
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROCESADO_DIR = os.path.join(BASE_DIR, 'procesado')
    
    # 1. Cargar datos necesarios
    try:
        df_movies = pd.read_pickle(os.path.join(PROCESADO_DIR, 'df_clean.pkl'))
        df_books = pd.read_pickle(os.path.join(PROCESADO_DIR, 'df_books_clean.pkl'))
        book_embeddings = joblib.load(os.path.join(PROCESADO_DIR, 'book_embeddings.joblib'))
        
        with open(os.path.join(PROCESADO_DIR, 'preferencias.json'), 'r') as f:
            prefs = json.load(f)
    except FileNotFoundError as e:
        print(f"Error: Faltan archivos de datos. Asegúrate de correr los pipelines de preprocesado primero. ({e})")
        return

    selected_ids = prefs['selected_movie_ids']
    user_movies = df_movies[df_movies['movie_id'].isin(selected_ids)]
    
    if user_movies.empty:
        print("No se encontraron metadatos para las películas seleccionadas.")
        return

    print(f"Buscando libros basados en: {', '.join(user_movies['title'].tolist())}")

    # 2. Crear perfil semántico del usuario (Películas)
    # Combinamos géneros y keywords de las 3 películas
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    movie_texts = []
    for _, row in user_movies.iterrows():
        # Usamos géneros y keywords transformados
        soup = f"{row['genres']} {row['keywords']}".lower()
        movie_texts.append(soup)
    
    # Generamos embeddings para las películas seleccionadas
    movie_embeddings = model.encode(movie_texts)
    # Promediamos para tener un único vector de "gusto"
    user_vector = np.mean(movie_embeddings, axis=0).reshape(1, -1)

    # 3. Calcular similitud de Coseno
    similarities = cosine_similarity(user_vector, book_embeddings)[0]
    
    # 4. Aplicar Boosting por Analogías Cinematográficas
    # Si el título de una película seleccionada está en 'cinematic_analogies' de un libro, sumamos un bono.
    movie_titles = user_movies['title'].str.lower().tolist()
    
    boosted_scores = similarities.copy()
    for idx, row in df_books.iterrows():
        analogies = str(row['cinematic_analogies']).lower()
        for title in movie_titles:
            if title in analogies:
                # Bono significativo por coincidencia directa de analogía
                boosted_scores[idx] += 0.25
                break # Solo un bono por libro
    
    df_books['similarity_score'] = boosted_scores

    # 5. Ranking y Visualización
    # Filtramos por si acaso hay duplicados de título en la salida (aunque el dataset es único)
    top_10 = df_books.sort_values(by='similarity_score', ascending=False).head(10)
    
    # Preparar tabla final
    output_table = []
    for _, book in top_10.iterrows():
        # Mostrar el puntaje normalizado para que el usuario vea la relevancia
        score_pct = f"{min(book['similarity_score'] * 100, 100.0):.1f}%"
        
        # Limitar longitud de analogía para la tabla
        analogy = str(book['cinematic_analogies'])
        if len(analogy) > 50:
            analogy = analogy[:47] + "..."
            
        output_table.append([
            book['title'],
            book['author'],
            book['genres'],
            score_pct,
            analogy
        ])

    headers = ["Título del Libro", "Autor", "Géneros", "Similitud", "Analogía Cine"]
    print("\n--- TOP 10 LIBROS RECOMENDADOS PARA TI ---")
    print(tabulate(output_table, headers=headers, tablefmt="fancy_grid"))
    print("\n* Similitud calculada mediante Embeddings Semánticos (all-MiniLM-L6-v2)")
    print("* Incluye bono por analogías directas con tus películas favoritas.")

if __name__ == "__main__":
    run_cross_media_recommendation()
