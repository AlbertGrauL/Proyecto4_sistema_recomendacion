import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def preprocess_data(input_path, output_dir):
    print(f"--- Iniciando Pipeline 1: Preprocesamiento ({input_path}) ---")
    
    # 1. Cargar datos
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"No se encontró el archivo: {input_path}")
    
    df = pd.read_csv(input_path)
    print(f"Cargadas {len(df)} películas.")
    
    # 2. Limpieza básica
    # Rellenar nulos en columnas críticas
    columns_to_fill = ['genres', 'keywords', 'title', 'overview']
    for col in columns_to_fill:
        df[col] = df[col].fillna('')
    
    # 3. Ingeniería de Características
    # Convertir pipe-separated strings a listas para facilitar manipulación posterior
    df['genres_list'] = df['genres'].apply(lambda x: x.split('|') if x else [])
    df['keywords_list'] = df['keywords'].apply(lambda x: x.split('|') if x else [])
    
    # Crear "Bag of Features": combina géneros, keywords y un poco del overview/tagline si se desea
    # En esta fase usaremos géneros y keywords que son los más descriptivos para este dataset
    def create_soup(row):
        # Limpiamos espacios y unimos
        genres = " ".join([g.replace(" ", "") for g in row['genres_list']])
        keywords = " ".join([k.replace(" ", "") for k in row['keywords_list']])
        return f"{genres} {keywords}".lower().strip()
    
    df['bag_of_features'] = df.apply(create_soup, axis=1)
    
    # Eliminar filas donde el bag_of_features esté vacío (si las hay)
    df = df[df['bag_of_features'] != ''].reset_index(drop=True)
    print(f"Datos tras limpieza: {len(df)} filas.")
    
    # 4. Vectorización TF-IDF
    print("Generando matriz TF-IDF...")
    tfidf = TfidfVectorizer(stop_words='english') # El dataset está mayormente en inglés
    tfidf_matrix = tfidf.fit_transform(df['bag_of_features'])
    
    # 5. Persistencia
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    df_path = os.path.join(output_dir, 'df_clean.pkl')
    tfidf_model_path = os.path.join(output_dir, 'tfidf_model.joblib')
    tfidf_matrix_path = os.path.join(output_dir, 'tfidf_matrix.joblib')
    
    # Guardamos el DataFrame procesado
    df.to_pickle(df_path)
    # Guardamos el modelo vectorizador (útil para transformar nuevas búsquedas)
    joblib.dump(tfidf, tfidf_model_path)
    # Guardamos la matriz calculada
    joblib.dump(tfidf_matrix, tfidf_matrix_path)
    
    print(f"Pipeline 1 completado exitosamente.")
    print(f"Archivos guardados en: {output_dir}")
    return df, tfidf_matrix

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    INPUT_CSV = os.path.join(BASE_DIR, 'datos', 'pelis_mas_500_votos.csv')
    OUTPUT_DIR = os.path.join(BASE_DIR, 'procesado')
    
    try:
        preprocess_data(INPUT_CSV, OUTPUT_DIR)
    except Exception as e:
        print(f"Error en el pipeline: {e}")
