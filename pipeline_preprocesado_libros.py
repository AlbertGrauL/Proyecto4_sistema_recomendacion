import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import joblib
import os

def preprocess_books(input_path, output_dir):
    print(f"--- Pipeline 1 (Libros): Preprocesamiento y Embeddings ({input_path}) ---")
    
    # 1. Cargar datos
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"No se encontró el archivo: {input_path}")
    
    # Books.csv tiene columnas duplicadas (title, author). 
    # Pandas las renombrará como 'title', 'title.1', etc.
    df = pd.read_csv(input_path)
    print(f"Cargados {len(df)} libros.")
    
    # Identificar columnas de interés para el embedding
    # Según la inspección: genres, setting_vibe, emotional_tone, mood_atmosphere, keywords_enhanced
    cols_to_soup = [
        'genres', 'setting_vibe', 'emotional_tone', 
        'mood_atmosphere', 'keywords_enhanced', 'cinematic_analogies'
    ]
    
    # Limpieza de nulos en estas columnas
    for col in cols_to_soup:
        if col in df.columns:
            df[col] = df[col].fillna('')
        else:
            print(f"Advertencia: Columna {col} no encontrada.")
            df[col] = ''
            
    # 2. Creación del "Book Soup" semántico
    def create_book_soup(row):
        parts = [
            str(row['genres']),
            str(row['setting_vibe']),
            str(row['emotional_tone']),
            str(row['mood_atmosphere']),
            str(row['keywords_enhanced']),
            str(row['cinematic_analogies'])
        ]
        # Limpiamos y unimos. No quitamos espacios aquí porque el Transformer entiende frases.
        return " ".join(parts).lower().strip()
    
    df['book_soup'] = df.apply(create_book_soup, axis=1)
    
    # 3. Generación de Embeddings
    print("Cargando modelo Sentence-Transformer (all-MiniLM-L6-v2)...")
    # Este modelo es ligero (80MB) y rápido
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Generando embeddings para los libros (esto puede tardar un poco)...")
    # Convertimos la serie de texto a una lista para el codificador
    sentences = df['book_soup'].tolist()
    embeddings = model.encode(sentences, show_progress_bar=True)
    
    # 4. Persistencia
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    df_path = os.path.join(output_dir, 'df_books_clean.pkl')
    embeddings_path = os.path.join(output_dir, 'book_embeddings.joblib')
    
    # Guardamos el DataFrame (con metadatos originales)
    # Nota: Eliminamos la columna 'book_soup' del pkl final si no es necesaria para ahorrar espacio
    df.to_pickle(df_path)
    
    # Guardamos los embeddings
    joblib.dump(embeddings, embeddings_path)
    
    print(f"Pipeline 1 (Libros) completado exitosamente.")
    print(f"Archivos guardados en: {output_dir}")
    return df, embeddings

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    INPUT_CSV = os.path.join(BASE_DIR, 'datos', 'Books.csv')
    OUTPUT_DIR = os.path.join(BASE_DIR, 'procesado')
    
    try:
        preprocess_books(INPUT_CSV, OUTPUT_DIR)
    except Exception as e:
        print(f"Error en el pipeline de libros: {e}")
