import pandas as pd
import os
import json

def capture_user_preferences(processed_dir):
    print("\n--- Pipeline 2: Captura de Preferencias (Mock CLI) ---")
    
    # 1. Cargar datos procesados
    df_path = os.path.join(processed_dir, 'df_clean.pkl')
    if not os.path.exists(df_path):
        print(f"Error: No se encontró {df_path}. Ejecuta el Pipeline 1 primero.")
        return

    df = pd.read_pickle(df_path)
    
    # 2. Mostrar géneros disponibles
    # Extraemos todos los géneros únicos de la columna de listas
    all_genres = sorted(list(set([g for sublist in df['genres_list'] for g in sublist])))
    
    print("\nGéneros Disponibles:")
    for i, genre in enumerate(all_genres):
        print(f"[{i:2}] {genre}", end="  " if (i+1) % 4 != 0 else "\n")
    print("\n")

    # 3. Selección de Género
    while True:
        try:
            choice = int(input("Selecciona el número del género que más te guste: "))
            if 0 <= choice < len(all_genres):
                selected_genre = all_genres[choice]
                break
            print("Número fuera de rango.")
        except ValueError:
            print("Introduce un número válido.")

    # 4. Filtrar y mostrar películas candidatas
    mask = df['genres_list'].apply(lambda x: selected_genre in x)
    candidates = df[mask].sort_values(by='popularity', ascending=False).head(20)
    
    print(f"\nPelículas más populares en '{selected_genre}':")
    print("-" * 60)
    print(f"{'ID':<10} | {'Título':<35} | {'Votos':<5}")
    print("-" * 60)
    for _, row in candidates.iterrows():
        print(f"{row['movie_id']:<10} | {row['title'][:35]:<35} | {row['vote_average']:<5}")
    print("-" * 60)

    # 5. Selección de 3 películas
    selected_ids = []
    print("\nIntroduce los IDs de 3 películas que te gusten (uno por uno):")
    while len(selected_ids) < 3:
        try:
            m_id = int(input(f"Pelicula {len(selected_ids)+1}/3 (ID): "))
            if m_id in df['movie_id'].values:
                if m_id not in selected_ids:
                    selected_ids.append(m_id)
                else:
                    print("Ya has seleccionado esa película.")
            else:
                print("ID no encontrado en el catálogo.")
        except ValueError:
            print("Introduce un ID numérico válido.")

    # 6. Guardar selección
    pref_data = {
        "selected_genre": selected_genre,
        "selected_movie_ids": selected_ids
    }
    
    output_path = os.path.join(processed_dir, 'preferencias.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(pref_data, f, indent=4, ensure_ascii=False)
    
    print(f"\nPreferencia guardada exitosamente en {output_path}")
    print("Selecciones:", [df[df['movie_id'] == i]['title'].iloc[0] for i in selected_ids])

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROCESSED_DIR = os.path.join(BASE_DIR, 'procesado')
    
    try:
        capture_user_preferences(PROCESSED_DIR)
    except KeyboardInterrupt:
        print("\nProceso cancelado por el usuario.")
    except Exception as e:
        print(f"\nError inesperado: {e}")
