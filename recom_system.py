# ссылка на датафрейм https://www.kaggle.com/datasets/amitanshjoshi/spotify-1million-tracks/data
import pandas as pd
import math
import ast
import csv
import glob

# собираем все csv из папки
files = glob.glob('./modules/*.csv')

dfs = []
for f in files:
    print(f"Читаю файл: {f}")
    dfs.append(pd.read_csv(f, engine='python'))

df = pd.concat(dfs, ignore_index=True)

df['artist_list'] = df['artist_list'].apply(
    lambda x: ast.literal_eval(x) if pd.notna(x) else []
)

df['genre'] = df['genre'].fillna('')

#НОРМАЛИЗАЦИЯ

## Популярность
popularity_min = df['popularity'].min()
popularity_max = df['popularity'].max()
df['popularity_norm'] = ( df['popularity'] - popularity_min) / (popularity_max - popularity_min)

## Длительность 
duration_min = df['duration_ms'].min()
duration_max = df['duration_ms'].max()
df['duration_norm'] = ( df['duration_ms'] - duration_min) / (duration_max - duration_min)

## Год
year_min = df['year'].min()
year_max = df['year'].max()
df['year_norm'] = ( df['year'] - year_min) / (year_max - year_min)

## Громкость
loudness_min = df['loudness'].min()
loudness_max = df['loudness'].max()
df['loudness_norm'] = ( df['loudness'] - loudness_min) / (loudness_max - loudness_min)

## Темп
tempo_min = df['tempo'].min()
tempo_max = df['tempo'].max()
df['tempo_norm'] = ( df['tempo'] - tempo_min) / (tempo_max - tempo_min)

########

# евклидово сходство
max_dist = math.sqrt(5)
def euclidian_similarity(row1, row2):
    dist = math.sqrt(
        (row1['popularity_norm'] - row2['popularity_norm'])**2 +
        (row1['duration_norm'] - row2['duration_norm'])**2 +
        (row1['year_norm'] - row2['year_norm'])**2 +
        (row1['tempo_norm'] - row2['tempo_norm'])**2 +
        (row1['loudness_norm'] - row2['loudness_norm'])**2
    )
    # возвращаю сходство, а не разность (чем ближе к 1, тем похожее)
    return 1 - (dist / max_dist)


# коэф жаккара
def jaccard_similarity(list1, list2):

    set1 = set(list1) if isinstance(list1, list) else set()
    set2 = set(list2) if isinstance(list2, list) else set()
    if len(set1) == 0 and len(set2) == 0:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union != 0 else 0.0

# ЖАНРЫ

## так как у меня только один жанр на трек, я а я хочу чтобы жанр трека имел значение:
## делаю КАРТУ ПОХОЖЕСТИ жанров, у которых в названии нет другого жанра 

genre_map = {
    ('dubstep', 'techno'): 0.55,
    ('dubstep', 'edm'): 0.80,
    ('dubstep', 'electronic'): 0.75,
    ('dubstep', 'drum-and-bass'): 0.65,
    ('dubstep', 'breakbeat'): 0.60,

    ('techno', 'house'): 0.75,
    ('techno', 'deep-house'): 0.65,
    ('techno', 'progressive-house'): 0.65,
    ('techno', 'detroit-techno'): 0.95,
    ('techno', 'minimal-techno'): 0.95,
    ('techno', 'electronic'): 0.80,
    ('techno', 'edm'): 0.70,
    ('techno', 'trance'): 0.70,

    ('house', 'deep-house'): 0.95,
    ('house', 'progressive-house'): 0.90,
    ('house', 'chicago-house'): 0.95,
    ('house', 'electronic'): 0.75,
    ('house', 'edm'): 0.65,

    ('rock', 'alt-rock'): 0.90,
    ('rock', 'hard-rock'): 0.90,
    ('rock', 'psych-rock'): 0.85,
    ('rock', 'rock-n-roll'): 0.90,

    ('punk', 'emo'): 0.55,
    ('punk', 'hardcore'): 0.70,

    ('metal', 'heavy-metal'): 0.95,
    ('metal', 'black-metal'): 0.85,
    ('metal', 'death-metal'): 0.85,
    ('metal', 'metalcore'): 0.80,
    ('metal', 'grindcore'): 0.70,
    ('metal', 'hardcore'): 0.55,

    ('folk', 'acoustic'): 0.80,
    ('folk', 'singer-songwriter'): 0.75,
    ('folk', 'songwriter'): 0.70,

    ('acoustic', 'singer-songwriter'): 0.80,
    ('acoustic', 'songwriter'): 0.75,

    ('jazz', 'blues'): 0.60,
    ('soul', 'funk'): 0.70,
    ('disco', 'funk'): 0.65,
}

## Функция для возвращения множества токенов"""
def token_genre(genre):
    return set(genre.replace('-', ' ').split())

""" делю на 4 пути: 
    1. одинаковые жанры:
     жанры абсолютно похожи - 1
    2. если один жанр входит в другой:
     названия жанров типа pop и indie-pop ИЛИ indie-pop и pop-rock
    3. названия жанров не похожи друг на друга:
     пара ищется в genre_map
    4.  если не там и не там:
     считаем жанры непохожими - 0 """

def genre_similarity(g1, g2): # Возвращаю похожесть жанров от 0 до 1, гдк 0 - не похожи
    # 1
    if g1 == g2:
        return 1.0

    # Токенизация
    tokens1 = token_genre(g1)
    tokens2 = token_genre(g2)

    # 2 pop и indie-pop
    if tokens1.issubset(tokens2) or tokens2.issubset(tokens1):
        return 0.8

    # 2 indie-pop и pop-rock
    intersection = len(tokens1 & tokens2)
    if intersection > 0:
        return 0.5

    # 3
    if (g1, g2) in genre_map:
        return genre_map[(g1, g2)]
    if (g2, g1) in genre_map:
        return genre_map[(g2, g1)]

    # 4
    else:
        return 0.0

#############################

def scalar_similarity(row1, row2): # для параметров energy и instrumentalness
    return 1 - abs(row1 - row2)

# Комбинированная похожесть
def combined_similarity(row1, row2, w_artist = 0.2, w_genre = 0.3, w_energy = 0.15, w_numeric = 0.15, w_instrum = 0.2):
    sim_num = euclidian_similarity(row1, row2)
    sim_gen = genre_similarity(row1['genre'], row2['genre'])
    sim_art = jaccard_similarity(row1['artist_list'], row2['artist_list']) * 0.35
    sim_energy = scalar_similarity(row1['energy'], row2['energy'])
    sim_instrum = scalar_similarity(row1['instrumentalness'], row2['instrumentalness'])
    return ( w_numeric * sim_num + w_genre * sim_gen + w_artist * sim_art +
        w_energy * sim_energy + w_instrum * sim_instrum )



# спрашивает какая песня тебе нравится, ищет ее в датафрейме и запомнинает в selected_track
def find_track_by_name(df):
    print("\nЯ подберу песню, которую ты полюбишь <3 \nКакая песня тебе понравилась недавно?")
    user_input = input("Напиши название: ").strip()

    # ищем по части названия без учёта регистра
    found_tracks = df[df['track_name'].str.contains(user_input, case=False, na=False)]

    # если ничего не нашли
    if len(found_tracks) == 0:
        print("Ничего не найдено.")
        return None

    # если нашли один трек
    if len(found_tracks) == 1:
        track = found_tracks.iloc[0]
        print("\nНайден трек: ")
        print(f"{track['track_name']} — {track['artist_name']} ({track['year']})")
        return track

    # если нашли несколько треков
    print("\nНайдено несколько треков:\n")
    for i in range(len(found_tracks)):
        track = found_tracks.iloc[i]
        print(f"{i + 1}. {track['track_name']} — {track['artist_name']} ({track['year']})")

    while True:
        choice = input("\nВыбери номер трека: ").strip()

        if choice.isdigit():
            choice_num = int(choice)

            if 1 <= choice_num <= len(found_tracks):
                selected_track = found_tracks.iloc[choice_num - 1]
                print("\nТы выбрал:")
                print(f"{selected_track['track_name']} — {selected_track['artist_name']} ({selected_track['year']})")
                return selected_track

        print("Некорректный ввод. Введи номер из списка.")

# Перекоючатель - Распределяю веса в зависимости от ввода пользователя

def get_weights(prefer_num):
    if prefer_num == 1:   # Artist
        return 0.15, 0.30, 0.15, 0.25, 0.15
    elif prefer_num == 2: # Energy
        return 0.05, 0.25, 0.40, 0.20, 0.10
    elif prefer_num == 3: # Instrumentalness
        return 0.05, 0.20, 0.10, 0.20, 0.45
    else:                 # ALL
        return 0.08, 0.32, 0.20, 0.30, 0.10
    
# 10 рекомендаций с похожестью более чем 85%
def get_recommendations(selected_track, df, w_artist, w_genre, w_energy, w_numeric, w_instrum, threshold = 0.85, n = 10):
    recommendations = []

    for i in range(len(df)):
        other_track = df.iloc[i]
        if other_track.name == selected_track.name:
            continue
        sim = combined_similarity( selected_track, other_track, w_artist = w_artist, w_genre = w_genre, 
              w_energy = w_energy, w_numeric = w_numeric, w_instrum = w_instrum )

        if sim > threshold:
            recommendations.append((other_track, sim))

    recommendations.sort(key=lambda x: x[1], reverse=True)
    return recommendations[:n]

#################################

selected_track = find_track_by_name(df)

# определяю веса
if selected_track is not None:
    print('\nТак.... Что тебе понравилось больше всего в этом треке? ')
    print('\n1 - Artist')
    print('2 - Energy ')
    print('3 - Instrumentalness ')
    print('4 - ALL!!!!!!! ')
    prefer_num = input('Напиши номер: ').strip()

    if prefer_num.isdigit():
        prefer_num = int(prefer_num)
    else:
        prefer_num = 4

    w_artist, w_genre, w_energy, w_numeric, w_instrum = get_weights(prefer_num)

    recommendations = get_recommendations(
        selected_track,
        df,
        w_artist,
        w_genre,
        w_energy,
        w_numeric,
        w_instrum,
        threshold = 0.85,
        n = 10
    )

    print('\nПопробуй эти (они похожи больше чем на 0.85):\n')

    if len(recommendations) == 0:
        print('Подходящих треков не найдено.')
    else:
        for i in range(len(recommendations)):
            track, sim = recommendations[i]
            print(f"{i + 1}. {track['track_name']} — {', '.join(track['artist_list'])} ({track['year']}), похож на {sim:.3f}\n")

#df.to_csv('/Users/a1111/Documents/python_analitika/spotify1.csv', index = False)

