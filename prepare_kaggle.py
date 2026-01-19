import pandas as pd
import os
import shutil

# --- НАСТРОЙКИ ---
SOURCE_IMAGES_DIR = 'images'  # Где лежат все 44к фоток с Kaggle
CSV_FILE = 'styles.csv'
OUTPUT_DIR = 'dataset'

# Берем те же 5 категорий для красивого отчета
TARGET_CATEGORIES = ['Topwear', 'Shoes', 'Bags', 'Watches', 'Bottomwear']


def prepare_full_dataset():
    print("1. Читаем CSV файл (это может занять пару секунд)...")
    try:
        df = pd.read_csv(CSV_FILE, on_bad_lines='skip')
    except FileNotFoundError:
        print("ОШИБКА: Не найден styles.csv")
        return

    # Если папка dataset есть - удаляем, чтобы собрать начисто
    if os.path.exists(OUTPUT_DIR):
        print("Удаляем старую папку dataset...")
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)

    total_copied = 0

    print(f"2. Начинаем перенос ВСЕХ файлов для категорий: {TARGET_CATEGORIES}")

    for category in TARGET_CATEGORIES:
        category_dir = os.path.join(OUTPUT_DIR, category)
        os.makedirs(category_dir)

        # Фильтруем: берем ВСЕ картинки этой категории (без ограничений)
        subset = df[df['subCategory'] == category]

        print(f"--> Категория {category}: найдено {len(subset)} фото. Копируем...")

        count = 0
        for index, row in subset.iterrows():
            image_id = str(row['id']) + ".jpg"
            src_path = os.path.join(SOURCE_IMAGES_DIR, image_id)
            dst_path = os.path.join(category_dir, image_id)

            if os.path.exists(src_path):
                try:
                    shutil.copy(src_path, dst_path)
                    count += 1
                    total_copied += 1
                except Exception:
                    pass

            # Лог каждые 500 фото, чтобы видеть, что процесс идет
            if count % 500 == 0 and count > 0:
                print(f"    ... скопировано {count} шт.")

        print(f"    [OK] Итого в {category}: {count} фото.")

    print(f"\nГОТОВО! Всего подготовлено изображений: {total_copied}")
    print("Теперь папка 'dataset' полная. Запускай train.py!")


if __name__ == "__main__":
    prepare_full_dataset()