import numpy as np
from ase.io import read, write
from ase.build import surface
import os

# --- НАСТРОЙКИ ---
INPUT_CIF = 'TiO2_mp-390_primitive.cif'  # Имя вашего исходного файла
RADIUS_NM = 5.0           # Радиус изгиба (например, средний 40 нм)
LAYERS = 3                 # Толщина стенки (3L как в статье)
# Размер фрагмента (количество повторений ячейки)
# SUPERCELL_X - вдоль оси трубки (не гнется)
# SUPERCELL_Y - поперек оси трубки (подвергается изгибу)
SUPERCELL_X = 5 
SUPERCELL_Y = 5  

def create_gutter_from_cif():
    if not os.path.exists(INPUT_CIF):
        print(f"Ошибка: Файл {INPUT_CIF} не найден в папке со скриптом!")
        return

    # 1. Загружаем вашу элементарную ячейку
    unit_cell = read(INPUT_CIF)
    print(f"Загружена ячейка: {unit_cell.get_chemical_formula()}")

    # 2. Создаем поверхность (101)
    # Функция surface автоматически перестроит ячейку так, 
    # чтобы плоскость (101) стала поверхностью XY
    slab = surface(unit_cell, (1, 0, 1), layers=LAYERS, vacuum=10)

    # 3. Создаем суперячейку (развертка жёлоба)
    gutter = slab.repeat((SUPERCELL_X, SUPERCELL_Y, 1))
    
    # --- ТЕХНИЧЕСКИЙ МОМЕНТ: ОРИЕНТАЦИЯ ---
    # Если вы хотите сменить ось сворачивания (напр. вдоль другого Ti-ряда),
    # разкомментируйте строку ниже:
    # gutter.rotate(90, 'z')

    # 4. Математический изгиб
    R = RADIUS_NM * 10  # перевод нм в Ангстремы
    positions = gutter.get_positions()

    # Центрируем по оси Y, чтобы гнуть от середины
    y_coords = positions[:, 1]
    y_min, y_max = np.min(y_coords), np.max(y_coords)
    y_center = (y_min + y_max) / 2
    positions[:, 1] -= y_center

    # Пересчет координат (bending transformation)
    x = positions[:, 0]
    y = positions[:, 1]
    z = positions[:, 2]

    phi = y / R
    new_y = R * np.sin(phi)
    new_z = R * np.cos(phi) + z  # z добавляет толщину к радиусу

    positions[:, 1] = new_y
    positions[:, 2] = new_z
    gutter.set_positions(positions)

    # 5. Проверка стехиометрии
    counts = gutter.symbols.formula.count()
    print(f"Итоговый состав жёлоба: {gutter.get_chemical_formula()}")
    if counts['O'] != 2 * counts['Ti']:
        print("Внимание: Нарушена стехиометрия TiO2! Проверьте края модели.")

    # 6. Сохранение результата
    output_filename = f"tnt_gutter_{RADIUS_NM}nm.cif"
    write(output_filename, gutter)
    print(f"Файл {output_filename} успешно сохранен.")

if __name__ == "__main__":
    create_gutter_from_cif()