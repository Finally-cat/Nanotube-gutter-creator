import numpy as np
from ase.io import read, write
from ase.build import surface
import sys
import os

def create_automated_gutter(radius_a, width_a, length_a, layers=3):
    input_file = 'TiO2_mp-390_primitive.cif'
    if not os.path.exists(input_file):
        print(f"Ошибка: Файл {input_file} не найден!")
        return

    # 1. Загружаем и готовим поверхность (101)
    bulk_anatase = read(input_file)
    # Поверхность (101) - самая стабильная для анатаза
    slab = surface(bulk_anatase, (1, 0, 1), layers=layers, vacuum=10)
    
    cell = slab.get_cell()
    ux = np.linalg.norm(cell[0]) # Ширина одной ячейки поверхности
    uy = np.linalg.norm(cell[1]) # Длина одной ячейки поверхности

    # 2. АВТОМАТИЗАЦИЯ РАЗМЕРА
    # Рассчитываем, сколько целых ячеек нужно, чтобы максимально 
    # приблизиться к целевой ширине (дуге) и длине
    repeats_x = max(1, int(np.round(width_a / ux)))
    repeats_y = max(1, int(np.round(length_a / uy)))

    nanosheet = slab.repeat((repeats_x, repeats_y, 1))
    
    # Фактические размеры получившегося фрагмента (из-за дискретности решетки)
    actual_width = repeats_x * ux
    actual_length = repeats_y * uy
    # Рассчитываем угол изгиба: theta = L / R
    actual_angle_rad = actual_width / radius_a
    actual_angle_deg = np.degrees(actual_angle_rad)

    # 3. ИЗГИБ (Ti5c ВНУТРЬ)
    pos = nanosheet.get_positions()
    x = pos[:, 0]
    y = pos[:, 1]
    z = pos[:, 2]

    x -= np.mean(x) # Центрируем для симметричного изгиба

    # Трансформация: Ti5c (z=0) будет на внутренней стороне
    # r_eff = R + z (слои уходят "наружу" от центра)
    r_eff = radius_a + z
    phi = x / radius_a

    new_x = r_eff * np.sin(phi)
    new_z = r_eff * np.cos(phi)
    new_y = y

    nanosheet.set_positions(np.column_stack((new_x, new_y, new_z)))
    nanosheet.set_pbc(False)
    nanosheet.set_cell([0, 0, 0])

    # 4. СОХРАНЕНИЕ
    output_name = f"gutter_R{int(radius_a)}_W{int(actual_width)}.cif"
    write(output_name, nanosheet)

    print(f"\n--- Результаты генерации ---")
    print(f"Файл: {output_name}")
    print(f"Радиус: {radius_a} Å")
    print(f"Размер фрагмента: {actual_width:.2f} x {actual_length:.2f} Å")
    print(f"Угол изгиба: {actual_angle_deg:.2f}°")
    print(f"Количество атомов: {len(nanosheet)}")
    print(f"Состав: {nanosheet.get_chemical_formula()}")

if __name__ == "__main__":
    # Проверка аргументов командной строки
    if len(sys.argv) < 3:
        print("\nИспользование: python script.py <Радиус_А> <Ширина_фрагмента_А>")
        print("Пример: python script.py 60 40")
        print("(где 60 - радиус в Ангстремах, 40 - желаемая ширина дуги)")
    else:
        try:
            r_arg = float(sys.argv[1])
            w_arg = float(sys.argv[2])
            # Длину вдоль трубки зафиксируем, например, на 25 Ангстрем
            create_automated_gutter(radius_a=r_arg, width_a=w_arg, length_a=25.0)
        except ValueError:
            print("Ошибка: Параметры должны быть числами!")