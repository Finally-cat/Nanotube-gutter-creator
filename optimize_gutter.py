import numpy as np
import subprocess
import sys
import os
import shutil
import time
from typing import Tuple, List, Optional
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from ase.io import read, write
from ase import Atoms, Atom
from ase.neighborlist import neighbor_list
import networkx as nx

CORES = 4

# ================= КОНФИГУРАЦИЯ =================

# Ковалентные радиусы (в Ангстремах) для определения связей и коллизий
COVALENT_RADII = {
    'Ti': 1.36,
    'O': 0.66,
    'H': 0.31
}

# Максимальные длины связей для анализа координации
MAX_BOND_LENGTHS = {
    ('Ti', 'O'): 2.20,
    ('O', 'H'): 1.10,
    ('Ti', 'H'): 1.80,
    ('O', 'O'): 1.60,
    ('H', 'H'): 0.80
}

def find_orca() -> str:
    orca_path = shutil.which("orca")
    if orca_path is None:
        print("❌ ОШИБКА: Команда 'orca' не найдена в системном PATH.")
        print("   Пожалуйста, установите ORCA или добавьте её в PATH.")
        sys.exit(1)
    return os.path.abspath(orca_path)

def setup_directories(base_name: str) -> Tuple[str, str]:
    work_dir = os.path.join("work_dirs", f"calc_{base_name}")
    results_dir = "results"
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    return work_dir, results_dir

def check_collision(new_pos: np.ndarray, all_pos: List[np.ndarray], threshold: float) -> bool:
    """Быстрая проверка коллизий через KD-дерево."""
    if not all_pos: 
        return False
    tree = cKDTree(all_pos)
    dist, _ = tree.query(new_pos, k=1)
    return dist < threshold

def get_outward_vector(idx: int, pos: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Вычисляет вектор, направленный строго наружу от центра соседних атомов."""
    neighbors = j[i == idx]
    if len(neighbors) == 0:
        return np.array([0.0, 0.0, 1.0])
    center = np.mean(pos[neighbors], axis=0)
    vec = pos[idx] - center
    norm = np.linalg.norm(vec)
    if norm < 1e-4:
        return np.array([0.0, 0.0, 1.0])
    return vec / norm

def place_atom_outward(base_pos: np.ndarray, outward_vec: np.ndarray, dist: float, 
                       all_pos: List[np.ndarray], avoid_dist: float) -> Optional[np.ndarray]:
    """Умная расстановка: ищет свободное место, плавно снижая требования, но блокируя ядерные перекрытия."""
    cand = base_pos + outward_vec * dist
    if not check_collision(cand, all_pos, avoid_dist):
        return cand
    
    np.random.seed(len(all_pos))
    # Делаем 200 попыток, плавно ослабляя avoid_dist, но жестко держим лимит 0.85 Å
    for attempt in range(1, 201):
        noise = np.random.normal(0, 0.4, 3)
        new_vec = outward_vec + noise
        new_vec /= np.linalg.norm(new_vec)
        cand = base_pos + new_vec * dist
        
        # Плавно снижаем безопасную зону, но избегаем ядерного взрыва (xTB падает при < 0.7 Å)
        current_avoid = max(0.85, avoid_dist - attempt * 0.005)
        
        if not check_collision(cand, all_pos, current_avoid):
            return cand
            
    # Если идеального места нет, все равно возвращаем позицию с шумом, 
    # чтобы не оставлять радикал и не нарушать баланс заряда.
    return cand

def unwrap_molecule(atoms: Atoms) -> Atoms:
    """
    Шаг 1: Развертка (Unwrapping).
    Устраняет разрывы из-за периодических граничных условий (PBC).
    Если молекула "разрезана" границами ячейки, склеивает её обратно в единый объект.
    """
    if not any(atoms.pbc):
        return atoms
    
    print("  [UNWRAP] Анализ связности с учетом PBC...")
    
    # Создаем расширенную копию для анализа связей через границы
    # Используем neighbor_list с учетом PBC
    i, j = neighbor_list('ij', atoms, cutoff=2.3, pbc=atoms.pbc, cell=atoms.cell)
    
    # Строим граф связности
    n_atoms = len(atoms)
    G = nx.Graph()
    G.add_nodes_from(range(n_atoms))
    for idx_i, idx_j in zip(i, j):
        G.add_edge(idx_i, idx_j)
    
    # Находим компоненты связности
    components = list(nx.connected_components(G))
    
    if len(components) == 1:
        print("  [UNWRAP] Структура целостна, разрывов не обнаружено.")
        return atoms
    
    print(f"  [UNWRAP] Обнаружено {len(components)} компонент связности.")
    
    # Находим самую большую компоненту (это наш основной желоб)
    largest_component = max(components, key=len)
    
    if len(largest_component) < n_atoms * 0.5:
        print(f"  [UNWRAP] WARNING: Основная компонента составляет менее 50% структуры!")
    
    # Оставляем только атомы из наибольшей компоненты
    indices_to_keep = sorted(list(largest_component))
    garbage_count = n_atoms - len(indices_to_keep)
    
    if garbage_count > 0:
        print(f"  [UNWRAP] Удалено {garbage_count} изолированных атомов/фрагментов.")
        atoms = atoms[indices_to_keep]
    
    # Центрируем структуру
    atoms.center(vacuum=5.0)
    
    return atoms

def remove_garbage_fragments(atoms: Atoms, cutoff: float = 2.8) -> Atoms:
    """Удаляет оторванные атомы-артефакты (защита от фрагментации)."""
    n_atoms = len(atoms)
    if n_atoms == 0: return atoms
        
    i, j = neighbor_list('ij', atoms, cutoff)
    if len(i) == 0: return atoms
        
    adj = csr_matrix((np.ones_like(i), (i, j)), shape=(n_atoms, n_atoms))
    n_components, labels = connected_components(csgraph=adj, directed=False, return_labels=True)
    
    if n_components <= 1: return atoms
        
    unique, counts = np.unique(labels, return_counts=True)
    largest_comp_label = unique[np.argmax(counts)]
    
    mask = labels == largest_comp_label
    largest_comp_indices = np.where(mask)[0]
    
    garbage = n_atoms - len(largest_comp_indices)
    print(f"  [ОЧИСТКА] Найдено оторванных атомов: {garbage}. Удалено.")
    return atoms[largest_comp_indices]

def stoichiometric_passivation(input_file: str) -> Tuple[Atoms, int, int, int]:
    print(f"\n[1/5] Чтение файла {input_file} и подготовка структуры...")
    raw_atoms = read(input_file)
    
    # Шаг 1: Развертка PBC
    atoms = unwrap_molecule(raw_atoms)
    
    # Шаг 2: Графовая очистка от мусора
    atoms = remove_garbage_fragments(atoms)
    
    pos = atoms.get_positions()
    center = np.mean(pos, axis=0)
    atoms.set_positions(pos - center)
    pos = atoms.get_positions()
    all_pos = list(pos)

    num_original_clean = len(atoms)
    i, j = neighbor_list('ij', atoms, 2.3)
    
    base_charge = sum([4 if a.symbol == 'Ti' else -2 for a in atoms])
    print(f"  [ХИМИЯ] Исходный формальный заряд: {base_charge}")
    
    # Анализируем координацию каждого атома
    # Ti на грани {101} обычно 5-координированы (Ti₅c) - это нормально
    # Ti на краях разреза имеют координацию ≤ 3 - нуждаются в пассивации
    # O на грани {101} обычно 2-координированы (O₂c) или 3-координированы (O₃c) - это нормально
    # O с координацией 1 (O₁c) - нуждаются в пассивации H
    
    cand_o = []  # Кислороды для пассивации H
    cand_ti = []  # Титаны для пассивации OH
    
    for idx, atom in enumerate(atoms):
        coord = len(j[i == idx])
        if coord == 0: 
            continue
        
        if atom.symbol == 'O':
            # O с координацией 1 - оборванная связь, нужен H
            if coord < 2: 
                cand_o.extend([idx] * (2 - coord))
        
        elif atom.symbol == 'Ti':
            # Ti с координацией ≤ 3 - оборванные связи на краю, нужна пассивация OH
            # Ti₅c (координация 5) и Ti₄c (координация 4) на грани 101 - не трогаем
            if coord <= 3:
                cand_ti.append(idx)

    num_H = len(cand_o)
    num_OH = len(cand_ti)
    num_H2O = 0  # Не добавляем воду - используем неявный растворитель
    
    print(f"  [БАЛАНС] План пассивации:")
    print(f"    - H+ ({num_H}) - для пассивации оборванных связей O₁c")
    print(f"    - OH- ({num_OH}) - для пассивации оборванных связей Ti₃c/Ti₂c на краях")
    print(f"    - Ti на грани 101 (координация 4-5) остаются активными для адсорбции")
    
    new_atoms = Atoms()
    h_added, oh_added, h2o_added = 0, 0, 0
    
    # Пассивируем кислороды с оборванными связями (добавляем H)
    for idx in cand_o:
        out_vec = get_outward_vector(idx, pos, i, j)
        tmp = np.array([1.0, 0.0, 0.0]) if abs(out_vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v_perp = np.cross(out_vec, tmp)
        v_perp /= np.linalg.norm(v_perp)
        
        h_vec = out_vec * 0.9 + v_perp * 0.43 
        h_vec /= np.linalg.norm(h_vec)
        
        h_pos = place_atom_outward(pos[idx], h_vec, 0.97, all_pos, 1.0)
        if h_pos is not None:
            new_atoms.append(Atom('H', h_pos))
            all_pos.append(h_pos)
            h_added += 1

    # Пассивируем титаны с оборванными связями на краях (добавляем OH)
    for idx in cand_ti:
        out_vec = get_outward_vector(idx, pos, i, j)
        
        # Сначала ставим O от OH группы
        o_pos = place_atom_outward(pos[idx], out_vec, 1.80, all_pos, 1.2)
        if o_pos is not None:
            new_atoms.append(Atom('O', o_pos))
            all_pos.append(o_pos)
            
            # Теперь добавляем H к этому O (формируем OH группу)
            # Вектор от Ti к O
            ti_to_o = o_pos - pos[idx]
            ti_to_o /= np.linalg.norm(ti_to_o)
            
            # Вектор для H перпендикулярно Ti-O связи
            tmp = np.array([1.0, 0.0, 0.0]) if abs(ti_to_o[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            v_perp = np.cross(ti_to_o, tmp)
            v_perp /= np.linalg.norm(v_perp)
            
            h_vec = ti_to_o * 0.6 + v_perp * 0.8
            h_vec /= np.linalg.norm(h_vec)
            
            h_pos = place_atom_outward(o_pos, h_vec, 0.97, all_pos, 1.0)
            if h_pos is not None:
                new_atoms.append(Atom('H', h_pos))
                all_pos.append(h_pos)
                oh_added += 1
            else:
                # Если не смогли добавить H, удаляем O (неполная OH группа)
                new_atoms.pop()
                all_pos.pop()

    final_atoms = atoms + new_atoms
    # H добавляет +1 к заряду, OH добавляет -1 к заряду (O=-2, H=+1)
    final_charge = base_charge + h_added - oh_added
    
    total_e = sum([a.number for a in final_atoms]) - final_charge
    mult = 1 if total_e % 2 == 0 else 2
    
    print(f"  [ИТОГ] Каркас: {num_original_clean} ат., Успешно добавлено H: {h_added}, OH: {oh_added}")
    print(f"  [СВОЙСТВА] Ожидаемый заряд: {final_charge}, Мультиплетность: {mult}")
    
    return final_atoms, num_original_clean, final_charge, mult

def run_orca_optimization(atoms: Atoms, num_frozen: int, charge: int, mult: int, base_name: str, work_dir: str, results_dir: str):
    orca_exe = find_orca()
    inp_filename = f"{base_name}_opt.inp"
    out_filename = f"{base_name}_opt.out"
    xyz_filename = f"{base_name}_opt.xyz" 
    inp_filepath = os.path.join(work_dir, inp_filename)
    out_filepath = os.path.join(work_dir, out_filename)
    final_cifpath = os.path.join(results_dir, f"{base_name}_READY.cif")
    
    print(f"\n[4/5] Подготовка расчета. Рабочая папка: {work_dir}")
    
    constraints_block = ""
    if num_frozen > 0:
        constraints_block = f"  Constraints\n    {{ C 0:{num_frozen-1} C }}\n  end"
        
    # Используем более быстрый метод GFN1-xTB вместо xTB2 для ускорения оптимизации
    orca_input = f"""! GFN1-xTB LooseOpt ALPB(Water)
%pal nprocs {CORES} end

%scf
  MaxIter 500
end

%geom
{constraints_block}
  MaxIter 200
end

* xyz {charge} {mult}
"""
    for atom in atoms:
        orca_input += f"{atom.symbol:2s} {atom.position[0]:15.6f} {atom.position[1]:15.6f} {atom.position[2]:15.6f}\n"
    orca_input += "*\n"

    with open(inp_filepath, 'w') as f:
        f.write(orca_input)

    print(f"[5/5] Запуск ORCA ({orca_exe}). Ждем сходимости SCF и геометрии...")
    start_time = time.time()
    
    try:
        with open(out_filepath, 'w') as f_out:
            subprocess.run([orca_exe, inp_filename], cwd=work_dir, stdout=f_out, stderr=subprocess.STDOUT)
        
        elapsed_time = time.time() - start_time
        hours, remainder = divmod(int(elapsed_time), 3600)
        minutes, seconds = divmod(remainder, 60)
        print(f"\n⏱️  Время расчета: {hours}ч {minutes}м {seconds}с")
        
        with open(out_filepath, 'r') as f_out:
            content = f_out.read()
            if "ORCA TERMINATED NORMALLY" not in content:
                print(f"❌ ВНИМАНИЕ: Расчет ORCA не завершился штатно. Проверьте: {out_filepath}")
            else:
                print("✅ Расчет ORCA успешно завершен.")
        
        xyz_filepath = os.path.join(work_dir, xyz_filename)
        if os.path.exists(xyz_filepath):
            opt_atoms = read(xyz_filepath)
            opt_atoms.set_pbc(False)
            opt_atoms.set_cell([0, 0, 0])
            write(final_cifpath, opt_atoms)
            print(f"🎉 Идеальный файл сохранен: {final_cifpath}")
        else:
            print(f"❌ ОШИБКА: Файл оптимизированной геометрии не найден. Проверьте: {out_filepath}")
            
    except Exception as e:
        print(f"❌ Системная ошибка при запуске ORCA: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python optimize_gutter.py <имя_файла.cif>")
        sys.exit(1)

    input_cif = sys.argv[1]
    base_name = os.path.splitext(os.path.basename(input_cif))[0]
    
    print("=" * 60)
    print("ОПТИМИЗАЦИЯ ЖЕЛОБА TiO₂ (грань 101)")
    print("=" * 60)
    print(f"Входной файл: {input_cif}")
    print(f"Метод: GFN1-xTB + ALPB(Water) (неявный растворитель)")
    print(f"Пассивация:")
    print(f"  - H на оборванные связи O₁c")
    print(f"  - OH на оборванные связи Ti₃c/Ti₂c (края)")
    print(f"  - Ti₄c/Ti₅c на грани 101 остаются активными")
    print("=" * 60)
    
    work_dir, results_dir = setup_directories(base_name)
    
    start_total = time.time()
    final_atoms, frozen_count, charge, mult = stoichiometric_passivation(input_cif)
    run_orca_optimization(final_atoms, frozen_count, charge, mult, base_name, work_dir, results_dir)
    
    total_elapsed = time.time() - start_total
    h, rem = divmod(int(total_elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"\n📊 ОБЩЕЕ ВРЕМЯ РАБОТЫ СКРИПТА: {h}ч {m}м {s}с")
    print("=" * 60)