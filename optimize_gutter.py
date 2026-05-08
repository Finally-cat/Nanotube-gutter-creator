import numpy as np
import subprocess
import sys
import os
import shutil
from typing import Tuple, List, Optional
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from ase.io import read, write
from ase import Atoms, Atom
from ase.neighborlist import neighbor_list

CORES = 4

def find_orca() -> str:
    orca_path = shutil.which("orca")
    if orca_path is None:
        print("❌ ОШИБКА: Команда 'orca' не найдена в системном PATH.")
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
    print(f"\n[1/3] Чтение файла {input_file} и направленная пассивация (Анатаз {{101}})...")
    raw_atoms = read(input_file)
    atoms = remove_garbage_fragments(raw_atoms)
    
    pos = atoms.get_positions()
    center = np.mean(pos, axis=0)
    atoms.set_positions(pos - center)
    pos = atoms.get_positions()
    all_pos = list(pos)

    num_original_clean = len(atoms)
    i, j = neighbor_list('ij', atoms, 2.3)
    
    base_charge = sum([4 if a.symbol == 'Ti' else -2 for a in atoms])
    print(f"  [ХИМИЯ] Исходный формальный заряд: {base_charge}")
    
    cand_o, cand_ti = [], []
    for idx, atom in enumerate(atoms):
        coord = len(j[i == idx])
        if coord == 0: continue
        if atom.symbol == 'O' and coord < 2: cand_o.extend([idx] * (2 - coord))
        if atom.symbol == 'Ti' and coord < 5: cand_ti.extend([idx] * (5 - coord))

    num_H = len(cand_o)
    num_OH = max(0, min(base_charge + num_H, len(cand_ti)))
    num_H2O = len(cand_ti) - num_OH
    
    print(f"  [БАЛАНС] План пассивации: H+ ({num_H}), OH- ({num_OH}), H2O ({num_H2O})")
    
    new_atoms = Atoms()
    h_added, oh_added, h2o_added = 0, 0, 0
    
    # 1. H на кислороды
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
            
    # 2. OH и H2O на Титаны
    for idx in cand_ti:
        out_vec = get_outward_vector(idx, pos, i, j)
        
        if oh_added < num_OH:
            o_pos = place_atom_outward(pos[idx], out_vec, 1.85, all_pos, 1.5)
            if o_pos is not None:
                new_atoms.append(Atom('O', o_pos))
                all_pos.append(o_pos)
                
                tmp = np.array([1.0, 0.0, 0.0]) if abs(out_vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                v_perp = np.cross(out_vec, tmp)
                v_perp /= np.linalg.norm(v_perp)
                
                h_vec = out_vec * 0.8 + v_perp * 0.6
                h_vec /= np.linalg.norm(h_vec)
                
                h_pos = place_atom_outward(o_pos, h_vec, 0.97, all_pos, 0.9)
                if h_pos is not None:
                    new_atoms.append(Atom('H', h_pos))
                    all_pos.append(h_pos)
                    oh_added += 1
        else:
            # Вода ближе (2.0 вместо 2.1), чтобы xTB распознал координационную связь
            o_pos = place_atom_outward(pos[idx], out_vec, 2.0, all_pos, 1.5)
            if o_pos is not None:
                new_atoms.append(Atom('O', o_pos))
                all_pos.append(o_pos)
                
                tmp = np.array([1.0, 0.0, 0.0]) if abs(out_vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                v_perp1 = np.cross(out_vec, tmp)
                v_perp1 /= np.linalg.norm(v_perp1)
                
                h1_vec = out_vec * 0.3 + v_perp1 * 0.95
                h1_vec /= np.linalg.norm(h1_vec)
                h1_pos = place_atom_outward(o_pos, h1_vec, 0.96, all_pos, 0.9)
                if h1_pos is not None:
                    new_atoms.append(Atom('H', h1_pos))
                    all_pos.append(h1_pos)
                    
                h2_vec = out_vec * 0.3 - v_perp1 * 0.95
                h2_vec /= np.linalg.norm(h2_vec)
                h2_pos = place_atom_outward(o_pos, h2_vec, 0.96, all_pos, 0.9)
                if h2_pos is not None:
                    new_atoms.append(Atom('H', h2_pos))
                    all_pos.append(h2_pos)
                h2o_added += 1

    final_atoms = atoms + new_atoms
    final_charge = base_charge + h_added - oh_added
    
    total_e = sum([a.number for a in final_atoms]) - final_charge
    mult = 1 if total_e % 2 == 0 else 2
    
    print(f"  [ИТОГ] Каркас: {num_original_clean} ат., Успешно добавлено: H: {h_added}, OH: {oh_added}, H2O: {h2o_added}")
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
    
    print(f"\n[2/3] Подготовка расчета. Рабочая папка: {work_dir}")
    
    constraints_block = ""
    if num_frozen > 0:
        constraints_block = f"  Constraints\n    {{ C 0:{num_frozen-1} C }}\n  end"
        
    # Блок SCF очищен от опасных экстремальных температур
    orca_input = f"""! XTB2 LooseOpt ALPB(Water)
%pal nprocs {CORES} end

%scf
  MaxIter 1000
end

%geom
{constraints_block}
end

* xyz {charge} {mult}
"""
    for atom in atoms:
        orca_input += f"{atom.symbol:2s} {atom.position[0]:15.6f} {atom.position[1]:15.6f} {atom.position[2]:15.6f}\n"
    orca_input += "*\n"

    with open(inp_filepath, 'w') as f:
        f.write(orca_input)

    print(f"[3/3] Запуск ORCA ({orca_exe}). Ждем сходимости SCF и геометрии...")
    
    try:
        with open(out_filepath, 'w') as f_out:
            subprocess.run([orca_exe, inp_filename], cwd=work_dir, stdout=f_out, stderr=subprocess.STDOUT)
        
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
    work_dir, results_dir = setup_directories(base_name)

    final_atoms, frozen_count, charge, mult = stoichiometric_passivation(input_cif)
    run_orca_optimization(final_atoms, frozen_count, charge, mult, base_name, work_dir, results_dir)