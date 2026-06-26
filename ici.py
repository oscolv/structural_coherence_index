#!/usr/bin/env python3
"""
Índice de Coherencia Estructural (ICG) para perovskitas ABX3.

Uso:
    python ici.py CONTCAR [CONTCAR2 ...]
    python ici.py *.CONTCAR
    python ici.py --dir /ruta/a/estructuras

Salidas:
    resultados_ICG.csv
    angulos_por_eje.png
    ICG_corr_vs_sigma2.png
"""

import argparse
import csv
import os
import sys
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Definición de sitios ABX3
# ---------------------------------------------------------------------------

B_SITE = {'Sn', 'Pb', 'Ge', 'Ti', 'Zr', 'Hf', 'Mn', 'Fe', 'Co', 'Ni', 'Cu'}
X_SITE = {'I', 'Br', 'Cl', 'F', 'O', 'S'}


# ---------------------------------------------------------------------------
# Lectura CONTCAR / POSCAR
# ---------------------------------------------------------------------------

def read_contcar(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    title = lines[0].strip()
    scale = float(lines[1].strip())

    lattice = np.array([
        [float(x) for x in lines[2].split()],
        [float(x) for x in lines[3].split()],
        [float(x) for x in lines[4].split()],
    ]) * scale

    line5 = lines[5].split()
    if line5[0][0].isalpha() and not line5[0][0].isdigit():
        elements = line5
        counts = [int(x) for x in lines[6].split()]
        offset = 7
    else:
        elements = [f"X{i}" for i in range(len(line5))]
        counts = [int(x) for x in line5]
        offset = 6

    if lines[offset].strip()[0].lower() == 's':
        offset += 1

    coord_type = lines[offset].strip()
    offset += 1

    n_atoms = sum(counts)
    raw_pos = []
    for i in range(n_atoms):
        vals = lines[offset + i].split()
        raw_pos.append([float(vals[0]), float(vals[1]), float(vals[2])])
    raw_pos = np.array(raw_pos)

    if coord_type[0].lower() == 'c':
        raw_pos = raw_pos @ np.linalg.inv(lattice)

    species = []
    for el, cnt in zip(elements, counts):
        species += [el] * cnt

    present_B = [e for e in elements if e in B_SITE]
    present_X = [e for e in elements if e in X_SITE]
    present_A = [e for e in elements if e not in B_SITE and e not in X_SITE]

    if not present_B:
        raise ValueError(f"No se detectó B-site en {elements}. Agrégalo a B_SITE.")
    if not present_X:
        raise ValueError(f"No se detectó X-site en {elements}. Agrégalo a X_SITE.")

    return {
        'title':     title,
        'lattice':   lattice,
        'elements':  elements,
        'counts':    counts,
        'positions': raw_pos,
        'species':   species,
        'B_elem':    present_B,
        'X_elem':    present_X,
        'A_elem':    present_A,
    }


# ---------------------------------------------------------------------------
# Geometría con PBC
# ---------------------------------------------------------------------------

def angle_abc(ra, rb, rc):
    """Ángulo A–B–C en grados, B es el vértice."""
    v1 = ra - rb
    v2 = rc - rb
    cos_t = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos_t, -1, 1)))


# ---------------------------------------------------------------------------
# Octaedros BX6
# ---------------------------------------------------------------------------

def find_octahedra(struct, verbose=True):
    pos     = struct['positions']
    sp      = struct['species']
    lat     = struct['lattice']
    B_elems = set(struct['B_elem'])
    X_elems = set(struct['X_elem'])

    B_idx = [i for i, s in enumerate(sp) if s in B_elems]
    X_idx = [i for i, s in enumerate(sp) if s in X_elems]

    b_label = '/'.join(sorted(B_elems & set(sp)))
    x_label = '/'.join(sorted(X_elems & set(sp)))
    a_label = '/'.join(sorted(set(struct['A_elem']) & set(sp))) or '—'

    if verbose:
        print(f"  A-site : {a_label}  ({sum(sp.count(e) for e in struct['A_elem'])} átomos)")
        print(f"  B-site : {b_label}  ({len(B_idx)} átomos)")
        print(f"  X-site : {x_label}  ({len(X_idx)} átomos)")
        ratio = len(X_idx) / len(B_idx) if B_idx else 0
        print(f"  Ratio X/B = {ratio:.1f}  (esperado 3.0 para ABX3 simple)")

    octahedra = []
    for b_i in B_idx:
        b_pos  = pos[b_i]
        b_cart = b_pos @ lat
        neighbors = []

        for x_i in X_idx:
            x_pos  = pos[x_i]
            delta  = x_pos - b_pos
            delta -= np.round(delta)
            x_cart = b_cart + delta @ lat
            d = np.linalg.norm(x_cart - b_cart)
            neighbors.append((d, x_i, x_pos, x_cart))

        neighbors.sort(key=lambda t: t[0])

        if len(neighbors) >= 7:
            d6, d7 = neighbors[5][0], neighbors[6][0]
            gap = (d7 - d6) / d6
            flag = "✓" if gap > 0.08 else "⚠ gap pequeño — verifica estructura"
            if verbose:
                print(f"  {sp[b_i]}[{b_i}]: "
                      f"d1={neighbors[0][0]:.3f} "
                      f"d6={d6:.3f} d7={d7:.3f} Å  "
                      f"gap={gap*100:.1f}%  {flag}")
        elif len(neighbors) < 6:
            print(f"  ⚠ {sp[b_i]}[{b_i}] solo tiene {len(neighbors)} X-vecinos.")

        six = neighbors[:6]
        octahedra.append({
            'b_idx':     b_i,
            'b_elem':    sp[b_i],
            'b_cart':    b_cart,
            'b_pos':     b_pos,
            'x_indices': [t[1] for t in six],
            'x_elems':   [sp[t[1]] for t in six],
            'x_pos':     [t[2] for t in six],
            'x_cart':    [t[3] for t in six],
            'distances': [t[0] for t in six],
        })

    return octahedra


# ---------------------------------------------------------------------------
# Métricas LOCALES intra-octaédricas
# ---------------------------------------------------------------------------

def intra_metrics(oct):
    """
    σ²  = varianza de los 12 ángulos cis X–B–X     [LOCAL]
    λ   = elongación cuadrática de enlaces B–X      [LOCAL]
    τ   = asimetría media de los 3 pares trans      [LOCAL]
    """
    b  = oct['b_cart']
    xs = oct['x_cart']
    ds = oct['distances']

    l0  = np.mean(ds)
    lam = np.mean([(d / l0)**2 for d in ds])

    all_ang = [angle_abc(xs[i], b, xs[j])
               for i, j in combinations(range(6), 2)]
    cis12 = sorted(all_ang, key=lambda a: abs(a - 90))[:12]
    sig2  = sum((a - 90)**2 for a in cis12) / (len(cis12) - 1)

    trans_pairs = []
    used = set()
    ang_list = [(angle_abc(xs[i], b, xs[j]), i, j)
                for i, j in combinations(range(6), 2)]
    ang_list.sort(key=lambda t: abs(t[0] - 180))
    for ang, i, j in ang_list:
        if i not in used and j not in used:
            trans_pairs.append((i, j, ang, ds[i], ds[j]))
            used |= {i, j}
        if len(trans_pairs) == 3:
            break

    tau_vals = [abs(d1 - d2) / (d1 + d2) for _, _, _, d1, d2 in trans_pairs]
    tau_mean = float(np.mean(tau_vals)) if tau_vals else np.nan

    return {
        'mean_dist':  l0,
        'dist_std':   float(np.std(ds)),
        'sigma2':     sig2,
        'lambda':     lam,
        'tau_trans':  tau_mean,
        'cis_angles': cis12,
    }


# ---------------------------------------------------------------------------
# Ángulos inter-octaédricos B–X–B
# ---------------------------------------------------------------------------

def inter_angles(struct, octahedra, verbose=False):
    sp = struct['species']

    x_to_b = {}
    for oct in octahedra:
        for x_i, x_c in zip(oct['x_indices'], oct['x_cart']):
            x_to_b.setdefault(x_i, []).append({
                'b_idx':  oct['b_idx'],
                'b_elem': oct['b_elem'],
                'b_cart': oct['b_cart'],
                'x_cart': x_c,
            })

    angles      = []
    bridge_data = []

    for x_i, b_list in x_to_b.items():
        if len(b_list) < 2:
            continue
        for a, b in combinations(b_list, 2):
            x_cart = (a['x_cart'] + b['x_cart']) / 2.0
            ang = angle_abc(a['b_cart'], x_cart, b['b_cart'])
            angles.append(ang)
            bridge_data.append({
                'x_idx':    x_i,
                'x_elem':   sp[x_i],
                'b_a':      a['b_idx'],
                'b_b':      b['b_idx'],
                'b_cart_a': a['b_cart'],
                'b_cart_b': b['b_cart'],
                'angle':    ang,
            })
            if verbose:
                print(f"    {a['b_elem']}[{a['b_idx']}]–"
                      f"{sp[x_i]}[{x_i}]–"
                      f"{b['b_elem']}[{b['b_idx']}] = {ang:.2f}°")

    return np.array(angles), bridge_data


# ---------------------------------------------------------------------------
# ICG corregido por eje cristalográfico
# ---------------------------------------------------------------------------

def compute_ICG(angles, bridge_data, lattice):
    """
    ICG corregido: separa puentes B–X–B por eje cristalográfico y
    calcula la coherencia dentro de cada eje para no penalizar la
    anisotropía axial legítima (e.g. Pbnm).

    ICG_eje  = 1 - σ(θ_eje) / θ̄_eje
    ICG_corr = media(ICG_a, ICG_b, ICG_c)
    """
    nan_result = {
        'ICG_raw': np.nan, 'ICG_corr': np.nan,
        'mean_angle': np.nan, 'std_angle': np.nan,
        'tilting_mean': np.nan, 'n_bridges': 0,
        'min_angle': np.nan, 'max_angle': np.nan,
        'por_eje': {}, 'nivel': '—',
    }

    if len(angles) == 0:
        return nan_result

    mean_all = float(np.mean(angles))
    std_all  = float(np.std(angles, ddof=1)) if len(angles) > 1 else 0.0
    icg_raw  = float(np.clip(1.0 - std_all / mean_all, 0.0, 1.0))

    ejes_vec = {
        'a': lattice[0] / np.linalg.norm(lattice[0]),
        'b': lattice[1] / np.linalg.norm(lattice[1]),
        'c': lattice[2] / np.linalg.norm(lattice[2]),
    }

    angulos_por_eje = {'a': [], 'b': [], 'c': []}

    for bd in bridge_data:
        vec_bb = bd['b_cart_a'] - bd['b_cart_b']
        norm   = np.linalg.norm(vec_bb)
        if norm < 1e-6:
            continue
        vec_bb /= norm
        proy = {e: abs(np.dot(vec_bb, ev)) for e, ev in ejes_vec.items()}
        eje_dominante = max(proy, key=proy.get)
        angulos_por_eje[eje_dominante].append(bd['angle'])

    icg_por_eje = {}
    icg_valores = []

    for eje, angs in angulos_por_eje.items():
        if not angs:
            continue
        m = float(np.mean(angs))
        s = float(np.std(angs, ddof=1)) if len(angs) > 1 else 0.0
        icg_e = float(np.clip(1.0 - s / m, 0.0, 1.0))
        icg_por_eje[eje] = {
            'n':       len(angs),
            'mean':    round(m, 3),
            'std':     round(s, 3),
            'tilting': round(180.0 - m, 3),
            'ICG':     round(icg_e, 4),
        }
        icg_valores.append(icg_e)

    icg_corr = float(np.mean(icg_valores)) if icg_valores else np.nan

    nivel = ("Alta coherencia"    if icg_corr >= 0.97 else
             "Coherencia moderada" if icg_corr >= 0.92 else
             "Baja coherencia")

    return {
        'ICG_raw':      round(icg_raw, 4),
        'ICG_corr':     round(icg_corr, 4),
        'mean_angle':   round(mean_all, 3),
        'std_angle':    round(std_all, 3),
        'tilting_mean': round(180.0 - mean_all, 3),
        'n_bridges':    len(angles),
        'min_angle':    round(float(np.min(angles)), 3),
        'max_angle':    round(float(np.max(angles)), 3),
        'por_eje':      icg_por_eje,
        'nivel':        nivel,
    }


# ---------------------------------------------------------------------------
# Análisis completo de un CONTCAR
# ---------------------------------------------------------------------------

def analyze(filepath, verbose=False):
    name = os.path.basename(filepath)
    print(f"\n{'='*62}")
    print(f"  {name}")
    print(f"{'='*62}")

    struct = read_contcar(filepath)
    lat    = struct['lattice']
    print(f"  Título: {struct['title']}")
    a = np.linalg.norm(lat[0])
    b = np.linalg.norm(lat[1])
    c = np.linalg.norm(lat[2])
    print(f"  Celda: a={a:.4f} b={b:.4f} c={c:.4f} Å")

    octahedra = find_octahedra(struct, verbose=True)

    intra     = [intra_metrics(o) for o in octahedra]
    mean_sig2 = float(np.mean([m['sigma2']    for m in intra]))
    mean_lam  = float(np.mean([m['lambda']    for m in intra]))
    mean_dist = float(np.mean([m['mean_dist'] for m in intra]))
    mean_tau  = float(np.nanmean([m['tau_trans'] for m in intra]))
    mean_dstd = float(np.mean([m['dist_std']  for m in intra]))

    angles, bridges = inter_angles(struct, octahedra, verbose=verbose)
    icg = compute_ICG(angles, bridges, lat)

    b_label = '/'.join(struct['B_elem'])
    x_label = '/'.join(struct['X_elem'])

    print(f"\n  ── INTRA-OCTAÉDRICO ({b_label}X₆) ─────────────────────")
    print(f"     d̄({b_label}–{x_label})    = {mean_dist:.4f} Å")
    print(f"     σ(d)              = {mean_dstd:.4f} Å")
    print(f"     σ²  (var. angular)= {mean_sig2:.4f} deg²   [LOCAL]")
    print(f"     λ   (elong. cuad) = {mean_lam:.6f}         [LOCAL]")
    print(f"     τ   (asim. trans) = {mean_tau:.6f}         [LOCAL]")

    print(f"\n  ── INTER-OCTAÉDRICO B–X–B ──────────────────────────────")
    print(f"     Puentes totales   : {icg['n_bridges']}")
    print(f"     θ̄  (todos los ej.)= {icg['mean_angle']:.3f}°")
    print(f"     σ(θ) global       = {icg['std_angle']:.3f}°  "
          f"[mezcla anisotropía + incoherencia]")
    print(f"     Tilting medio     = {icg['tilting_mean']:.3f}°")
    print(f"     Rango             = [{icg['min_angle']:.1f}° , {icg['max_angle']:.1f}°]")

    print(f"\n  ── ICG POR EJE CRISTALOGRÁFICO ─────────────────────────")
    for eje, v in icg['por_eje'].items():
        print(f"     eje {eje}: n={v['n']:>2}  "
              f"θ̄={v['mean']:.2f}°  "
              f"σ={v['std']:.2f}°  "
              f"tilt={v['tilting']:.2f}°  "
              f"ICG={v['ICG']:.4f}")

    print(f"\n  ICG_raw  (sin corrección) = {icg['ICG_raw']:.4f}  "
          f"← penaliza anisotropía legítima")
    print(f"  *** ICG_corr (corregido)  = {icg['ICG_corr']:.4f}  "
          f"{icg['nivel']} ***")

    return {
        'nombre':    name,
        'titulo':    struct['title'],
        'B_site':    b_label,
        'X_site':    x_label,
        'n_B':       len(octahedra),
        'a_ang':     round(a, 4),
        'b_ang':     round(b, 4),
        'c_ang':     round(c, 4),
        'd_BX':      round(mean_dist, 4),
        'sigma2':    round(mean_sig2, 4),
        'lambda':    round(mean_lam, 6),
        'tau_trans': round(mean_tau, 6),
        'n_bridges': icg['n_bridges'],
        'theta_mean': icg['mean_angle'],
        'theta_std':  icg['std_angle'],
        'tilting':    icg['tilting_mean'],
        'theta_min':  icg['min_angle'],
        'theta_max':  icg['max_angle'],
        'ICG_raw':    icg['ICG_raw'],
        'ICG_corr':   icg['ICG_corr'],
        'nivel':      icg['nivel'],
        'ICG_a':      icg['por_eje'].get('a', {}).get('ICG', np.nan),
        'ICG_b':      icg['por_eje'].get('b', {}).get('ICG', np.nan),
        'ICG_c':      icg['por_eje'].get('c', {}).get('ICG', np.nan),
        'tilt_a':     icg['por_eje'].get('a', {}).get('tilting', np.nan),
        'tilt_b':     icg['por_eje'].get('b', {}).get('tilting', np.nan),
        'tilt_c':     icg['por_eje'].get('c', {}).get('tilting', np.nan),
        '_angles':    angles,
        '_bridges':   bridges,
        '_intra':     intra,
        '_struct':    struct,
        '_octahedra': octahedra,
        '_icg_data':  icg,
    }


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def plot_histogramas(resultados, outfile='angulos_por_eje.png'):
    n = len(resultados)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols,
                             figsize=(6 * cols, 4.5 * rows),
                             squeeze=False)
    colores_eje = {'a': '#E74C3C', 'b': '#2ECC71', 'c': '#3498DB'}

    for idx, r in enumerate(sorted(resultados,
                                   key=lambda x: x['ICG_corr'],
                                   reverse=True)):
        ax      = axes[idx // cols][idx % cols]
        bridges = r['_bridges']
        lat     = r['_struct']['lattice']
        b_x     = f"{r['B_site']}–{r['X_site']}–{r['B_site']}"

        ejes_vec = {
            'a': lat[0] / np.linalg.norm(lat[0]),
            'b': lat[1] / np.linalg.norm(lat[1]),
            'c': lat[2] / np.linalg.norm(lat[2]),
        }
        angs_por_eje = {'a': [], 'b': [], 'c': []}
        for bd in bridges:
            vec  = bd['b_cart_a'] - bd['b_cart_b']
            norm = np.linalg.norm(vec)
            if norm < 1e-6:
                continue
            vec /= norm
            proy = {e: abs(np.dot(vec, ev)) for e, ev in ejes_vec.items()}
            eje  = max(proy, key=proy.get)
            angs_por_eje[eje].append(bd['angle'])

        for eje, angs in angs_por_eje.items():
            if angs:
                ax.hist(angs, bins=8, alpha=0.7,
                        color=colores_eje[eje],
                        edgecolor='white',
                        label=f"eje {eje}  "
                              f"θ̄={np.mean(angs):.1f}°  "
                              f"ICG={r[f'ICG_{eje}']:.3f}")

        ax.axvline(180, color='gray', lw=1.2, ls='--', label="180° ideal")
        ax.set_xlabel(f"Ángulo {b_x} (°)", fontsize=10)
        ax.set_ylabel("Frecuencia", fontsize=10)
        ax.set_title(
            f"{r['nombre']}\n"
            f"ICG_raw={r['ICG_raw']:.4f}  ICG_corr={r['ICG_corr']:.4f}",
            fontsize=10)
        ax.legend(fontsize=7)

    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    plt.suptitle(
        "Ángulos inter-octaédricos B–X–B por eje cristalográfico\n"
        "La dispersión dentro de cada eje = incoherencia real",
        fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ {outfile}")


def plot_icg_vs_sigma2(resultados, outfile='ICG_corr_vs_sigma2.png'):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    for r in resultados:
        ax.scatter(r['ICG_raw'], r['ICG_corr'], s=130, zorder=5)
        ax.annotate(r['nombre'],
                    (r['ICG_raw'], r['ICG_corr']),
                    textcoords="offset points",
                    xytext=(6, 4), fontsize=8)
    lims = [0.7, 1.01]
    ax.plot(lims, lims, 'k--', lw=1, alpha=0.4, label="ICG_raw = ICG_corr")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("ICG_raw  (sin corrección axial)", fontsize=11)
    ax.set_ylabel("ICG_corr (corregido por eje)", fontsize=11)
    ax.set_title("Corrección axial del ICG\nPuntos sobre la diagonal: "
                 "anisotropía legítima penalizada", fontsize=10)
    ax.legend(fontsize=9)

    ax2 = axes[1]
    for r in resultados:
        ax2.scatter(r['sigma2'], r['ICG_corr'], s=130, zorder=5)
        ax2.annotate(r['nombre'],
                     (r['sigma2'], r['ICG_corr']),
                     textcoords="offset points",
                     xytext=(6, 4), fontsize=8)
    ax2.axhline(0.97, color='green',  lw=1, ls='--', alpha=0.6,
                label="ICG_corr = 0.97")
    ax2.axhline(0.92, color='orange', lw=1, ls='--', alpha=0.6,
                label="ICG_corr = 0.92")
    ax2.set_xlabel("σ²  [deg²]  — métrica LOCAL", fontsize=11)
    ax2.set_ylabel("ICG_corr — coherencia GLOBAL", fontsize=11)
    ax2.set_title("σ² vs ICG_corr\nOctaedro regular ≠ red globalmente coherente",
                  fontsize=10)
    ax2.set_ylim(0.7, 1.05)
    ax2.legend(fontsize=9)

    plt.suptitle("Argumento central: local ≠ global", fontsize=13)
    plt.tight_layout()
    plt.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ {outfile}")


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

CSV_KEYS = [
    'nombre', 'titulo', 'B_site', 'X_site', 'n_B',
    'a_ang', 'b_ang', 'c_ang',
    'd_BX', 'sigma2', 'lambda', 'tau_trans',
    'n_bridges', 'theta_mean', 'theta_std',
    'tilting', 'theta_min', 'theta_max',
    'ICG_raw', 'ICG_corr',
    'ICG_a', 'ICG_b', 'ICG_c',
    'tilt_a', 'tilt_b', 'tilt_c',
    'nivel',
]


def export_csv(resultados, outfile='resultados_ICG.csv'):
    with open(outfile, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_KEYS)
        w.writeheader()
        for r in resultados:
            w.writerow({k: r[k] for k in CSV_KEYS})
    print(f"✓ CSV guardado: {outfile}")


# ---------------------------------------------------------------------------
# Resumen en consola
# ---------------------------------------------------------------------------

def print_resumen(resultados):
    print(f"\n\n{'='*75}")
    print("RESUMEN  (ordenado por ICG_corr)")
    print(f"{'='*75}")
    print(f"{'Archivo':<22} {'B':>4} {'X':>2} "
          f"{'ICG_raw':>8} {'ICG_corr':>9} "
          f"{'ICG_a':>7} {'ICG_b':>7} {'ICG_c':>7} "
          f"{'σ²':>7}")
    print("-" * 75)
    for r in sorted(resultados, key=lambda x: x['ICG_corr'], reverse=True):
        print(f"{r['nombre']:<22} {r['B_site']:>4} {r['X_site']:>2} "
              f"{r['ICG_raw']:>8.4f} {r['ICG_corr']:>9.4f} "
              f"{r['ICG_a']:>7.4f} {r['ICG_b']:>7.4f} {r['ICG_c']:>7.4f} "
              f"{r['sigma2']:>7.2f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def collect_files(args):
    files = list(args.files)
    if args.dir:
        for entry in sorted(os.listdir(args.dir)):
            path = os.path.join(args.dir, entry)
            if os.path.isfile(path):
                files.append(path)
    return files


def main():
    parser = argparse.ArgumentParser(
        description="Calcula el Índice de Coherencia Estructural (ICG) "
                    "para perovskitas ABX3 a partir de archivos CONTCAR/POSCAR.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('files', nargs='*', metavar='CONTCAR',
                        help="Archivos CONTCAR/POSCAR a analizar")
    parser.add_argument('--dir', metavar='DIR',
                        help="Directorio con archivos CONTCAR/POSCAR")
    parser.add_argument('--csv', default='resultados_ICG.csv',
                        metavar='FILE', help="Nombre del CSV de salida")
    parser.add_argument('--verbose', '-v', action='store_true',
                        help="Imprime ángulos B–X–B individuales")
    parser.add_argument('--no-plots', action='store_true',
                        help="Omite la generación de figuras")
    args = parser.parse_args()

    filepaths = collect_files(args)
    if not filepaths:
        parser.error("Proporciona al menos un archivo CONTCAR o usa --dir.")

    resultados = []
    for fp in filepaths:
        try:
            r = analyze(fp, verbose=args.verbose)
            resultados.append(r)
        except Exception as e:
            print(f"\n⚠ Error en {fp}: {e}", file=sys.stderr)

    if not resultados:
        print("No se obtuvo ningún resultado.", file=sys.stderr)
        sys.exit(1)

    print_resumen(resultados)
    export_csv(resultados, outfile=args.csv)

    if not args.no_plots:
        plot_histogramas(resultados)
        if len(resultados) >= 2:
            plot_icg_vs_sigma2(resultados)
        else:
            print("(Se necesitan ≥2 estructuras para la figura comparativa)")


if __name__ == '__main__':
    main()
