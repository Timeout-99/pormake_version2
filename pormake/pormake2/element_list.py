import numpy as np
from ase.data import vdw_radii, atomic_numbers

# 너가 위에서 찾은 원소들 (X는 더미라 일단 뺌)
SYMBOLS = [
    'Ag', 'Al', 'B', 'Ba', 'Be', 'Bi', 'Br', 'C', 'Ca', 'Cd', 'Ce', 'Cl', 'Co',
    'Cr', 'Cs', 'Cu', 'Dy', 'Er', 'Eu', 'F', 'Fe', 'Ga', 'Gd', 'Ge', 'H', 'Hf',
    'Ho', 'I', 'In', 'Ir', 'K', 'La', 'Li', 'Lu', 'Mg', 'Mn', 'Mo', 'N', 'Na',
    'Nd', 'Ni', 'O', 'P', 'Pd', 'Pr', 'Pt', 'Rh', 'S', 'Sc', 'Se', 'Si', 'Sm',
    'Sn', 'Tb', 'Ti', 'Tm', 'U', 'W', 'Y', 'Yb', 'Zn', 'Zr',
]

def build_vdw_table(symbols, default=1.7):
    table = {}
    nan_symbols = []

    for sym in symbols:
        try:
            Z = atomic_numbers[sym]
            r = vdw_radii[Z]
            if np.isnan(r):
                # NaN이면 default 값으로 채우기
                r = default
                nan_symbols.append(sym)
            table[sym] = float(r)
        except Exception as e:
            print("Warning: cannot get vdW radius for %s: %s" % (sym, e))

    return table, nan_symbols


if __name__ == "__main__":
    vdw_table, nan_syms = build_vdw_table(SYMBOLS, default=1.7)

    print("NaN 이라 default(1.7 Å)를 쓴 원소들:", nan_syms)
    print()
    print("VDW_TABLE = {")
    for sym in sorted(vdw_table.keys()):
        print("    '%s': %.3f," % (sym, vdw_table[sym]))
    # X는 더미라 수동으로 추가
    print("    'X': 0.0,  # dummy connection point")
    print("}")
