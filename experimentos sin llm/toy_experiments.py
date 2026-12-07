# -*- coding: utf-8 -*-
"""toy_experiments.py

Experimentos simbólicos y de EDO (Secciones 5.2 y 5.3 del informe: Experiments 1 & 2).
Genera `toy_deviation.pdf`.
"""

import numpy as np, sympy as sp
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# --- 1. Estilo limpio tipo publicación científica ---
plt.rcParams.update({
    'font.size': 9, 'mathtext.fontset': 'stix', 'font.family': 'STIXGeneral',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8
})

x, y = sp.symbols('x y'); X = [x, y]

def christoffel(g):                          # Símbolos de Christoffel Gamma^k_ij (Ec. 2 de Dai et al.)
    gi = g.inv()
    return [[[sum(gi[k,l]*(sp.diff(g[j,l],X[i]) + sp.diff(g[i,l],X[j]) - sp.diff(g[i,j],X[l])) for l in range(2))/2
              for j in range(2)] for i in range(2)] for k in range(2)]

def residual(g, v):                          # Residuo geodésico: nabla_v v - sigma v
    G, v = christoffel(g), sp.Matrix(v)
    acc = sp.Matrix([sum(G[k][i][j]*v[i]*v[j] for i in range(2) for j in range(2)) for k in range(2)])
    return sp.simplify(acc - (v.T*g*acc)[0] / (v.T*g*v)[0] * v)

g1 = sp.diag(1, sp.exp(2*sp.sin(2*sp.pi*x)*sp.sin(sp.pi*y)))           # 1 campo observado (e1)
g2 = sp.diag(sp.exp(2*sp.sin(2*sp.pi*x)), sp.exp(2*sp.sin(2*sp.pi*y))) # 2 campos cruzados (e1, e2)
ctrl = sp.diag(sp.exp(2*sp.sin(sp.pi*y)), 1)                           # control: g11 depende de y
print("Residuos:", residual(g1,[1,0]).T, residual(g2,[1,0]).T, residual(g2,[0,1]).T, residual(ctrl,[1,0]).T)

def shoot(G, alpha, x_end=0.4):              # Disparo geodésico desde (0.1, 0.5) hasta x = x_end
    f = lambda t, s: [s[2], s[3]] + [-sum(G(s[0],s[1])[k][i][j]*s[2+i]*s[2+j] for i in range(2) for j in range(2)) for k in range(2)]
    hit = lambda t, s: s[0] - x_end; hit.terminal = True
    return solve_ivp(f, [0, 5], [0.1, 0.5, np.cos(alpha), np.sin(alpha)], events=hit, max_step=0.005, rtol=1e-9)

# --- 2. Figura 2x2 ---
fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4))
(ax1, ax2), (ax3, ax4) = axes
c_eucl, c_1f, c_2f = '#222222', '#486581', '#2a8c82'
x_end, fan = 0.4, np.deg2rad([-25, -12.5, 0, 12.5, 25])
xs = np.linspace(0.1, x_end, 60)
G1, G2 = sp.lambdify((x, y), christoffel(g1)), sp.lambdify((x, y), christoffel(g2))

# Panel (a): Bolas unidad de g1 + geodésicas
for xi in np.linspace(0.06, 0.44, 8):
    for yi in np.linspace(0.24, 0.76, 8):
        b_val = np.exp(2*sp.sin(2*np.pi*xi)*np.sin(np.pi*yi))
        ax1.add_patch(Ellipse((xi, yi), width=0.036, height=0.036/np.sqrt(b_val),
                              fc='#dce6f2', ec='#7b9acc', lw=0.6, zorder=1))

for i, a in enumerate(fan):
    ax1.plot(xs, 0.5 + (xs - 0.1)*np.tan(a), '--', color=c_eucl, lw=1.0, zorder=3,
             label='Euclidean ($g=I$)' if i == 0 else None)
    sol = shoot(G1, a, x_end)
    ax1.plot(sol.y[0], sol.y[1], color=c_1f, lw=1.6, zorder=4,
             label='one field ($g_1$)' if i == 0 else None)

ax1.plot(0.1, 0.5, '*', color=c_eucl, ms=7, zorder=5)
ax1.set(xlim=(0.03, 0.47), ylim=(0.20, 0.80), xlabel='$x$', ylabel='$y$', title='(a) One field: unit balls of $g_1$ & geodesics')
ax1.legend(frameon=False, fontsize=8, loc='upper left')

# Panel (b): Bolas unidad de g2 + geodésicas (incluyendo e2 vertical)
for xi in np.linspace(0.06, 0.44, 8):
    for yi in np.linspace(0.24, 0.76, 8):
        a_val = np.exp(2*np.sin(2*sp.pi*xi))
        b_val = np.exp(2*sp.sin(2*sp.pi*yi))
        ax2.add_patch(Ellipse((xi, yi), width=0.024/np.sqrt(a_val), height=0.024/np.sqrt(b_val),
                              fc='#d5edea', ec='#6ab5ad', lw=0.6, zorder=1))

ax2.plot([0.1, 0.1], [0.22, 0.78], '-', color=c_2f, lw=1.3, alpha=0.8, zorder=3) # geodésica observada e2
ax2.plot([0.1, 0.1], [0.22, 0.78], '--', color=c_eucl, lw=1.0, zorder=4)
for i, a in enumerate(fan):
    ax2.plot(xs, 0.5 + (xs - 0.1)*np.tan(a), '--', color=c_eucl, lw=1.0, zorder=3,
             label='Euclidean ($g=I$)' if i == 0 else None)
    sol = shoot(G2, a, x_end)
    ax2.plot(sol.y[0], sol.y[1], color=c_2f, lw=1.6, zorder=4,
             label='two fields ($g_2$)' if i == 0 else None)

ax2.plot(0.1, 0.5, '*', color=c_eucl, ms=7, zorder=5)
ax2.set(xlim=(0.03, 0.47), ylim=(0.20, 0.80), xlabel='$x$', ylabel='$y$', title='(b) Two fields: unit balls of $g_2$ & geodesics')
ax2.legend(frameon=False, fontsize=8, loc='upper left')

# Panel (c): Comparación directa de trayectorias hasta x = 0.4
for i, a in enumerate(np.deg2rad([-25, 0, 25])):
    ax3.plot(xs, 0.5 + (xs - 0.1)*np.tan(a), '--', color=c_eucl, lw=1.0, label='Euclidean' if i == 0 else None)
    s1, s2 = shoot(G1, a, x_end), shoot(G2, a, x_end)
    ax3.plot(s1.y[0], s1.y[1], color=c_1f, lw=1.6, label='one field ($g_1$)' if i == 0 else None)
    ax3.plot(s2.y[0], s2.y[1], color=c_2f, lw=1.6, label='two fields ($g_2$)' if i == 0 else None)

ax3.axvline(x_end, color='#888888', ls=':', lw=1.0)
ax3.plot(0.1, 0.5, '*', color=c_eucl, ms=7, zorder=5)
ax3.set(xlim=(0.08, 0.43), ylim=(0.25, 0.78), xlabel='$x$', ylabel='$y$', title='(c) Trajectory comparison up to $x=0.4$')
ax3.legend(frameon=False, fontsize=8, loc='upper left')

# Panel (d): Separación vertical en x = 0.4 frente al ángulo inicial
angles_deg = np.linspace(0, 25, 11)
for G, name, col in ((G1, 'one field ($g_1$)', c_1f), (G2, 'two fields ($g_2$)', c_2f)):
    gaps = [abs(shoot(G, np.deg2rad(a), x_end).y_events[0][0][1] - (0.5 + (x_end - 0.1)*np.tan(np.deg2rad(a))))
            for a in angles_deg]
    ax4.plot(angles_deg, gaps, 'o-', color=col, lw=1.6, ms=4, label=name)
    ax4.fill_between(angles_deg, 0, gaps, color=col, alpha=0.08)

ax4.set(xlabel='initial angle to $e_1$ (deg)', ylabel=f'height gap at $x={x_end}$', title='(d) Deviation vs. launch angle')
ax4.grid(axis='y', ls='--', alpha=0.35)
ax4.legend(frameon=False, fontsize=8, loc='upper left')

plt.tight_layout()
plt.savefig('toy_deviation.pdf', bbox_inches='tight')
plt.show()
