from sympy import symbols, cos, sin, Matrix, sqrt, Max, simplify, lambdify
import numpy as np
import dill

# --- Parametri DH ---
l = np.array([4.5, 4.8, 3.4, 7.0])  # Lunghezze dei link
d = np.array([0.0, 5.4, 0.0, 0.0])  # Offset lungo z
alpha = np.array([np.pi/2, -np.pi/2, np.pi/2, -np.pi/2, 0.0])  # Angoli DH

# --- Variabili simboliche dei giunti ---
q1, q2, q3, q4 = symbols('q1 q2 q3 q4', real=True)
Q = Matrix([q1, q2, q3, q4])

# --- Variabili simboliche per l'ostacolo ---
ox, oy, oz = symbols('ox oy oz', real=True)
obst = Matrix([ox, oy, oz])

# --- Funzione DH simbolica ---
def trasf_DH_sym(d, a, alpha, theta):
    return Matrix([
        [cos(theta), -sin(theta)*cos(alpha), sin(theta)*sin(alpha), a*cos(theta)],
        [sin(theta),  cos(theta)*cos(alpha), -cos(theta)*sin(alpha), a*sin(theta)],
        [0,           sin(alpha),             cos(alpha),             d],
        [0,           0,                      0,                      1]
    ])

# --- Nuova catena cinematica fino al giunto 3 ---
T00  = trasf_DH_sym(0,     0,     alpha[0], 0)
T01b  = trasf_DH_sym(d[0],  l[0],  alpha[1], q1)
T12Int  = trasf_DH_sym(0,     l[1],  0,        q2)
T12 = trasf_DH_sym(d[1],  0,     alpha[2], 0)
T23  = trasf_DH_sym(d[2],  l[2],  alpha[2], q3)

T03 = T00 * T01b * T12Int * T12 * T23

# --- Posizione simbolica del giunto 3 ---
p3 = Matrix([T03[0, 3], T03[1, 3], T03[2, 3]])

# --- Distanza Euclidea tra giunto 3 e ostacolo ---
distanza_j3 = sqrt((p3[0] - ox)**2 + (p3[1] - oy)**2 + (p3[2] - oz)**2)

# --- Funzione di costo: distanza o Max(0, distanza) ---
w3 = Max(0, distanza_j3)

# --- Derivate simboliche della funzione w rispetto a ciascun qᵢ ---
W3_q = [simplify(w3.diff(qi)) for qi in Q]
print (W3_q)

# --- Conversione in funzione numerica: accetta q1..q4 e ox, oy, oz ---
W3_q_numpy = lambdify((q1, q2, q3, q4, ox, oy, oz), W3_q, 'numpy')


# --- Salvataggio su file ---
with open('Funzionale.pkl', 'wb') as f:
    dill.dump(W3_q_numpy, f)

print("✔️ Nuova funzione W3_q_numpy salvata correttamente.")




