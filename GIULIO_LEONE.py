# Importazione delle librerie necessarie
import numpy as np
import matplotlib.pyplot as plt
import pandas as pandas_lib

# Funzione per calcolare la matrice di trasformazione omogenea secondo la convenzione di Denavit-Hartenberg
def DH_computation(d, a, alpha, theta):
    """
    Calcola la matrice di trasformazione omogenea a partire dai parametri DH.
    Parametri:
        d     : offset lungo z (m)
        a     : lunghezza del link lungo x (m)
        alpha : angolo tra z_i-1 e z_i intorno all'asse x (rad)
        theta : angolo tra x_i-1 e x_i intorno all'asse z (rad)
    Restituisce:
        T     : matrice di trasformazione omogenea 4x4
    """
    T = np.array([[np.cos(theta), -np.sin(theta)*np.cos(alpha),  np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
                  [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
                  [0,              np.sin(alpha),                np.cos(alpha),               d],
                  [0,              0,                            0,                           1]])
    return T

# Funzione per estrarre la posizione e il quaternione unitario dalla matrice di trasformazione
def EE_pose(T, tol=1e-10):
    """
    Estrae la posizione e il quaternione unitario dalla matrice di trasformazione omogenea.
    Parametri:
        T   : matrice di trasformazione omogenea 4x4
        tol : soglia per annullare piccoli errori numerici
    Restituisce:
        x   : vettore posizione (3,)
        Q   : quaternione unitario (4,) [parte scalare + parte vettoriale]
    """
    x = np.where(np.abs(T[0:3, 3]) < tol, 0, T[0:3, 3])

    return x

# --- Parametri DH  ---
# Lunghezze e parametri DH dei link in cm
l1, l2, l3, l4 = 4.5, 4.8, 3.4, 7
a1, a2, a3, a4 = l1, l2, l3, l4
alpha0, alpha1, alpha2, alpha3, alpha4 = np.pi/2, -np.pi/2, np.pi/2, -np.pi/2, 0
d1, d2, d3, d4 = 0.0, 5.4, 0.0, 0.0

# Configurazione iniziale dei giunti
q0 = [0, 0, 0, 0]

# Calcolo delle matrici di trasformazione omogenea
T0B     = DH_computation(0, 0, alpha0, 0)
TB1b     = DH_computation(d1, a1, alpha1, q0[0])
T12     = DH_computation(0, a2, 0, q0[1])
T22    = DH_computation(d2, 0, alpha2, 0)  # traslazione lungo z
T23     = DH_computation(d3, a3, alpha3, q0[2])
T34     = DH_computation(d4, a4, alpha4, q0[3])

# --- Composizione delle trasformazioni ---
T01     = np.matmul(T0B, TB1b)
T02p     = np.matmul(T01, T12)
T02    = np.matmul(T02p, T22)
T03     = np.matmul(T02, T23)
T04     = np.matmul(T03, T34)

# Estrazione delle posizioni 
p0 = EE_pose(T0B)
p1 = EE_pose(T01)
pint = EE_pose(T02p)
p2 = EE_pose(T02)
p3 = EE_pose(T03)
p_ee = EE_pose(T04)
print("La posa dell'end effector è:", p_ee)

# --- Visualizzazione del robot in configurazione iniziale ---
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

# Plot dei link
ax.plot([0, p1[0]],       [0, p1[1]],       [0, p1[2]],       'r-', lw=3, label='Link 1')
ax.plot([p1[0], pint[0]],   [p1[1], pint[1]],   [p1[2], pint[2]],   'b-', lw=3, label='Link 2')
ax.plot([pint[0], p2[0]], [pint[1], p2[1]], [pint[2], p2[2]], 'b-', lw=3)
ax.plot([p2[0], p3[0]], [p2[1], p3[1]], [p2[2], p3[2]], 'g-', lw=3, label='Link 3')
ax.plot([p3[0], p_ee[0]], [p3[1], p_ee[1]], [p3[2], p_ee[2]], 'm-', lw=3, label='Link 4')

# Plot dei giunti
ax.scatter([0, p1[0], p2[0], p3[0], p_ee[0]],
           [0, p1[1], p2[1], p3[1], p_ee[1]],
           [0, p1[2], p2[2], p3[2], p_ee[2]],
           color='black', s=50)

# Impostazioni grafiche
lim = l1 + l2 + l3 + l4
ax.set_xlim([-lim, lim])
ax.set_ylim([-lim, lim])
ax.set_zlim([-lim/2, lim])
ax.set_xlabel('X [cm]')
ax.set_ylabel('Y [cm]')
ax.set_zlabel('Z [cm]')
ax.set_title('Robot in configurazione iniziale')
ax.legend()
ax.grid()
plt.show()







# ------------------------------------------------------------------------------------
# --- SPAZIO DI LAVORO ---
# ------------------------------------------------------------------------------------

# Lista per memorizzare le posizioni raggiungibili
workspace = []

# Definizione dei range per ogni giunto
for q1 in np.linspace(np.radians(-38.4), np.radians(55.4), 15): # Consideriamo la ruota
    for q2 in np.linspace(np.radians(-78), np.radians(111), 15):
        for q3 in np.linspace(np.radians(-172), np.radians(153), 15):
            for q4 in np.linspace(np.radians(-360), np.radians(360), 15):


                # Calcolo delle matrici di trasformazione omogenea
                T0B_i     = DH_computation(0, 0, alpha0, 0)
                TB1_i     = DH_computation(d1, a1, alpha1, q1)
                T12_i     = DH_computation(0, a2, 0, q2)
                T22p_i    = DH_computation(d2, 0, alpha2, 0)  # traslazione lungo z
                T23_i     = DH_computation(d3, a3, alpha3, q2)
                T34_i     = DH_computation(d4, a4, alpha4, q3)

                # --- Composizione delle trasformazioni con np.matmul ---
                T01_i     = np.matmul(T0B_i, TB1_i)
                T02_i     = np.matmul(T01_i, T12_i)
                T02p_i    = np.matmul(T02_i, T22p_i)
                T03_i     = np.matmul(T02p_i, T23_i)
                T04_i     = np.matmul(T03_i, T34_i)

                # Estrazione posizione dell’end-effector
                pos = EE_pose(T04_i)
                workspace.append(pos)

# Conversione in array NumPy per il plot
workspace = np.array(workspace)







#####
# Funzione per verificare se la traiettoria è all'interno dello spazio di lavoro, con una certa tolleranza (1.2 cm)
def verifica_traiettoria(traj_points, workspace, tolleranza=1.2):
    risultati = []
    for i, punto in enumerate(traj_points):
        distanza = np.linalg.norm(workspace - punto, axis=1)
        if np.any(distanza < tolleranza):
            risultati.append(True)
        else:
            print(f"Punto {i} della traiettoria è fuori dal workspace: {punto}")
            risultati.append(False)
    return all(risultati)
#####






# --- Visualizzazione dello spazio di lavoro e configurazione iniziale ---
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')

# Plot dello spazio di lavoro
ax.scatter(workspace[:, 0], workspace[:, 1], workspace[:, 2],
           color=[1.0, 0.4, 0.0], marker='*', s=15, label='Spazio di lavoro')

# Plot configurazione iniziale del robot
ax.plot([0, p1[0]],        [0, p1[1]],        [0, p1[2]],        lw=4, color='cyan')
ax.plot([p1[0], pint[0]],    [p1[1], pint[1]],    [p1[2], pint[2]],    lw=4, color='blue')
ax.plot([pint[0], p2[0]],  [pint[1], p2[1]],  [pint[2], p2[2]],  lw=4, color='blue')
ax.plot([p2[0], p3[0]],  [p2[1], p3[1]],  [p2[2], p3[2]],  lw=4, color='green')
ax.plot([p3[0], p_ee[0]],  [p3[1], p_ee[1]],  [p3[2], p_ee[2]],  lw=4, color='violet')

# Plot dei giunti
ax.scatter([0, p1[0], p2[0], p3[0], p_ee[0]],
           [0, p1[1], p2[1], p3[1], p_ee[1]],
           [0, p1[2], p2[2], p3[2], p_ee[2]],
           color='black', s=50)

# Impostazioni del grafico
ax.set_xlabel('X [cm]', fontsize=11)
ax.set_ylabel('Y [cm]', fontsize=11)
ax.set_zlabel('Z [cm]', fontsize=11)
ax.set_title('Spazio di lavoro e configurazione iniziale')
ax.legend()
ax.grid()

plt.show()

# Salvo in un file excel i PUNTI DELLO SPAZIO DI LAVORO
# Converti l'array workspace in un DataFrame
df_workspace = pandas_lib.DataFrame(workspace, columns=['X [cm]', 'Y [cm]', 'Z [cm]'])

# Salva in un file Excel
df_workspace.to_excel('spazio_di_lavoro.xlsx', index=False)















###################################################################################
# ---------------------------------------------------------------------------------
# PIANIFICAZIONE DI TRAIETTORIA
# ---------------------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random
import math
import dill

# Funzione per calcolare segmento rettilineo nello spazio Cartesiano
def cartesianPlanner(pi, pf, t0, tf, t):
    if t <= t0:
        pd = pi
        pdot = np.zeros(3)
    
    elif t <= tf:
        A = np.array([[t0**3, t0**2, t0, 1],
            [tf**3, tf**2, tf, 1],
            [3*t0**2, 2*t0, 1, 0],
            [3*tf**2, 2*tf, 1, 0]])

        b = np.array([[0],[np.linalg.norm(pf-pi)],[0],[0]])

        x = np.linalg.solve(A, b)

        s = x[0]*t**3+x[1]*t**2+x[2]*t+x[3]
        sdot = 3*x[0]*t**2+2*x[1]*t+x[2]
    
        
        pd = pi + s*(pf-pi)/np.linalg.norm(pf-pi)
        pdot = sdot*(pf-pi)/np.linalg.norm(pf-pi)

    elif t > tf:
        pd = pf
        pdot = np.zeros(3)

    return pd, pdot


if __name__ == '__main__':


    # Pianificare un segmento rettilineo 

    t0=0
    tf=10
    t01=11
    tf1=21

    # Questi punti sono stati presi dall'insieme dei punti dello spazio di lavoro presenti nel file excel spazio_di_lavoro.xlsx

    pa = T04[:3, 3]

    pb=np.array([19.33530425153824, 0.2656621811686524, 6.410263563927046])  
    pc=np.array([19.43342023263939, -0.36400670549894, 6.55292160405285])


    time=np.arange(t0,tf1,0.1)

    pd=np.zeros((len(time),3))  # Nello spazio operativo la posizione è definita su 3 dimensioni
    pddot=np.zeros((len(time),3))

    for i in range(len(time)):
        if time[i] <= tf:  # Traiettoria dal pa al pb
            pd[i], pddot[i] = cartesianPlanner(pa, pb, t0, tf, time[i])
        elif time[i] <= tf1:  # Traiettoria dal pb al pc
            pd[i], pddot[i] = cartesianPlanner(pb, pc, t01, tf1, time[i])
    







    ######  

    # Verifica se tutti i punti della traiettoria sono nel workspace
    traj_ok = verifica_traiettoria(pd, workspace, tolleranza= 1.2)

    if traj_ok:
        print("✅ L'intera traiettoria è all'interno dello spazio di lavoro.")
    else:
        print("⚠️ Attenzione: alcuni punti della traiettoria sono all'esterno dello spazio di lavoro.")
    
    ######








    # Grafico 3D
    ax0 = plt.subplot(2, 2, (1, 3), projection="3d")
    ax0.plot(pd[:,0], pd[:,1], pd[:,2])
    ax0.plot(pa[0], pa[1], pa[2], ".", ms=15, c="r")
    ax0.plot(pb[0], pb[1], pb[2], ".", ms=15, c="b")  
    ax0.plot(pc[0], pc[1], pc[2], ".", ms=15, c="g")
    ax0.text(pa[0], pa[1], pa[2] + 0.01, "pa")
    ax0.text(pb[0], pb[1], pb[2] + 0.01, "pb")  
    ax0.text(pc[0], pc[1], pc[2] + 0.01, "pc")   
    ax0.set_xlabel("x", fontsize=15)
    ax0.set_ylabel("y", fontsize=15)
    ax0.set_zlabel("z", fontsize=15)

    # Grafico posizione nel tempo
    ax1 = plt.subplot(2, 2, 2)
    ax1.plot(time, pd[:,0], label="pdx")
    ax1.plot(time, pd[:,1], label="pdy")
    ax1.plot(time, pd[:,2], label="pdz")
    ax1.set_xlabel("time [s]", fontsize=15)
    ax1.set_ylabel("pd [cm]", fontsize=15)
    ax1.legend()

    # Grafico velocità nel tempo
    ax2 = plt.subplot(2, 2, 4)
    ax2.plot(time, pddot[:,0], label="pddotx")
    ax2.plot(time, pddot[:,1], label="pddoty")
    ax2.plot(time, pddot[:,2], label="pddotz")
    ax2.set_xlabel("time [s]", fontsize=15)
    ax2.set_ylabel("pddot [cm]", fontsize=15)
    ax2.legend()

    plt.tight_layout()
    plt.show()


    


    # ============================
    # Plot dello spazio di lavoro con traiettoria pianificata pa→pb→pc
    # ============================

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Spazio di lavoro 
    ax.scatter(workspace[:, 0], workspace[:, 1], workspace[:, 2],
            color='orange', marker='.', s=60, alpha=0.1, label='Spazio di lavoro')

    # Traiettoria pianificata (pa → pb → pc) con spessore maggiore e colore evidente
    ax.plot(pd[:, 0], pd[:, 1], pd[:, 2], color='red', lw=5, label='Traiettoria')

    # Punti chiave (pa, pb, pc) 
    ax.scatter(*pa, c='red', s=120, label='pa (inizio)', marker='o')
    ax.scatter(*pb, c='blue', s=120, label='pb (intermedio)', marker='o')
    ax.scatter(*pc, c='green', s=120, label='pc (fine)', marker='o')

    # Etichette dei punti
    ax.text(*pa + np.array([0, 0, 0.5]), 'pa', fontsize=9)
    ax.text(*pb + np.array([0, 0, 0.5]), 'pb', fontsize=9)
    ax.text(*pc + np.array([0, 0, 0.5]), 'pc', fontsize=9)

    # Impostazioni grafiche
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.set_title('Spazio di lavoro + Traiettoria pianificata')
    ax.legend(loc='upper right')
    ax.grid(True)

    plt.tight_layout()
    plt.show()



    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot dello spazio di lavoro
    ax.scatter(workspace[:, 0], workspace[:, 1], workspace[:, 2],
            color=[1.0, 0.4, 0.0], marker='*', s=100, label='Spazio di lavoro')

    # Plot della traiettoria
    ax.plot(pd[:, 0], pd[:, 1], pd[:, 2], color='red', linewidth=3, label='Traiettoria pa → pc')

    # Plot dei punti chiave
    ax.scatter(*pa, color='red', s=50, label='pa (inizio)')
    ax.scatter(*pb, color='blue', s=50, label='pb (intermedio)')
    ax.scatter(*pc, color='green', s=50, label='pc (fine)')

    # Zoom automatico attorno alla traiettoria
    margin = 2 # margine in cm
    ax.set_xlim([pd[:, 0].min() - margin, pd[:, 0].max() + margin])
    ax.set_ylim([pd[:, 1].min() - margin, pd[:, 1].max() + margin])
    ax.set_zlim([pd[:, 2].min() - margin, pd[:, 2].max() + margin])

    # Etichette dei punti
    ax.text(*pa + np.array([0, 0, 0.3]), 'pa', fontsize=9)
    ax.text(*pb + np.array([0, 0, 0.3]), 'pb', fontsize=9)
    ax.text(*pc + np.array([0, 0, 0.3]), 'pc', fontsize=9)

    # Impostazioni grafiche
    ax.set_xlabel('X [cm]')
    ax.set_ylabel('Y [cm]')
    ax.set_zlabel('Z [cm]')
    ax.set_title('Spazio di lavoro + Traiettoria pianificata')
    ax.legend(loc='upper right')
    ax.grid(True)

    plt.tight_layout()
    plt.show()


















##############################################################################
# ----------------------------------------------------------------------------
# INVERSIONE CINEMATICA
# ----------------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
import dill

# Caricamento delle funzioni da un file utilizzando dill
with open('Funzionale.pkl', 'rb') as file:
    dw_dq = dill.load(file)

print(f'Contenuto di dw_dq: {type(dw_dq)}')
if isinstance(dw_dq, list):
    print('dw_dq è una lista di funzioni.')
    dw_dq = dw_dq[0]
    print(f'La funzione selezionata è: {dw_dq}')
else:
    print('dw_dq non è una lista, è di tipo:', type(dw_dq))

# parametri utili in cm

d1, d2, d3, d4 = 0.0, 5.4, 0.0, 0.0
a1, a2, a3, a4 = 4.5, 4.8, 3.4, 7.0
alpha0, alpha1, alpha2, alpha3, alpha4 = np.pi/2, -np.pi/2, np.pi/2, -np.pi/2, 0

ostacolo = np.array([12.34, 0.12, 6.11])
print('coordinate ostacolo :', ostacolo)

#----------------------------------    funzioni    -----------------------------------------------------------------------------------------------------------------------

def DH_computation(d, a, alpha, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta)*np.cos(alpha), np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
        [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
        [0,              np.sin(alpha),               np.cos(alpha),               d],
        [0,              0,                           0,                           1]
    ])

def calculateJointPositions(q):
    T00   = DH_computation(0, 0, alpha0, 0)
    T01    = DH_computation(d1, a1, alpha1, q[0])
    T12    = DH_computation(d2, a2,  alpha2, q[1])
    T23    = DH_computation(d3, a3, alpha3, q[2])
    T34    = DH_computation(d4, a4, alpha4, q[3])

    # Composizione delle trasformazioni
    T01     = T00 @ T01
    T02     = T01 @ T12
    T03     = T02 @ T23
    T04     = T03 @ T34

    # Estrazione delle posizioni
    p0      = T00[:3, 3]
    p1      = T01[:3, 3]
    p2      = T02[:3, 3]
    p3      = T03[:3, 3]
    pe      = T04[:3, 3]

    return np.array([p0, p1, p2, p3, pe])

def Jacobian(q):
    T00    = DH_computation(0, 0, alpha0, 0)
    T01    = DH_computation(d1, a1, alpha1, q[0])
    T12    = DH_computation(d2, a2, alpha2,  q[1])
    T23    = DH_computation(d3, a3, alpha3, q[2])
    T34    = DH_computation(d4, a4, alpha4, q[3])

    T01    = T00 @ T01
    T02    = T01 @ T12
    T03    = T02 @ T23
    T04    = T03 @ T34

    z0 = T00[:3, 2]
    z1 = T01[:3, 2]
    z2 = T02[:3, 2]
    z3 = T03[:3, 2]

    p0 = T00[:3, 3]
    p1 = T01[:3, 3]
    p2 = T02[:3, 3]
    p3 = T03[:3, 3]
    pe = T04[:3, 3]

    J1 = np.cross(z0, pe - p0)
    J2 = np.cross(z1, pe - p1)
    J3 = np.cross(z2, pe - p2)
    J4 = np.cross(z3, pe - p3)

    J = np.vstack((J1, J2, J3, J4)).T
    return J


def inverseKinematics(q, xd, xddot, k, method, ka, ostacolo):

    J = Jacobian(q)

    T00 = DH_computation(0, 0, alpha0, 0)
    T01 = DH_computation(d1, a1, alpha1, q[0])
    T12 = DH_computation(d2, a2, alpha2, q[1])
    T23 = DH_computation(d3, a3, alpha3, q[2])
    T34 = DH_computation(d4, a4, alpha4, q[3])

    T01 = T00 @ T01
    T02 = T01 @ T12
    T03 = T02 @ T23
    T04 = T03 @ T34


    x_ee = T04[:3, 3]
    e = xd - x_ee
    K = k * np.eye(3)

    if method == "inverse":
        Qdot = np.matmul(np.linalg.pinv(J), xddot + np.matmul(K, e))

    elif method == 'inverse_redundant':
        P = (np.eye(4) - np.matmul(np.linalg.pinv(J), J))
        Qdot = (
            np.matmul(np.linalg.pinv(J), xddot + np.matmul(K, e)) +
            ka * np.matmul(P, dw_dq(q[0], q[1], q[2], q[3], ostacolo[0], ostacolo[1], ostacolo[2]))
        )


    return Qdot



#----------------------------------    traiettoria SO    -----------------------------------------------------------------------------------------------------------------------

#  segmento rettilineo nello spazio operativo
def cartesianPlanner(pi, pf, ti, tf, t):
    if t < ti:
        pd = pi
        pdot = np.zeros(3)  # essendo una posizione, devo mettere un vettore zero
    elif t < tf:
        A = np.array([[ti**3, ti**2, ti, 1],
                      [tf**3, tf**2, tf, 1],
                      [3*ti**2, 2*ti, 1, 0],
                      [3*tf**2, 2*tf, 1, 0]])
        b = np.array([[0], [np.linalg.norm(pf - pi)], [0], [0]])
        x = np.linalg.solve(A, b)

        s = x[0]*t**3 + x[1]*t**2 + x[2]*t + x[3]
        sdot = 3*x[0]*t**2 + 2*x[1]*t + x[2]

        pd = pi + s * (pf - pi) / np.linalg.norm(pf - pi)
        pdot = sdot * (pf - pi) / np.linalg.norm(pf - pi)
    else:
        pd = pf
        pdot = np.zeros(3)
    return pd, pdot




# Funziona per trovare i migliori k
def grid_search_k_ka(q0, Pd, Pdot, time, dt, ostacolo, k_values, ka_values, method="inverse_redundant"):
    best_k = None
    best_ka = 0
    best_score = float('inf')

    print(f"\n🔍 Inizio grid search per metodo: {method.upper()}\n")

    for k in k_values:
        for ka in ka_values if method == "inverse_redundant" else [0]:
            q = np.copy(q0)
            total_error = 0
            min_distance = float('inf')

            for i in range(1, len(time)):
                qdot = inverseKinematics(q, Pd[i], Pdot[i], k, method, ka, ostacolo)
                q = q + dt * qdot

                positions = calculateJointPositions(q)
                pe = positions[-1]
                error = np.linalg.norm(Pd[i] - pe)
                distance = np.linalg.norm(positions[3] - ostacolo)  # giunto 3

                total_error += error
                min_distance = min(min_distance, distance)

            # Penalizzazione per collisioni
                score = total_error

            print(f"🔧 k={k}, ka={ka} | Errore tot={total_error:.2f} | Distanza min={min_distance:.2f} | Score={score:.2f}")

            if score < best_score:
                best_score = score
                best_k = k
                best_ka = ka

    print(f"\n✅ Migliori parametri per {method}: k = {best_k}, ka = {best_ka} (score = {best_score:.2f})\n")
    return best_k, best_ka






#----------------------------------    main    -----------------------------------------------------------------------------------------------------------

if __name__ == '__main__':

    

    # Configurazione iniziale
    q0 = np.array([0, 0, 0, 0])  # Giunti iniziali


    T00 = DH_computation(0, 0, alpha0, 0)
    T01 = DH_computation(d1, l1, alpha1, q0[0])
    T12 = DH_computation(d2, l2, alpha2, q0[1])
    T23 = DH_computation(d3, l3, alpha3, q0[2])
    T3e = DH_computation(d4, l4, alpha4, q0[3])

    T01 = T00 @ T01
    T02 = T01 @ T12
    T03 = T02 @ T23
    T0e = T03 @ T3e



    
    p0 = T00[:3, 3]
    p1 = T01[:3, 3]
    p2 = T02[:3, 3]
    p3 = T03[:3, 3]
    pe = T0e[:3, 3]

    # Impostiamo i punti di partenza, arrivo
    pa = T0e[:3, 3]  # Punto A (pa) è la posizione iniziale dell'end-effector
   
    
    # PUNTI SEGMENTI
    pb=np.array([19.33530425153824, 0.2656621811686524, 6.410263563927046])  
    pc=np.array([19.43342023263939, -0.36400670549894, 6.55292160405285])

    print('Il pA ha coordinate ', pa)
    print('Il pB ha coordinate ', pb)
    print('Il pC ha coordinate ', pc)



    #tempi
    ti = 0
    tf1 = 10
    tf2= 20
    dt = 0.1

    time1 = np.arange(ti, tf1, dt)  # Tempo per il 1° segmento
    time2 = np.arange(tf1, tf2, dt)  # Tempo per il 2° segmento
    time = np.arange(ti,tf2,dt)

   

  
    
    # Valore di posa e velocità all'istante iniziale
    Pd = np.zeros((len(time), 3))
    Pd[0, :] = pa
    Pdot = np.zeros((len(time), 3))
   

   # 1° SEGMENTO
    Pd1 = np.zeros((len(time1) , 3))
    Pd1[0, :] = pa
    Pdot1 = np.zeros((len(time1) , 3))


    # 2° SEGMENTO
    Pd2 = np.zeros((len(time2) , 3))
    Pd2[0, :] = pb 
    Pdot2 = np.zeros((len(time2) , 3))
   

# SEGMENTO (pa -> pb)
    counter = 0   
    for t in time1:
        Pd1[counter, :], Pdot1[counter, :] = cartesianPlanner(pa, pb, ti, tf1, t)  # Segmento da pa a pb
        counter += 1


# SEGMENTO (pb -> pc)
    counter = 0
    for t in time2:
        Pd2[counter, :], Pdot2[counter, :] = cartesianPlanner(pb, pc, tf1, tf2, t)  # Segmento da pb a pc
        counter += 1


    Pd = np.vstack((Pd1, Pd2)) 
    Pdot = np.vstack((Pdot1, Pdot2))  



    # ---------------------------------- Grid Search per kgain e ka ----------------------------------
    k_values = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
    ka_values = [0.1, 0.5, 1, 2, 3, 4 ,5 ,6 ,7 ,8 ,9, 10]

    # Miglior k per metodo standard (senza funzionale)
    k_best_inv, _ = grid_search_k_ka(q0, Pd, Pdot, time, dt, ostacolo, k_values, [0], method="inverse")

    # Miglior k e ka per metodo ridondante (con funzionale)
    k_best_red, ka_best_red = grid_search_k_ka(q0, Pd, Pdot, time, dt, ostacolo, k_values, ka_values, method="inverse_redundant")

    # Assegna i valori trovati
    kgain = k_best_inv        # per la simulazione senza funzionale
    ka0 = 0                   # nessun funzionale

    kgain_r = k_best_red      # per la simulazione con funzionale
    ka1 = ka_best_red





#----------------------------------    no ridondanza    -----------------------------------------------------------------------------------------------------------


    # Inizializzazione delle variabili
    Qd = np.zeros((len(time), 4))
    Qdot = np.zeros((len(time), 4)) 
    Qd[0, :] = q0
     
   

    # Giunto 1, 2, 3 e end-effector

    p_0 = np.zeros((len(time),3))
    p_0[0,:] = p0

    p_1 = np.zeros((len(time), 3))
    p_1[0, :] = p1

    p_2 = np.zeros((len(time), 3))
    p_2[0, :] = p2

    p_3 = np.zeros((len(time), 3))
    p_3[0, :] = p3

    pee = np.zeros((len(time), 3))
    pee[0, :] = pa

    errore = np.zeros((len(time), 1))
    errore[0] = 0




    distanza_giunto1_A = np.zeros(len(time))
    distanza_giunto1_A[0] = np.linalg.norm(p1-ostacolo) + 1e-6

    distanza_giunto2_A = np.zeros(len(time))
    distanza_giunto2_A[0] = np.linalg.norm(p2-ostacolo) + 1e-6

    distanza_giunto3_A = np.zeros(len(time))
    distanza_giunto3_A[0] = np.linalg.norm(p3-ostacolo) + 1e-6

    distanza_end_effector_A= np.zeros(len(time))
    distanza_end_effector_A[0] = np.linalg.norm(pa-ostacolo) + 1e-6

    distanze_A = np.zeros((len(time), 4))
    distanze_A[0,:] = [distanza_giunto1_A[0], distanza_giunto2_A[0], distanza_giunto3_A[0], distanza_end_effector_A[0]]





    method = 'inverse'



    for i in range(1, len(time)):
        
        # no funzionale
        qdot = inverseKinematics(Qd[i-1, :], Pd[i, :], Pdot[i, :], kgain, method, ka0, ostacolo)
        Qd[i, :] = Qd[i-1, :] + dt*qdot 

        Qdot[i, :] = qdot
     

        T00 = DH_computation(0, 0, alpha0, 0)
        T01 = DH_computation(d1, l1, alpha1, Qd[i, 0])
        T12 = DH_computation(d2, l2, alpha2, Qd[i, 1])
        T23 = DH_computation(d3, l3, alpha3, Qd[i, 2])
        T3e = DH_computation(d4, l4, alpha4, Qd[i, 3])

        T01 = T00 @ T01
        T02 = T01 @ T12
        T03 = T02 @ T23
        T0e = T03 @ T3e



        
        p_0[i, :] = T00[:3, 3]
        p_1[i, :] = T01[:3, 3]
        p_2[i, :]= T02[:3, 3]
        p_3[i, :]= T03[:3, 3]
        pee[i, :] = T0e[:3, 3]

        errore[i] = np.linalg.norm(Pd[i,:] - pee[i,:])

        distanza_giunto1_A[i] = np.linalg.norm(p_1[i, :] - ostacolo) + 1e-6
        distanza_giunto2_A[i] = np.linalg.norm(p_2[i, :] - ostacolo) + 1e-6
        distanza_giunto3_A[i] = np.linalg.norm(p_3[i, :] - ostacolo) + 1e-6
        distanza_end_effector_A[i] = np.linalg.norm(pee[i, :] - ostacolo) + 1e-6
        

        distanze_A[i, :] = [distanza_giunto1_A[i], distanza_giunto2_A[i], distanza_giunto3_A[i], distanza_end_effector_A[i]]





    #----------------------------------    si ridondanza    -----------------------------------------------------------------------------------------------------------


    # Inizializzazione delle variabili
    Qd_r = np.zeros((len(time), 4))
    Qdot_r = np.zeros((len(time), 4)) 
    Qd_r[0, :] = q0
     
   

    # Giunto 1, 2, 3 e end-effector

    p_0_r = np.zeros((len(time),3))
    p_0_r[0,:] = p0

    p_1_r = np.zeros((len(time), 3))
    p_1_r[0, :] = p1

    p_2_r = np.zeros((len(time), 3))
    p_2_r[0, :] = p2

    p_3_r = np.zeros((len(time), 3))
    p_3_r[0, :] = p3

    pee_r = np.zeros((len(time), 3))
    pee_r[0, :] = pa

    errore_r = np.zeros((len(time), 1))
    errore_r[0] = 0



   

    distanza_giunto1_B = np.zeros(len(time))
    distanza_giunto1_B[0] = np.linalg.norm(p1-ostacolo) + 1e-6

    distanza_giunto2_B = np.zeros(len(time))
    distanza_giunto2_B[0] = np.linalg.norm(p2-ostacolo) + 1e-6

    distanza_giunto3_B = np.zeros(len(time))
    distanza_giunto3_B[0] = np.linalg.norm(p3-ostacolo) + 1e-6

    distanza_end_effector_B= np.zeros(len(time))
    distanza_end_effector_B[0] = np.linalg.norm(pa-ostacolo) + 1e-6

    distanze_B = np.zeros((len(time), 4))
    distanze_B[0,:] = [distanza_giunto1_B[0], distanza_giunto2_B[0], distanza_giunto3_B[0], distanza_end_effector_B[0]]


    method_r = 'inverse_redundant'




    for i in range(1, len(time)):
        
        # si funzionale
        qdot_r = inverseKinematics(Qd_r[i-1, :], Pd[i, :], Pdot[i, :], kgain_r, method_r, ka1, ostacolo)
        Qd_r[i, :] = Qd_r[i-1, :] + dt*qdot_r 

        Qdot_r[i, :] = qdot_r
     

        T00 = DH_computation(0, 0, alpha0, 0)
        T01 = DH_computation(d1, l1, alpha1, Qd_r[i, 0])
        T12 = DH_computation(d2, l2, alpha2, Qd_r[i, 1])
        T23 = DH_computation(d3, l3, alpha3, Qd_r[i, 2])
        T3e = DH_computation(d4, l4, alpha4, Qd_r[i, 3])

        T01 = T00 @ T01
        T02 = T01 @ T12
        T03 = T02 @ T23
        T0e = T03 @ T3e



        p_0_r[i, :] = T00[:3, 3]
        p_1_r[i, :] = T01[:3, 3]
        p_2_r[i, :]= T02[:3, 3]
        p_3_r[i, :]= T03[:3, 3]
        pee_r[i, :] = T0e[:3, 3]

        errore_r[i] = np.linalg.norm(Pd[i,:] - pee_r[i,:])

        distanza_giunto1_B[i] = np.linalg.norm(p_1_r[i, :] - ostacolo) + 1e-6
        distanza_giunto2_B[i] = np.linalg.norm(p_2_r[i, :] - ostacolo) + 1e-6
        distanza_giunto3_B[i] = np.linalg.norm(p_3_r[i, :] - ostacolo) + 1e-6
        distanza_end_effector_B[i] = np.linalg.norm(pee_r[i, :] - ostacolo) + 1e-6
        

        distanze_B[i, :] = [distanza_giunto1_B[i], distanza_giunto2_B[i], distanza_giunto3_B[i], distanza_end_effector_B[i]]



    # PRENDO UN PUNTO A METà DELLA TRAIETTORIA DEL GIUNTO 3, IN CUI PIAZZERò L'OSTACOLO
    # Prendo il punto a metà della traiettoria del giunto 3
    indice_riferimento = len(p_3) // 2
    posizione_riferimento = p_3[indice_riferimento]

    # Stampa la posizione fissa scelta
    print("📍 Posizione di riferimento del giunto 3 (fissa):")
    print(f"X: {posizione_riferimento[0]:.2f} cm")
    print(f"Y: {posizione_riferimento[1]:.2f} cm")
    print(f"Z: {posizione_riferimento[2]:.2f} cm")

    

 









#----------------------------------    grafici    -----------------------------------------------------------------------------------------------


    # PLOT ANDAMENTO DESIDERATO E SIMULATO [no ridodanza]

    import matplotlib.pyplot as plt

    # Creazione figure + 3 subplot affiancati
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))  # Altezza minore = meno spazio sotto
    fig.tight_layout(pad=2.5)
    fig.subplots_adjust(bottom=0.25, top=0.85)  # Riduce spazio sopra e sotto

    # Plot X
    axs[0].set_title("Posizione lungo X", fontsize=14)
    axs[0].plot(time, pee[:len(time), 0], lw=3, label='Simulazione', color='b')
    axs[0].plot(time1, Pd1[:len(time1), 0], lw=2, label='1° segmento desiderato', color='r')
    axs[0].plot(time2, Pd2[:len(time2), 0], lw=2, label='2° segmento desiderato', linestyle='--', color='r')
    axs[0].set_xlabel('Tempo [s]', fontsize=12)
    axs[0].set_ylabel('X [cm]', fontsize=12)
    axs[0].legend(fontsize=9)
    axs[0].grid(True)

    # Plot Y
    axs[1].set_title("Posizione lungo Y", fontsize=14)
    axs[1].plot(time, pee[:len(time), 1], lw=3, label='Simulazione', color='b')
    axs[1].plot(time1, Pd1[:len(time1), 1], lw=2, label='1° segmento desiderato', color='r')
    axs[1].plot(time2, Pd2[:len(time2), 1], lw=2, label='2° segmento desiderato', linestyle='--', color='r')
    axs[1].set_xlabel('Tempo [s]', fontsize=12)
    axs[1].set_ylabel('Y [cm]', fontsize=12)
    axs[1].legend(fontsize=9)
    axs[1].grid(True)

    # Plot Z
    axs[2].set_title("Posizione lungo Z", fontsize=14)
    axs[2].plot(time, pee[:len(time), 2], lw=3, label='Simulazione', color='b')
    axs[2].plot(time1, Pd1[:len(time1), 2], lw=2, label='1° segmento desiderato', color='r')
    axs[2].plot(time2, Pd2[:len(time2), 2], lw=2, label='2° segmento desiderato', linestyle='--', color='r')
    axs[2].set_xlabel('Tempo [s]', fontsize=12)
    axs[2].set_ylabel('Z [cm]', fontsize=12)
    axs[2].legend(fontsize=9)
    axs[2].grid(True)

    plt.show()






    # Range angolari

    fig = plt.figure('range angolari', figsize=(10, 6))
    plt.suptitle('Variazioni angolari variabili di giunto', fontsize=14)

    ax0 = plt.subplot(2, 2, 1)
    ax0.set_title("q1")
    ax0.plot(time, Qd[0:len(time), 0], lw=2, label='q1', color='b')
    ax0.axhline(np.radians(-38.4), lw=1, label='limite inferiore', linestyle='--', color='r')
    ax0.axhline(np.radians(55.4), lw=1, label='limite superiore', linestyle='--', color='g')
    ax0.set_xlim([ti, tf2])
    ax0.set_ylim([-2*np.pi, 2*np.pi])
    ax0.set_xlabel('Tempo [s]', fontsize=10)
    ax0.set_ylabel('q1 [rad]', fontsize=10)
    ax0.legend(fontsize=8)

    ax1 = plt.subplot(2, 2, 2)
    ax1.set_title("q2")
    ax1.plot(time, Qd[0:len(time), 1], lw=2, label='q2', color='b')
    ax1.axhline(np.radians(-78), lw=1, label='limite inferiore', linestyle='--', color='r')
    ax1.axhline(np.radians(111), lw=1, label='limite superiore', linestyle='--', color='g')
    ax1.set_xlim([ti, tf2])
    ax1.set_ylim([-2*np.pi, 2*np.pi])
    ax1.set_xlabel('Tempo [s]', fontsize=10)
    ax1.set_ylabel('q2 [rad]', fontsize=10)
    ax1.legend(fontsize=8)

    ax2 = plt.subplot(2, 2, 3)
    ax2.set_title("q3")
    ax2.plot(time, Qd[0:len(time), 2], lw=2, label='q3', color='b')
    ax2.axhline(np.radians(-172), lw=1, label='limite inferiore', linestyle='--', color='r')
    ax2.axhline(np.radians(153), lw=1, label='limite superiore', linestyle='--', color='g')
    ax2.set_xlim([ti, tf2])
    ax2.set_ylim([-2*np.pi, 2*np.pi])
    ax2.set_xlabel('Tempo [s]', fontsize=10)
    ax2.set_ylabel('q3 [rad]', fontsize=10)
    ax2.legend(fontsize=8)

    ax3 = plt.subplot(2, 2, 4)
    ax3.set_title("q4")
    ax3.plot(time, Qd[0:len(time), 3], lw=2, label='q4', color='b')
    ax3.axhline(np.radians(-360), lw=1, label='limite inferiore', linestyle='--', color='r')
    ax3.axhline(np.radians(360), lw=1, label='limite superiore', linestyle='--', color='g')
    ax3.set_xlim([ti, tf2])
    ax3.set_ylim([-2*np.pi, 2*np.pi])
    ax3.set_xlabel('Tempo [s]', fontsize=10)
    ax3.set_ylabel('q4 [rad]', fontsize=10)
    ax3.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # spazio per il titolo principale
    plt.show()

    

    # ZOOM

    fig = plt.figure('range angolari', figsize=(10, 6))
    plt.suptitle('Variazioni angolari variabili di giunto', fontsize=14)

    qd_labels = ['q1', 'q2', 'q3', 'q4']
    limits = [(-38.4, 55.4), (-78, 111), (-172, 153), (-360, 360)]

    for i in range(4):
        ax = plt.subplot(2, 2, i+1)
        ax.set_title(qd_labels[i])
        ax.plot(time, Qd[0:len(time), i], lw=2, label=qd_labels[i], color='b')
        ax.axhline(np.radians(limits[i][0]), lw=1, label='limite inferiore', linestyle='--', color='r')
        ax.axhline(np.radians(limits[i][1]), lw=1, label='limite superiore', linestyle='--', color='g')
        ax.set_xlim([ti, tf2])
        ax.set_ylim([-0.2, 0.2])  # ZOOM UNICO per tutti
        ax.set_xlabel('Tempo [s]', fontsize=10)
        ax.set_ylabel(f'{qd_labels[i]} [rad]', fontsize=10)
        ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()






    # SIMULAZIONE (senza ostacolo) senza funzionale

    ax = plt.axes(projection = '3d')

    for i in range(len(time)):
        ax.cla()

        ax.plot([0,p_1[i,0]],[0,p_1[i,1]],[0,p_1[i,2]], lw=5, color = 'r')
        ax.plot([0],[0],[0], marker='.',markersize=15, color = 'black')
        ax.plot(p_1[i,0],p_1[i,1],p_1[i,2], marker='.',markersize=15, color = 'black')
    
        ax.plot([p_1[i,0], p_2[i,0]],[p_1[i,1],p_2[i,1]],[p_1[i,2],p_2[i,2]], lw=5, color = 'y')
        ax.plot(p_2[i,0],p_2[i,1],p_2[i,2], marker='.',markersize=15, color = 'black')

        ax.plot([p_2[i,0], p_3[i,0]],[p_2[i,1],p_3[i,1]],[p_2[i,2],p_3[i,2]], lw=5, color = 'b')
        ax.plot(p_3[i,0],p_3[i,1],p_3[i,2],marker='.',markersize=15, color = 'black')

        ax.plot([p_3[i,0], pee[i,0]],[p_3[i,1],pee[i,1]],[p_3[i,2], pee[i,2]], lw=5, color = 'g')
        ax.plot(pee[i,0],pee[i,1],pee[i,2],marker='.',markersize=15, color = 'black')

        ax.plot(Pd[:,0],Pd[:,1],Pd[:,2], lw = 2, c='red', label='Traiettoria desiderata')
        ax.plot(pee[0:i,0],pee[0:i,1],pee[0:i,2], lw = 0.7, c='blue', label='Traiettoria End Effector') #traiettoria istante per istante 
  

        ax.plot(pa[0],pa[1],pa[2], c='k', marker='X',markersize=7)
        ax.text(pa[0],pa[1],pa[2]+0.01,"pI") #aggiungo la scritta vicino
        ax.plot(pb[0],pb[1],pb[2], c='k', marker='X',markersize=7)
        ax.plot(pc[0],pc[1],pc[2], c='k', marker='X',markersize=7)
        ax.text(pc[0],pc[1],pc[2]+0.01,"pF") #aggiungo la scritta vicino
    
        ax.set_xlabel("x [cm]",fontsize=15)
        ax.set_ylabel("y [cm]",fontsize=15)
        ax.set_zlabel("z [cm]",fontsize=15)
        ax.set_title("Simulazione inseguimento di traiettoria senza funzionale \n Tempo di simulazione [s]: "+"{:.2f}".format(i*dt))
        ax.legend(loc= 'upper left')

        plt.pause(0.1)
        ax.grid()

    

    # SIMULAZIONE (senza funzionale) con ostacolo visualizzato

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')


    for i in range(len(time)):
        ax.cla()

        # Link 1
        ax.plot([0, p_1[i, 0]], [0, p_1[i, 1]], [0, p_1[i, 2]], lw=5, color='r')
        ax.plot(0, 0, 0, marker='o', markersize=6, color='black')
        ax.plot(p_1[i, 0], p_1[i, 1], p_1[i, 2], marker='o', markersize=6, color='black')

        # Link 2
        ax.plot([p_1[i, 0], p_2[i, 0]], [p_1[i, 1], p_2[i, 1]], [p_1[i, 2], p_2[i, 2]], lw=5, color='y')
        ax.plot(p_2[i, 0], p_2[i, 1], p_2[i, 2], marker='o', markersize=6, color='black')

        # Link 3
        ax.plot([p_2[i, 0], p_3[i, 0]], [p_2[i, 1], p_3[i, 1]], [p_2[i, 2], p_3[i, 2]], lw=5, color='b')
        ax.plot(p_3[i, 0], p_3[i, 1], p_3[i, 2], marker='o', markersize=6, color='black')

        # Link 4
        ax.plot([p_3[i, 0], pee[i, 0]], [p_3[i, 1], pee[i, 1]], [p_3[i, 2], pee[i, 2]], lw=5, color='g')
        ax.plot(pee[i, 0], pee[i, 1], pee[i, 2], marker='o', markersize=6, color='black')

        # Traiettoria desiderata e simulata
        ax.plot(Pd[:, 0], Pd[:, 1], Pd[:, 2], lw=1.5, color='r', label='Traiettoria desiderata')
        ax.plot(pee[:i+1, 0], pee[:i+1, 1], pee[:i+1, 2], lw=1, color='b', label='Traiettoria End Effector')

        ax.plot(pa[0],pa[1],pa[2], c='k', marker='X',markersize=7)
        ax.text(pa[0],pa[1],pa[2]+0.01,"pI") #aggiungo la scritta vicino
        ax.plot(pb[0],pb[1],pb[2], c='k', marker='X',markersize=7)
        ax.plot(pc[0],pc[1],pc[2], c='k', marker='X',markersize=7)
        ax.text(pc[0],pc[1],pc[2]+0.01,"pF") #aggiungo la scritta vicino

        # Ostacolo
        ax.scatter(*ostacolo, color='magenta', marker='X', s=80, label='Ostacolo')

        # Impostazioni grafiche
        ax.set_xlabel("x [cm]",fontsize=15)
        ax.set_ylabel("y [cm]",fontsize=15)
        ax.set_zlabel("z [cm]",fontsize=15)
        ax.set_title("Simulazione inseguimento di traiettoria senza funzionale e con ostacolo\n Tempo di simulazione [s]: "+"{:.2f}".format(i*dt))
        ax.legend(loc= 'upper left')

        plt.pause(0.1)
        ax.grid()


    plt.figure("Distanza giunto 3 dall'ostacolo (non ridondante)")
    plt.plot(time, distanza_giunto3_A * 100, label='Distanza giunto 3 - ostacolo', lw=2, color='blue')


    plt.xlabel("Tempo [s]", fontsize=12)
    plt.ylabel("Distanza [cm]", fontsize=12)
    plt.title("Distanza tra giunto 3 e ostacolo (senza funzionale)", fontsize=14)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()








# ----------------------------------------------------------------------------------------------------------------------------------------------------------
    # PLOT ANDAMENTO DESIDERATO E SIMULATO [si ridodanza] con funzionale
    
    import matplotlib.pyplot as plt


    fig, axs = plt.subplots(1, 3, figsize=(15, 4))  # Altezza minore = meno spazio sotto
    fig.tight_layout(pad=2.5)
    fig.subplots_adjust(bottom=0.25, top=0.85)

    # X
    axs[0].set_title("Posizione lungo X", fontsize=14)
    axs[0].plot(time, pee_r[:len(time), 0], lw=3, label='Simulazione funzionale', color='b')
    axs[0].plot(time1, Pd1[:len(time1), 0], lw=2, label='1° segmento desiderato', color='r')
    axs[0].plot(time2, Pd2[:len(time2), 0], lw=2, label='2° segmento desiderato', linestyle='--', color='r')
    axs[0].set_xlabel('Tempo [s]', fontsize=12)
    axs[0].set_ylabel('X [cm]', fontsize=12)
    axs[0].legend(fontsize=9)
    axs[0].grid(True)

    # Y
    axs[1].set_title("Posizione lungo Y", fontsize=14)
    axs[1].plot(time, pee_r[:len(time), 1], lw=3, label='Simulazione funzionale', color='b')
    axs[1].plot(time1, Pd1[:len(time1), 1], lw=2, label='1° segmento desiderato', color='r')
    axs[1].plot(time2, Pd2[:len(time2), 1], lw=2, label='2° segmento desiderato', linestyle='--', color='r')
    axs[1].set_xlabel('Tempo [s]', fontsize=12)
    axs[1].set_ylabel('Y [cm]', fontsize=12)
    axs[1].legend(fontsize=9)
    axs[1].grid(True)

    # Z
    axs[2].set_title("Posizione lungo Z", fontsize=14)
    axs[2].plot(time, pee_r[:len(time), 2], lw=3, label='Simulazione funzionale', color='b')
    axs[2].plot(time1, Pd1[:len(time1), 2], lw=2, label='1° segmento desiderato', color='r')
    axs[2].plot(time2, Pd2[:len(time2), 2], lw=2, label='2° segmento desiderato', linestyle='--', color='r')
    axs[2].set_xlabel('Tempo [s]', fontsize=12)
    axs[2].set_ylabel('Z [cm]', fontsize=12)
    axs[2].legend(fontsize=9)
    axs[2].grid(True)

    plt.show()
 

    
    # SIMULAZIONE (con ostacolo) e con funzionale

    ax = plt.axes(projection = '3d')

    for i in range(len(time)):
        ax.cla()

        ax.plot([0,p_1_r[i,0]],[0,p_1_r[i,1]],[0,p_1_r[i,2]], lw=5, color = 'r')
        ax.plot([0],[0],[0], marker='.',markersize=15, color = 'black')
        ax.plot(p_1_r[i,0],p_1_r[i,1],p_1_r[i,2], marker='.',markersize=15, color = 'black')
    
        ax.plot([p_1_r[i,0], p_2_r[i,0]],[p_1_r[i,1],p_2_r[i,1]],[p_1_r[i,2],p_2_r[i,2]], lw=5, color = 'y')
        ax.plot(p_2_r[i,0],p_2_r[i,1],p_2_r[i,2], marker='.',markersize=15, color = 'black')

        ax.plot([p_2_r[i,0], p_3_r[i,0]],[p_2_r[i,1],p_3_r[i,1]],[p_2_r[i,2],p_3_r[i,2]], lw=5, color = 'b')
        ax.plot(p_3_r[i,0],p_3_r[i,1],p_3_r[i,2],marker='.',markersize=15, color = 'black')

        ax.plot([p_3_r[i,0], pee_r[i,0]],[p_3_r[i,1],pee_r[i,1]],[p_3_r[i,2], pee_r[i,2]], lw=5, color = 'g')
        ax.plot(pee_r[i,0],pee_r[i,1],pee_r[i,2],marker='.',markersize=15, color = 'black')

        ax.plot(Pd[:,0],Pd[:,1],Pd[:,2], lw = 2, c='red', label='Traiettoria desiderata')
        ax.plot(pee[0:i,0],pee[0:i,1],pee[0:i,2], lw = 0.7, c='blue', label='Traiettoria End Effector') #traiettoria istante per istante
  

        ax.plot(pa[0],pa[1],pa[2], c='k', marker='X',markersize=7)
        ax.text(pa[0],pa[1],pa[2]+0.01,"pI") #aggiungo la scritta vicino
        ax.plot(pb[0],pb[1],pb[2], c='k', marker='X',markersize=7)
        ax.plot(pc[0],pc[1],pc[2], c='k', marker='X',markersize=7)
        ax.text(pc[0],pc[1],pc[2]+0.01,"pF") #aggiungo la scritta vicino
    
        ax.scatter(ostacolo[0], ostacolo[1], ostacolo[2], c='r', s=100, marker='X', label='Ostacolo (punto)')
        ax.set_xlabel("x [cm]",fontsize=15)
        ax.set_ylabel("y [cm]",fontsize=15)
        ax.set_zlabel("z [cm]",fontsize=15)
        ax.set_title("Simulazione inseguimento di traiettoria con funzionale \n Tempo di simulazione [s]: "+"{:.2f}".format(i*dt))
        ax.legend(loc= 'upper left')

        plt.pause(0.1)
        ax.grid()
        






    # Range angolari

    fig = plt.figure('range angolari (con funzionale)', figsize=(10, 6))
    plt.suptitle('Variazioni angolari variabili di giunto', fontsize=14)

    ax0 = plt.subplot(2, 2, 1)
    ax0.set_title("q1")
    ax0.plot(time, Qd_r[0:len(time), 0], lw=2, label='q1', color='b')
    ax0.axhline(np.radians(-38.4), lw=1, label='limite inferiore', linestyle='--', color='r')
    ax0.axhline(np.radians(55.4), lw=1, label='limite superiore', linestyle='--', color='g')
    ax0.set_xlim([ti, tf2])
    ax0.set_ylim([-2*np.pi, 2*np.pi])
    ax0.set_xlabel('Tempo [s]', fontsize=10)
    ax0.set_ylabel('q1 [rad]', fontsize=10)
    ax0.legend(fontsize=8)

    ax1 = plt.subplot(2, 2, 2)
    ax1.set_title("q2")
    ax1.plot(time, Qd_r[0:len(time), 1], lw=2, label='q2', color='b')
    ax1.axhline(np.radians(-78), lw=1, label='limite inferiore', linestyle='--', color='r')
    ax1.axhline(np.radians(111), lw=1, label='limite superiore', linestyle='--', color='g')
    ax1.set_xlim([ti, tf2])
    ax1.set_ylim([-2*np.pi, 2*np.pi])
    ax1.set_xlabel('Tempo [s]', fontsize=10)
    ax1.set_ylabel('q2 [rad]', fontsize=10)
    ax1.legend(fontsize=8)

    ax2 = plt.subplot(2, 2, 3)
    ax2.set_title("q3")
    ax2.plot(time, Qd_r[0:len(time), 2], lw=2, label='q3', color='b')
    ax2.axhline(np.radians(-172), lw=1, label='limite inferiore', linestyle='--', color='r')
    ax2.axhline(np.radians(153), lw=1, label='limite superiore', linestyle='--', color='g')
    ax2.set_xlim([ti, tf2])
    ax2.set_ylim([-2*np.pi, 2*np.pi])
    ax2.set_xlabel('Tempo [s]', fontsize=10)
    ax2.set_ylabel('q3 [rad]', fontsize=10)
    ax2.legend(fontsize=8)

    ax3 = plt.subplot(2, 2, 4)
    ax3.set_title("q4")
    ax3.plot(time, Qd_r[0:len(time), 3], lw=2, label='q4', color='b')
    ax3.axhline(np.radians(-360), lw=1, label='limite inferiore', linestyle='--', color='r')
    ax3.axhline(np.radians(360), lw=1, label='limite superiore', linestyle='--', color='g')
    ax3.set_xlim([ti, tf2])
    ax3.set_ylim([-2*np.pi, 2*np.pi])
    ax3.set_xlabel('Tempo [s]', fontsize=10)
    ax3.set_ylabel('q4 [rad]', fontsize=10)
    ax3.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # spazio per il titolo principale
    plt.show()  


    
    
    # Distanza giunto 3 dall'ostacolo (ridondante)
    
    plt.figure("Distanza giunto 3 dall'ostacolo (ridondante)")
    plt.plot(time, distanza_giunto3_B * 100, label='Distanza giunto 3 - ostacolo', lw=2, color='blue')


    plt.xlabel("Tempo [s]", fontsize=12)
    plt.ylabel("Distanza [cm]", fontsize=12)
    plt.title("Distanza tra giunto 3 e ostacolo (con funzionale)", fontsize=14)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()



    # 1. Errore di tracking - Confronto
    plt.figure("Errore di tracking - Confronto")
    plt.plot(time, errore, label="Senza funzionale", lw=2)
    plt.plot(time, errore_r, label="Con funzionale", lw=2)
    plt.xlabel("Tempo [s]")
    plt.ylabel("Errore [cm]")
    plt.title("Errore di tracking - confronto")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



    # 2. Distanza giunto 3 - Ostacolo - Confronto
    plt.figure("Distanza giunto 3 vs ostacolo - Confronto")
    plt.plot(time, distanza_giunto3_A * 100, label='Senza funzionale', lw=2)
    plt.plot(time, distanza_giunto3_B * 100, label='Con funzionale', lw=2)
    plt.xlabel("Tempo [s]")
    plt.ylabel("Distanza [cm]")
    plt.title("Confronto distanza giunto 3 - ostacolo")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



    # ============================
    # PLOT DELL'ERRORE LUNGO I TRE ASSI (senza funzionale)
    # ============================

    error = Pd - pee  # errore lungo x, y, z

    # Calcolo dell'errore medio (in cm)
    errore_x = np.mean(np.abs(error[:, 0]))
    errore_y = np.mean(np.abs(error[:, 1]))
    errore_z = np.mean(np.abs(error[:, 2]))

    plt.figure(figsize=(10, 8))

    # Errore lungo X
    plt.subplot(3, 1, 1)
    plt.plot(time, np.abs(error[:, 0]), lw=1.5, color='purple', label=f'Errore medio: {errore_x:.6f} cm')
    plt.title('Errore lungo gli assi (senza funzionale)')
    plt.ylabel("X [cm]")
    plt.legend()
    plt.grid(True)

    # Errore lungo Y
    plt.subplot(3, 1, 2)
    plt.plot(time, np.abs(error[:, 1]), lw=1.5, color='blue', label=f'Errore medio: {errore_y:.6f} cm')
    plt.ylabel("Y [cm]")
    plt.legend()
    plt.grid(True)

    # Errore lungo Z
    plt.subplot(3, 1, 3)
    plt.plot(time, np.abs(error[:, 2]), lw=1.5, color='green', label=f'Errore medio: {errore_z:.6f} cm')
    plt.xlabel("Tempo [s]")
    plt.ylabel("Z [cm]")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


    # ============================
    # PLOT DELL'ERRORE LUNGO I TRE ASSI (con funzionale)
    # ============================

    error_r = Pd - pee_r
    errore_x_r = np.mean(np.abs(error_r[:, 0]))
    errore_y_r = np.mean(np.abs(error_r[:, 1]))
    errore_z_r = np.mean(np.abs(error_r[:, 2]))

    plt.figure(figsize=(10, 8))

    # Errore lungo X
    plt.subplot(3, 1, 1)
    plt.plot(time, np.abs(error_r[:, 0]), lw=1.5, color='purple', label=f'Errore medio: {errore_x_r:.6f} cm')
    plt.title('Errore lungo gli assi (con funzionale)')
    plt.ylabel("X [cm]")
    plt.legend()
    plt.grid(True)

    # Errore lungo Y
    plt.subplot(3, 1, 2)
    plt.plot(time, np.abs(error_r[:, 1]), lw=1.5, color='blue', label=f'Errore medio: {errore_y_r:.6f} cm')
    plt.ylabel("Y [cm]")
    plt.legend()
    plt.grid(True)

    # Errore lungo Z
    plt.subplot(3, 1, 3)
    plt.plot(time, np.abs(error_r[:, 2]), lw=1.5, color='green', label=f'Errore medio: {errore_z_r:.6f} cm')
    plt.xlabel("Tempo [s]")
    plt.ylabel("Z [cm]")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()