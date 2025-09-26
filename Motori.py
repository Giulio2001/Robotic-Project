#!/usr/bin/env python3
#Caricamento delle librerie del Brick
from ev3dev2.motor import LargeMotor, OUTPUT_A, OUTPUT_B,OUTPUT_C, SpeedPercent, MoveTank
from ev3dev2.motor import MediumMotor, OUTPUT_D, SpeedPercent, MoveTank
import math
import time
import numpy as np
from time import sleep

# Inizializzazione dei motori (creo una lista)
m1=LargeMotor(OUTPUT_A)
m2=LargeMotor(OUTPUT_B)
m3=MediumMotor(OUTPUT_C)
m4=MediumMotor(OUTPUT_D)

motors = [m1, m2, m3, m4]

# Azzera i contatori interni dei gradi di rotazione di ciascun motore
m1.reset()
m2.reset()
m3.reset()
m4.reset()


# Cambio la polarità sui motori su cui è necessario (default senso orario) 
m1.polarity = 'inversed'  # Se il motore si muove al contrario, cambia la polarità
m2.polarity = 'inversed'  # Per i motori che girano nel verso opposto rispetto al sistema di riferimento meccanico, inverto la polarità
#m3.polarity = 'inversed' 
m4.polarity = 'inversed' 
        
# Eseguo il reset di tutti i motori
#m1.reset()
#m2.reset()
#m3.reset()
#m4.reset()

# Muovo il robot alla posizione iniziale desiderata per configurazione comoda
# Esegui i movimenti di posizionamento per i motori, 10 è speed e il secondo è angle
m1.on_to_position(10, 45, brake=True, block=True)  # per ora voglio che il primo motore si alzi leggermente, m1 si muove a 45° → il primo link si solleva
m2.on_to_position(10, 0, brake=True, block=True)  # per ora voglio che il secondo motore stia fermo, m2 resta a 0° 
m3.on_to_position(10, 65, brake=True, block=True)  # Muovi il terzo motore a 65 gradi, m3 si muove a 65° → braccio piegato
m4.on_to_position(10, 0, brake=True, block=True)  # per ora voglio che il quarto motore stia fermo nel reset 
# on_to_position(speed, angle) porta ogni giunto alla posizione iniziale desiderata, a 10% della velocità massima

sleep(2)  # Pausa per dare tempo ai motori di raggiungere la posizione, aspetta 2 secondi per garantire che tutti i motori abbiano raggiunto la posizione con stabilità


# Dopo che i motori sono stati posizionati, azzeri di nuovo i contatori.
# In questo modo, la configurazione attuale diventa la nuova origine (q = [0, 0, 0, 0]).
# Questo è fondamentale perché la cinematica DH che userai dopo assume che la configurazione iniziale sia l'origine del sistema.
m1.reset()
m2.reset()
m3.reset()
m4.reset()
# Questo non ferma i motori, ma azzera il contatore interno del motore.
# Quindi la posizione attuale diventa il nuovo “zero” (cioè q = 0 per tutti i giunti)
# Perché nel tuo modello (cinematica DH e Jacobiano), stai assumendo che la configurazione iniziale del robot sia q0 = [0,0,0,0]
# Recap: 1° Prima posizioni fisicamente il robot come vuoi, 2° Poi dici al software: “Questa è la posizione zero per me” con reset()


# Parametri DH in metri
a = np.array([0.045, 0.048, 0.034, 0.07]) # lunghezza dei link in metri
d = np.array([0.0, 0.054, 0.0, 0.0]) 
alpha = np.array([np.pi/2 , -np.pi/2, np.pi/2, -np.pi/2, 0.0]) 

q0 = np.array ([0.0, 0.0, 0.0, 0.0])

def DH_computation(d, a, alpha, theta): # funzione che calcola la trasformazione con parametri di DH
    T= np.array([[np.cos(theta), -np.sin(theta)*np.cos(alpha), np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
                 [np.sin(theta), np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
                 [0.0, np.sin(alpha), np.cos(alpha), d],
                 [0.0,0.0,0.0,1]])
    return T

def EE_pose(T):
    return T[0:3, 3]











# CINEMATICA DIRETTA

# JACOBIANO 
def Jacobian(q):

    T0b    = DH_computation(0, 0, alpha[0], 0)
    T01    = DH_computation(d[0], a[0], alpha[1], q[0])
    T12    = DH_computation(d[1], a[1], alpha[2], q[1])
    T23    = DH_computation(d[2], a[2], alpha[3], q[2])
    T34    = DH_computation(d[3], a[3], alpha[4], q[3])

    T01=np.matmul(T0b,T01)
    T02=np.matmul(T01,T12)
    T03=np.matmul(T02,T23)
    T04=np.matmul(T03,T34)

    z0=T0b[:3,2]
    z1=T01[:3,2]
    z2=T02[:3,2]
    z3=T03[:3,2]

    p0=np.array([0,0,0])
    p1=T01[:3,3]
    p2=T02[:3,3]
    p3=T03[:3,3]
    p4=T04[:3,3]

    J1=np.cross(z0,p4-p0)
    J2=np.cross(z1,p4-p1)
    J3=np.cross(z2,p4-p2)
    J4=np.cross(z3,p4-p3)

    J=np.vstack((J1,J2,J3,J4))
    J=J.T
    
    return J








# PIANIFICAZIONE TRAIETTORIA
# segmento rettilineo nello spazio operativo
def cartesianPlanner(pi, pf, ti, tf, t):
    if t < ti:
        pd = pi
        pdot = np.zeros(3) 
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

# Calcolo la trasformazione omogenea che collega ogni terna di riferimento con la precedente    
T00 = DH_computation(0, 0, alpha[0], 0) 
T01b = DH_computation(d[0], a[0], alpha[1],q0[0]) 
T12 = DH_computation(d[1], a[1], alpha[2], q0[1])
T23 = DH_computation(d[2], a[2], alpha[3], q0[2])
T34 = DH_computation(d[3], a[3], alpha[4], q0[3])

# Calcolo della trasformazione omogenea dell'end-effector rispetto alla terna base
T01 = np.matmul(T00,T01b)
T02 = np.matmul(T01, T12)
T03 = np.matmul(T02,T23)
T04 = np.matmul(T03,T34)


p_base = EE_pose(T00)
p1 = EE_pose(T01)
p2= EE_pose(T02)
p3= EE_pose(T03) 
pee_in= EE_pose(T04)

# Punti segmenti

pB=np.array([0.1933530425153824, 0.002656621811686524, 0.06410263563927046])  
pC=np.array([0.1943342023263939, -0.0036400670549894, 0.0655292160405285])

Pi = pee_in


# Tempi
t0  = 0
tf  = 15  #10
t01 = 16  #11
tf1 = 30  #21


# Pianificazione della traiettoria 
def trajectory_planner(t):
    if t <= tf:
        pd, pdot = cartesianPlanner(Pi, pB, t0, tf, t)
    else:
        pd, pdot = cartesianPlanner(pB, pC, t01, tf1, t)
    return pd, pdot





# --------------------------------------
# METODO 'INVERSE' SENZA RIDONDANZA
# --------------------------------------

def inverse_kinematics(q_real, xd, xd_dot, k, ka):
    J = Jacobian(q_real)  # Questa funzione DEVE essere definita offline con le trasformazioni DH
    T0b = DH_computation(0, 0, alpha[0], 0) 
    T01 = DH_computation(d[0], a[0], alpha[1], q_real[0]) 
    T12 = DH_computation(d[1], a[1], alpha[2], q_real[1])
    T23 = DH_computation(d[2], a[2], alpha[3], q_real[2])
    T34 = DH_computation(d[3], a[3], alpha[4], q_real[3])

    # Calcolo della trasformazione omogenea dell'end-effector rispetto alla terna base
    T01 = np.matmul(T0b, T01)
    T02 = np.matmul(T01, T12)
    T03 = np.matmul(T02, T23)
    T04 = np.matmul(T03, T34)

    pee_r = EE_pose(T04)
    e = xd - pee_r  # Errore posizione
    

    q_dot = np.matmul(np.linalg.pinv(J), xd_dot + k * e) 

    return q_dot





# Parametri di esecuzione
start_time = time.time()

t_prec = start_time  # inizializzazione di t_prec

duration = 61    # secondi totali
# dt = 0.1       # passo temporale (100ms)
dt = 0.2         # passo temporale (200ms)

# Inizializza q_des_0 all'inizio del ciclo principale (dopo aver definito q0)
q_des_0 = np.array(q0) # la configurazione articolare ideale del robot all’istante iniziale

# Loop principale (eseguo il controllo finchè non passa duration)
while (time.time() - start_time) < duration:
    t_now = time.time()
    t = t_now - start_time
    dt = t_now - t_prec
    t_prec = t_now

    # Leggi configurazione attuale (in radianti)
    q_real = [np.radians(m.position) for m in motors] # angolo attuale del giunto i

    # Calcolo della traiettoria cartesiana desiderata
    pd, pdot = trajectory_planner(t)

    # Calcola le velocità nei giunti(motori)
    q_dot = inverse_kinematics(q_real, pd, pdot, k=1, ka=0)  # attenzione: q_dot in rad/s. velocità attuale del giunto i, calcolata dalla cinematica inversa.

    q_next= q_real + dt * q_dot # stima dell’angolo che il giunto dovrebbe avere dopo dt secondi, se segue la velocità q_dot[i]
    
    q_dot = np.clip(q_dot, -np.radians(60), np.radians(60))  # applico un clipping per la velocità: max 60 deg/s(limite di velocità)


    # Calcolo q_des 
    '''  ERRORE
    
    q_dot_des = inverse_kinematics(q_des_0, pd, pdot, k=1, ka=0) # uso k=0 perchè voglio che q_des rappresenti la traiettoria teorica attesa
    q_des = q_des_0 + dt * q_dot_des # Integrazione in avanti: calcola la nuova configurazione ideale dei giunti
    q_des_0 = q_des  # aggiorno per lo step successivo '''

    # Calcolo q_des solo se la traiettoria non è ancora finita, quando finisce deve smettere di calcolarla sennò continua a crescere ogni ciclo
    if t <= tf1:
        # q_des_0 configurazione ideale giunti
        q_dot_des = inverse_kinematics(q_des_0, pd, pdot, k=0, ka=0)  # k=0 → no errore, solo pdot
        q_des = q_des_0 + dt * q_dot_des
        q_des_0 = q_des
    else:
        q_dot_des = np.zeros(4)
        q_des = q_des_0
             
    # Converti in velocità giunti(motori) (da rad/s a gradi/0.1s, poi in %)
    # motor_speeds[i] è la velocità in percentuale della massima (valori da -100 a +100)
    scale = 0.1  # per ridurre la velocità massima evitando movimenti bruschi o fuori range
    motor_speeds = [
    max(min(scale * np.degrees(q_dot[0]), 100), -100), # q_dot[i] è la velocità del giunto in rad/s, np.degrees(q_dot[i]) la converte in °/s (più intuitiva per EV3)
    max(min(scale * np.degrees(q_dot[1]), 100), -100),
    max(min(scale * np.degrees(q_dot[2]), 100), -100),
    max(min(scale * np.degrees(q_dot[3]), 100), -100)
    ]
    # motor_speeds = [max(min(scale * np.degrees(qd), 100), -100) for qd in q_dot] 
    # limita il comando finale a valori tra -100% e 100%, che è la gamma consentita da SpeedPercent (che rappresenta la velocità come percentuale della massima).
    # è una lista con un valore per ogni motore, espresso in percentuale della velocità massima, e compreso tra -100 e 100.
        
    # COMANDO AI 4 MOTORI, UNO PER CIASCUN GIUNTO: Questo blocco comanda ciascun motore a muoversi verso la prossima posizione articolare desiderata (q_next[i]), alla velocità calcolata (motor_speeds[i]), frenando a fine corsa ma senza bloccare il ciclo di controllo
    # Comanda il motore i per muoversi fino a una certa posizione angolare, con una certa velocità
    # motor_speeds[0]: velocità da applicare, in percentuale della velocità massima (es. +50 = 50% in avanti)
    # np.degrees(q_next[i]): posizione target del giunto i, convertita da radianti a gradi 

    m1.on_to_position(motor_speeds[0], np.degrees(q_next[0]), brake=True, block=True) # np.degrees(q_next[i]) è la posizione target in gradi
    m2.on_to_position(motor_speeds[1], np.degrees(q_next[1]), brake=True, block=True) # brake=True applica frenata attiva una volta raggiunta la posizione
    m3.on_to_position(motor_speeds[2], np.degrees(q_next[2]), brake=True, block=True) # block=True attende il completamento prima di passare al comando successivo.
    m4.on_to_position(motor_speeds[3], np.degrees(q_next[3]), brake=True, block=True)



    # Salvataggio dei dati (subito dopo i comandi ai motori)
    
    with open("file_dati.txt", 'a') as file:
        file.write(
            str(t) + " ; " +
            str(np.degrees(q_des[0])) + " ; " + str(float(m1.position)) + " ; " +
            str(np.degrees(q_des[1])) + " ; " + str(float(m2.position)) + " ; " +
            str(np.degrees(q_des[2])) + " ; " + str(float(m3.position)) + " ; " +
            str(np.degrees(q_des[3])) + " ; " + str(float(m4.position)) + " ;\n"
        )
    #time.sleep(dt)
    time.sleep(max(0, 0.2 - (time.time() - t_now)))

# Stop finale
for m in motors:
    m.off()

