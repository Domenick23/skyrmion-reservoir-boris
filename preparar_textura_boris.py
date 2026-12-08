"""Prepara y relaja la red inicial de skyrmiones en BORIS.

Guarda el estado de equilibrio y ejecuta un barrido de pulsos con el transporte nativo.
Los ensayos acoplados del informe usan los controladores de transporte tensorial.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from NetSocks import NSClient, Shape
import struct, os

ns=NSClient(); ns.configure(True)

# mesh 
lx, ly, lz= 500e-9, 250e-9,1e-9
D_mean=-3e-3

# Co layer (ferromagnet)
FM=ns.Ferromagnet([lx ,ly ,lz],[1e-9])
FM.modules(['Zeeman','DMexchange','aniuni','demag','transport'])
FM.ecellsize([1e-9,1e-9,1e-9])
FM.param.A=10e-12
FM.param.Ms=9.56e5
FM.param.K1= 717e3
FM.param.damping=0.2
FM.param.elC=5e7
FM.param.D=D_mean
FM.param.P=0.5
FM.param.beta=0.004
FM.param.amr=2.0
FM.param.ea1=[0,0,1]

dx, dy     = 1e-9, 1e-9
nx, ny     = int(lx/dx), int(ly/dy)   # 500 × 250 cells

ns.setparamvar(FM, 'D', 'vor2D', [1-0.40, 1+0.40, 10e-9, 42])

# Contacts
contact1 = ns.addmaterial('Au', [49e-9,  124e-9, lz,  51e-9, 126e-9, lz+1e-9])
ns.ecellsize(contact1,[1e-9, 1e-9, 1e-9])
ns.addmodule(contact1, 'transport')

contact2 = ns.addmaterial('Au', [449e-9, 124e-9, lz, 451e-9, 126e-9, lz+1e-9])
ns.ecellsize(contact2,[1e-9, 1e-9, 1e-9])
ns.addmodule(contact2, 'transport')

# Electrodes
ns.addelectrode([49e-9,  124e-9, lz,  49e-9, 126e-9, lz+1e-9])
ns.addelectrode([451e-9, 124e-9, lz, 451e-9, 126e-9, lz+1e-9])
ns.designateground(1)


FM.meshfocus2()
#ns.setode('LLG', 'RK45')
#ns.statictransportsolver(1)
#ns.setstage('Relax')
#ns.editstagestop(0, 'mxh', 1e-5)
ns.cuda(1)
ns.setangle(0,0)

L0=500e-9   # fijo
f=1e9
w=2*np.pi*1e9
# creating skyrmion lattice
points_list = []
n_sky_x=12
n_sky_y=8
for i in range(n_sky_x):
    for j in range(n_sky_y):
        if j%2==0:
            points_list.append([lx*(i+1)/(n_sky_x+1) +lx/(4*(n_sky_x+1)), ly*(j+1)/(n_sky_y+1)])
        else:
            points_list.append([lx*(i+1)/(n_sky_x+1) -lx/(4*(n_sky_x+1)), ly*(j+1)/(n_sky_y+1)])

sky_pos = np.array(points_list)

for x, y in sky_pos:
    ns.skyrmionbloch([-1,-1,15e-9, x, y])

# Aplicamos campo externo
u_0=4*np.pi*1e-7
B_ext=400e-3
H_ext=B_ext/u_0

ns.setode('LLGStatic', 'SDesc')
ns.setstage("Hxyz")
ns.editstagevalue(0,[0,0,H_ext])
ns.editstagestop(0,'mxh',1e-5)
ns.Run()

# setting AC potential
# Save the relaxed skyrmion configuration
ns.savesim('equilibrium_400mT')

# Frequency
frequency_GHz = 0.7
frequency = frequency_GHz * 1e9

number_cycles = 1
period = 1.0 / frequency
drive_time = number_cycles * period
duty_cycle=0.50

# Approximate ringdown interval reported in the paper
ringdown_time = 0.6e-9

V0 = 110e-3 * lx / L0

def rectangular_pulses():
    # V0 during the first part; -V0 during the second part
    return '-V0*(1-2*step(duty-(f*t-floor(f*t))))'

def sinusoidal_pulses():
    return 'V0*sin(2*PI*f*t)'

# Start from the relaxed texture
ns.loadsim('equilibrium_400mT')
ns.cuda(1)

ns.setode('LLG-STT', 'RK4')
ns.setdt(50e-15)
ns.tsolverconfig(1e-8, 5000)
ns.statictransportsolver(0)

ns.equationconstants('V0', V0)
ns.equationconstants('f', frequency)
ns.equationconstants('duty', duty_cycle)

voltage_equation = sinusoidal_pulses()

save_dt = min(5e-12, period / 50)

frequency_label = ('%.1f' % frequency_GHz).replace('.', 'p')
output_file = 'all_pulses_%sGHz.txt' % frequency_label

ns.setsavedata(
    output_file,
    ['time'],          # total time across both stages
    ['stime'],         # time within the current stage
    ['V'],
    ['I'],             # produces I and Net I
    ['V_iter'],
    ['ts_err'],
    ['<Jc>', FM],
    ['<M>', FM]
)

# Stage 0: applied sinusoidal voltage
ns.setstage('Vequation')
ns.editstagevalue(0, voltage_equation)
ns.editstagestop(0, 'time', drive_time)
ns.editdatasave(0, 'time', save_dt)

# Stage 1: zero-voltage ringdown
ns.addstage('V')
ns.editstagevalue(1, 1e-6)
ns.editstagestop(1, 'time', ringdown_time)
ns.editdatasave(1, 'time', save_dt)

# Stage 2: applied rectangular voltage
voltage_equation = rectangular_pulses()

ns.addstage('Vequation')
ns.editstagevalue(2, voltage_equation)
ns.editstagestop(2, 'time', drive_time)
ns.editdatasave(2, 'time', save_dt)

# Reset counters while preserving the loaded magnetization
ns.reset()
ns.Run()

    
    
    

    




