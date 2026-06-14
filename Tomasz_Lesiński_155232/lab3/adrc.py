import matplotlib.pyplot as plt
import numpy as np
from numpy import pi
from scipy.integrate import odeint

from controllers.adrc_controller import ADRController
from controllers.pd_controller import PDDecentralizedController

from trajectory_generators.constant_torque import ConstantTorque
from trajectory_generators.sinusonidal import Sinusoidal
from trajectory_generators.poly3 import Poly3
from utils.simulation import simulate

Tp = 0.001
end = 5

# traj_gen = ConstantTorque(np.array([0., 1.0])[:, np.newaxis])
traj_gen = Sinusoidal(np.array([0., 1.]), np.array([2., 2.]), np.array([0., 0.]))
# traj_gen = Poly3(np.array([0., 0.]), np.array([pi/4, pi/6]), end)

b_est_1 = 2.0       # zad 2,9
b_est_2 = 4.0       # zad 2,9
kp_est_1 = 10.0     # zad 2,9
kp_est_2 = 10.0     # zad 2,9
kd_est_1 = 2.0      # zad 2,9
kd_est_2 = 2.0      # zad 2,9
p1 = 10.0           # zad 2,9
p2 = 10.0           # zad 2,9

# b_est_1 = 1.0         # zad 3
# b_est_2 = 5.0         # zad 3
# kp_est_1 = 30.0       # zad 3
# kp_est_2 = 10.0       # zad 3
# kd_est_1 = 5.0        # zad 3
# kd_est_2 = 1.0        # zad 3
# p1 = 40.0             # zad 3
# p2 = 40.0             # zad 3

# b_est_1 = 1.0         # zad 6
# b_est_2 = 5.0         # zad 6
# kp_est_1 = 80.0       # zad 6
# kp_est_2 = 20.0       # zad 6
# kd_est_1 = 10.0       # zad 6
# kd_est_2 = 5.0        # zad 6
# p1 = 40.0             # zad 6
# p2 = 40.0             # zad 6



q0, qdot0, _ = traj_gen.generate(0.)
q1_0 = np.array([q0[0], qdot0[0]])
q2_0 = np.array([q0[1], qdot0[1]])
controller = ADRController(Tp, params=[[b_est_1, kp_est_1, kd_est_1, p1, q1_0],
                                       [b_est_2, kp_est_2, kd_est_2, p2, q2_0]])

#controller = PDDecentralizedController(kp=kp_est_1,kd=kd_est_1)

Q, Q_d, u, T = simulate("PYBULLET", traj_gen, controller, Tp, end)

eso1 = np.array(controller.joint_controllers[0].eso.states)
eso2 = np.array(controller.joint_controllers[1].eso.states)

plt.subplot(221)
plt.title("Przegub 1 - Pozycja")
plt.plot(T, eso1[:, 0], 'b--', label='Estymata ESO (q_hat)')
plt.plot(T, Q[:, 0], 'r', label='Rzeczywista (q)')
plt.legend()

plt.subplot(222)
plt.title("Przegub 1 - Prędkość")
plt.plot(T, eso1[:, 1], 'b--', label='Estymata ESO (q_dot_hat)')
plt.plot(T, Q[:, 2], 'r', label='Rzeczywista (q_dot)')
plt.legend()

plt.subplot(223)
plt.title("Przegub 2 - Pozycja")
plt.plot(T, eso2[:, 0], 'b--', label='Estymata ESO (q_hat)')
plt.plot(T, Q[:, 1], 'r', label='Rzeczywista (q)')
plt.legend()

plt.subplot(224)
plt.title("Przegub 2 - Prędkość")
plt.plot(T, eso2[:, 1], 'b--', label='Estymata ESO (q_dot_hat)')
plt.plot(T, Q[:, 3], 'r', label='Rzeczywista (q_dot)')
plt.legend()

plt.tight_layout()
plt.show()


plt.subplot(221)
plt.title("Przegub 1 - Śledzenie pozycji")
plt.plot(T, Q[:, 0], 'r', label='Rzeczywista (q)')
plt.plot(T, Q_d[:, 0], 'b--', label='Zadana (q_d)')
plt.legend()

plt.subplot(222)
plt.title("Przegub 2 - Śledzenie pozycji")
plt.plot(T, Q[:, 1], 'r', label='Rzeczywista (q)')
plt.plot(T, Q_d[:, 1], 'b--', label='Zadana (q_d)')
plt.legend()

plt.subplot(223)
plt.title("Sygnały sterujące")
plt.plot(T, u[:, 0], 'r', label='u_1 (Przegub 1)')
plt.plot(T, u[:, 1], 'b', label='u_2 (Przegub 2)')
plt.legend()

plt.tight_layout()
plt.show()