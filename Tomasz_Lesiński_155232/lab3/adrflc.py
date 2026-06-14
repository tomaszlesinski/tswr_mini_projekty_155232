import matplotlib.pyplot as plt
import numpy as np
from controllers.adrc_flc_controller import ADRFLController
from trajectory_generators.constant_torque import ConstantTorque
from trajectory_generators.sinusonidal import Sinusoidal
from trajectory_generators.poly3 import Poly3
from utils.simulation import simulate

Tp = 0.001
end = 5

# traj_gen = ConstantTorque(np.array([0., 1.0])[:, np.newaxis])
traj_gen = Sinusoidal(np.array([0., 1.]), np.array([2., 2.]), np.array([0., 0.]))
# traj_gen = Poly3(np.array([0., 0.]), np.array([pi/4, pi/6]), end)

b_est_1 = None        # zad 10
b_est_2 = None        # zad 10
kp_est_1 = 80.0       # zad 10
kp_est_2 = 20.0       # zad 10
kd_est_1 = 10.0       # zad 10
kd_est_2 = 5.0        # zad 10
p1 = 40.0             # zad 10
p2 = 40.0             # zad 10

q0, qdot0, _ = traj_gen.generate(0.)
q1_0 = np.array([q0[0], qdot0[0]])
q2_0 = np.array([q0[1], qdot0[1]])

Kp = np.diag([kp_est_1, kp_est_2])
Kd = np.diag([kd_est_1, kd_est_2])
p = np.array([p1, p2])

controller = ADRFLController(Tp, np.concatenate([q0, qdot0]), Kp, Kd, p)


Q, Q_d, u, T = simulate("PYBULLET", traj_gen, controller, Tp, end)

eso = np.array(controller.eso.states)
plt.figure(1)

plt.subplot(221)
plt.title("Przegub 1 - Pozycja")
plt.plot(T, eso[:, 0], 'b--', label='Estymata ESO (q_hat)')
plt.plot(T, Q[:, 0], 'r', label='Rzeczywista (q)')
plt.legend()

plt.subplot(222)
plt.title("Przegub 1 - Prędkość")
plt.plot(T, eso[:, 2], 'b--', label='Estymata ESO (q_dot_hat)')
plt.plot(T, Q[:, 2], 'r', label='Rzeczywista (q_dot)')
plt.legend()

plt.subplot(223)
plt.title("Przegub 2 - Pozycja")
plt.plot(T, eso[:, 1], 'b--', label='Estymata ESO (q_hat)')
plt.plot(T, Q[:, 1], 'r', label='Rzeczywista (q)')
plt.legend()

plt.subplot(224)
plt.title("Przegub 2 - Prędkość")
plt.plot(T, eso[:, 3], 'b--', label='Estymata ESO (q_dot_hat)')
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