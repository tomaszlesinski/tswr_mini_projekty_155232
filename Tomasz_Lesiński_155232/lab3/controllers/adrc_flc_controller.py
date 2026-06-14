import numpy as np

from observers.eso import ESO
from .adrc_joint_controller import ADRCJointController
from .controller import Controller
from models.manipulator_model import ManiuplatorModel

class ADRFLController(Controller):
    def __init__(self, Tp, q0, Kp, Kd, p):
        self.Tp = Tp
        self.model = ManiuplatorModel(Tp)
        self.model.m3, self.model.r3 = 0.1, 0.05
        self.Kp = Kp
        self.Kd = Kd
        self.p = p

        q0 = np.asarray(q0).reshape(-1)

        #Macierz wyjścia, mierzy pozycje q1 i q2
        W = np.array([[1, 0, 0, 0, 0, 0],
                      [0, 1, 0, 0, 0, 0]])

        L = np.array([[3*p[0], 0],
                      [0, 3*p[1]],
                      [3*p[0]**2, 0],
                      [0, 3*p[1]**2],
                      [p[0]**3, 0],
                      [0, p[1]**3]])

        state0 = np.array([ q0[0], q0[1],
                            q0[2], q0[3],
                            0.0, 0.0])

        # Inicjalizacja pustych macierzy dynamiki
        A = np.zeros((6, 6))
        B = np.zeros((6, 2))

        self.eso = ESO(A, B, W, L, state0, Tp)
        self.update_params(q0[:2], q0[2:])

    def update_params(self, q, q_dot):
        ### TODO Implement procedure to set eso.A and eso.B
        x_model = np.array([q[0], q[1], q_dot[0], q_dot[1]])

        M = self.model.M(x_model)
        C = self.model.C(x_model)

        inverse_M = np.linalg.inv(M)

        A = np.zeros((6, 6))
        A[0:2, 2:4] = np.eye(2)
        A[2:4, 2:4] = -inverse_M @ C
        A[2:4, 4:6] = np.eye(2)

        B = np.zeros((6, 2))
        B[2:4, :] = inverse_M

        self.eso.A = A
        self.eso.B = B

    def calculate_control(self, x, q_d, q_d_dot, q_d_ddot):
        ### TODO implement centralized ADRFLC
        x = np.asarray(x).reshape(-1)

        z_hat = self.eso.get_state()

        q_hat = z_hat[0:2]
        q_dot_hat = z_hat[2:4]
        f_hat = z_hat[4:6]

        self.update_params(q_hat, q_dot_hat)

        M = self.model.M(np.array([q_hat[0], q_hat[1], q_dot_hat[0], q_dot_hat[1]]))
        C = self.model.C(np.array([q_hat[0], q_hat[1], q_dot_hat[0], q_dot_hat[1]]))

        e = q_d - q_hat
        e_dot = q_d_dot - q_dot_hat

        v = q_d_ddot + self.Kd @ e_dot + self.Kp @ e

        u = M @ (v - f_hat) + C @ q_dot_hat

        q = x[0:2]
        self.eso.update(q, u)

        return u