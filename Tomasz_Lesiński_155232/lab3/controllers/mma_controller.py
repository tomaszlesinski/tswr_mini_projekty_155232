import numpy as np
from .controller import Controller
from models.manipulator_model import ManiuplatorModel

class MMAController(Controller):
    def __init__(self, Tp):
        # TODO: Fill the list self.models with 3 models of 2DOF manipulators with different m3 and r3
        # I:   m3=0.1,  r3=0.05
        # II:  m3=0.01, r3=0.01
        # III: m3=1.0,  r3=0.3
        self.Tp = Tp
        self.i = 0
        self.i_history = []

        self.prev_x = None
        self.prev_u = None

        # Model I
        model1 = ManiuplatorModel(Tp)
        model1.m3 = 0.1
        model1.r3 = 0.05
        model1.I_3 = 2. / 5 * model1.m3 * model1.r3 ** 2

        # Model II
        model2 = ManiuplatorModel(Tp)
        model2.m3 = 0.01
        model2.r3 = 0.01
        model2.I_3 = 2. / 5 * model2.m3 * model2.r3 ** 2

        # Model III
        model3 = ManiuplatorModel(Tp)
        model3.m3 = 1.0
        model3.r3 = 0.3
        model3.I_3 = 2. / 5 * model3.m3 * model3.r3 ** 2

        self.models = [model1, model2, model3]

    def choose_model(self, x):

        if self.prev_x is None or self.prev_u is None:
            self.prev_x = x
            return

        prev_q = self.prev_x[:2]
        prev_q_dot = self.prev_x[2:]
        prev_u = self.prev_u

        errors = []

        for model in self.models:

            M = model.M(self.prev_x)
            C = model.C(self.prev_x)

            M_inv = np.linalg.inv(M)
            ddot_q_pred = M_inv @ (prev_u - C @ prev_q_dot)

            q_dot_pred = prev_q_dot + ddot_q_pred * self.Tp
            q_pred = prev_q + prev_q_dot * self.Tp

            x_pred = np.concatenate([q_pred, q_dot_pred])

            error = np.linalg.norm((x - x_pred))
            errors.append(error)

        self.i = np.argmin(errors)
        self.prev_x = x

    def calculate_control(self, x, q_r, q_r_dot, q_r_ddot):
        self.choose_model(x)
        q = x[:2]
        q_dot = x[2:]
        K_p = 5.0
        K_d = 0.5

        #K_p = 0.0
        #K_d = 0.0

        v = q_r_ddot - K_d * (q_dot - q_r_dot) - K_p * (q - q_r)
        M = self.models[self.i].M(x)
        C = self.models[self.i].C(x)
        u = M @ v + C @ q_dot
        self.prev_u = u
        self.i_history.append(self.i)
        return u
