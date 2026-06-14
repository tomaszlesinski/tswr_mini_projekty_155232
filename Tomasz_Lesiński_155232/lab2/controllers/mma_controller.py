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
        self.Kp = 5.0
        self.Kd = 0.5
        self.x_models = [None, None, None]

        # Model I
        model1 = ManiuplatorModel(Tp)
        model1.m3, model1.r3 = 0.1, 0.05

        # Model II
        model2 = ManiuplatorModel(Tp)
        model2.m3, model2.r3 = 0.01, 0.01

        # Model III
        model3 = ManiuplatorModel(Tp)
        model3.m3, model3.r3 = 1.0, 0.3

        self.models = [model1, model2, model3]

    def predict_state(self, model, x_m, u):
        q_m = x_m[:2]
        q_mdot = x_m[2:]

        M = model.M(x_m)
        C = model.C(x_m)

        q_ddot = np.linalg.inv(M) @ (u.flatten() - C @ q_mdot)

        x_pred = np.zeros(4)
        x_pred[:2] = q_m + self.Tp * q_mdot
        x_pred[2:] = q_mdot + self.Tp * q_ddot

        return x_pred

    def choose_model(self, x):
        # TODO: Implement procedure of choosing the best fitting model from self.models (by setting self.i)
        # Poczatkowa synchronizacja stanow modeli ze stanem rzeczywistym
        if self.x_models[0] is None:
            self.x_models = [x.copy(), x.copy(), x.copy()]
            self.i = 0
            return

        # Wybor modelu z najmniejszym bledem predykcji
        errors = []
        for x_m in self.x_models:
            errors.append(np.linalg.norm(x - x_m))

        self.i = int(np.argmin(errors))
        self.x_models = [x.copy(), x.copy(), x.copy()]

    def calculate_control(self, x, q_r, q_r_dot, q_r_ddot):
        self.choose_model(x)
        self.i_history.append(self.i)
        q = x[:2]
        q_dot = x[2:]
        v = q_r_ddot - self.Kd * (q_dot - q_r_dot) - self.Kp * (q - q_r)
        model = self.models[self.i]
        M = model.M(x)
        C = model.C(x)
        u = M @ v + C @ q_dot

        for k in range(len(self.models)):
            self.x_models[k] = self.predict_state(self.models[k], self.x_models[k], u)

        return u