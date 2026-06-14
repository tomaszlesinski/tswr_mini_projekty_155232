import numpy as np
from .adrc_joint_controller import ADRCJointController
from .controller import Controller
from models.manipulator_model import ManiuplatorModel


class ADRController(Controller):
    def __init__(self, Tp, params):
        self.joint_controllers = []
        for param in params:
            self.joint_controllers.append(ADRCJointController(*param, Tp))

        self.model = ManiuplatorModel(Tp)
        self.model.m3, self.model.r3 = 0.1, 0.05

    def calculate_control(self, x, q_d, q_d_dot, q_d_ddot):

        x = np.asarray(x).reshape(-1)                      # zad 9
        inverse_M = np.linalg.inv(self.model.M(x))         # zad 9
        self.joint_controllers[0].set_b(inverse_M[0, 0])   # zad 9
        self.joint_controllers[1].set_b(inverse_M[1, 1])   # zad 9

        u = []
        for i, controller in enumerate(self.joint_controllers):
            u.append(controller.calculate_control([x[i], x[i+2]], q_d[i], q_d_dot[i], q_d_ddot[i]))
        #u = np.array(u)[:, np.newaxis]
        u = np.array(u)
        return u