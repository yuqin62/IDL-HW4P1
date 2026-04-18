import numpy as np


class Softmax:
    """
    A generic Softmax activation function that can be used for any dimension.
    """
    def __init__(self, dim=-1):
        """
        :param dim: Dimension along which to compute softmax (default: -1, last dimension)
        DO NOT MODIFY
        """
        self.dim = dim

    def forward(self, Z):
        """
        :param Z: Data Z (*) to apply activation function to input Z.
        :return: Output returns the computed output A (*).
        """
        if self.dim > len(Z.shape) or self.dim < -len(Z.shape):
            raise ValueError("Dimension to apply softmax to is greater than the number of dimensions in Z")
        
        # TODO: Implement forward pass
        self.z_shape = Z.shape
        z_move = np.moveaxis(Z, self.dim, -1)
        exp_z = np.exp(z_move - np.max(z_move, axis = -1, keepdims = True))
        a_move = exp_z / np.sum(exp_z, axis = -1, keepdims = True)
        self.A = np.moveaxis(a_move, -1, self.dim)

        return self.A

    def backward(self, dLdA):
        """
        :param dLdA: Gradient of loss wrt output
        :return: Gradient of loss with respect to activation input
        """
        # TODO: Implement backward pass
        dLdA_move = np.moveaxis(dLdA, self.dim, -1)
        a_move = np.moveaxis(self.A, self.dim, -1)

        original_shape = dLdA_move.shape
        C = original_shape[-1]

        # flatten all non-softmax dims
        dLdA_flatten = dLdA_move.reshape(-1, C)
        A_flatten = a_move.reshape(-1, C)

        N = dLdA_flatten.shape[0]
        dLdZ_flatten = np.zeros((N, C), dtype="f")

        for i in range(N):
            j = np.zeros((C, C), dtype="f")
            am = A_flatten[i, :]

            for m in range(C):
                for n in range(C):
                    if m == n:
                        j[m, n] = am[m] * (1.0 - am[m])
                    else:
                        j[m, n] = -am[m] * am[n]

            dLdZ_flatten[i, :] = dLdA_flatten[i, :] @ j

        # reshape back
        dLdZ_move = dLdZ_flatten.reshape(original_shape)
        dLdZ = np.moveaxis(dLdZ_move, -1, self.dim)

        return dLdZ
 

    