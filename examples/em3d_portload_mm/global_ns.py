from petram.helper.variables import variable

import numpy as np
ph = 0.0

@variable.float
def test(x, y, z):
    return y*10+3

@variable.array(shape=(3,3))
def epsilonr_vac(x, y, z):
    return np.array([[1j,0,0], [0, 1, 0.], [0,0,1.0]])

#Smat = np.array([[-1]], dtype=np.complex128)
#Smat = np.array([[1, 0], [0, 1]], dtype=np.complex128)
#Smat = np.array([[0, 1], [1, 0]], dtype=np.complex128)

Smat = np.array([[-0.07502963-0.32128985j,  0.14606326+0.65397075j,
                 0.36444804+0.55596072j],
        [ 0.14606326+0.65397075j, -0.0750221 -0.32127587j,
          0.36444859+0.55596946j],
        [ 0.36462657+0.55623306j,  0.36462711+0.55624179j,
         -0.27673964-0.19784519j]], dtype=np.complex128)

## RF power goes from external -> port 4 (TEM) -> port 3(TEM)
Smat = np.array([[0, 0, 0, 0, 1],
                [0, 1, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0]], dtype=np.complex128)