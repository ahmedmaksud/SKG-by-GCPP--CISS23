import numpy as np

test_tol = 1e-6
conv_tol = 1e-18
iter_lim = 1e3


# def addnoise(A, P):
#     n_A, n_B = A.shape
#     W = gen_H(n_A, n_B, P)
#     return A+W


def NCgen_H(n_A, n_B, P):
    a = np.random.normal(0, np.sqrt(P / 2), (n_A, n_B))
    b = np.random.normal(0, np.sqrt(P / 2), (n_A, n_B))
    return a + 1j * b


def NCherm(A):
    return A.conj().T


def NCget_Fnorm(A):
    temp = A @ NCherm(A)
    return abs(np.trace(temp))


def NCget_unik(U_data):
    l_U_data = len(U_data)
    if l_U_data == 0:
        return []
    unik = [U_data[0]]
    for i in range(1, l_U_data):
        temp1 = U_data[i]
        l_unik = len(unik)
        for j in range(l_unik):
            temp2 = unik[j]
            if NCget_Fnorm(temp1 - temp2) < test_tol:
                j -= 1
                break
        if j == l_unik - 1:
            unik.append(temp1)
    return unik


def NCget_com_data(n_A, n_B, m_A, m_B, Pw):

    if n_A < n_B or m_A < n_A or m_B < n_B:
        raise Exception("n_A should not be less than n_B")

    H = NCgen_H(n_A, n_B, 1)
    H_AB = H
    H_BA = H.T

    X_A = NCgen_H(n_A, m_A, Pw)
    X_B = NCgen_H(n_B, m_B, Pw)

    Y_A = H_AB @ X_B  # plus noise
    Y_B = H_BA @ X_A  # plus noise

    U_0 = NCgen_H(n_B, n_B, Pw)
    U_1 = NCgen_H(n_B, m_A - n_B, Pw)
    U_2 = NCgen_H(n_B, m_B - n_B, Pw)

    U_01 = np.hstack((U_0, U_1))
    U_02 = np.hstack((U_0, U_2))

    X_B_prime = X_B + U_02
    Y_B_prime = Y_B + U_01

    return [X_A, X_B_prime, Y_A, Y_B_prime], [
        H,
        X_A,
        X_B,
        Y_A,
        Y_B,
        U_0,
        U_1,
        U_2,
        X_B_prime,
        Y_B_prime,
    ]


def NCget_HU(Alice, U_0_init):

    X_A, X_B_prime, Y_A, Y_B_prime = Alice

    n_B = np.shape(X_B_prime)[0]
    X_A_beta = X_A[:, n_B:]
    X_B_alpha_prime = X_B_prime[:, :n_B]
    X_B_beta_prime = X_B_prime[:, n_B:]
    Y_A_alpha = Y_A[:, :n_B]
    Y_A_beta = Y_A[:, n_B:]
    Y_B_beta_prime = Y_B_prime[:, n_B:]

    H_hat = Y_A_alpha @ (np.linalg.inv(X_B_alpha_prime - U_0_init))
    U_1_hat = Y_B_beta_prime - H_hat.T @ X_A_beta
    U_2_hat = (
        X_B_beta_prime - np.linalg.inv(NCherm(H_hat) @ H_hat) @ NCherm(H_hat) @ Y_A_beta
    )

    return [H_hat, U_0_init, U_1_hat, U_2_hat]


def NCget_grad(Alice, init_point):

    X_A, X_B_prime, Y_A, Y_B_prime = Alice
    H, U_0, U_1, U_2 = init_point

    n_B = np.shape(X_B_prime)[0]
    Y_A_alpha = Y_A[:, :n_B]
    Y_A_beta = Y_A[:, n_B:]
    Y_B_alpha_prime = Y_B_prime[:, :n_B]
    Y_B_beta_prime = Y_B_prime[:, n_B:]
    X_B_alpha_prime = X_B_prime[:, :n_B]
    X_B_beta_prime = X_B_prime[:, n_B:]
    X_A_alpha = X_A[:, :n_B]
    X_A_beta = X_A[:, n_B:]

    U_01 = np.hstack((U_0, U_1))
    U_02 = np.hstack((U_0, U_2))

    temp1 = (Y_A - H @ (X_B_prime - U_02)) @ NCherm(X_B_prime - U_02)
    temp2 = ((Y_B_prime - H.T @ X_A - U_01) @ NCherm(X_A)).T
    d_JH = -2 * temp1 - 2 * temp2

    temp3 = NCherm(H) @ (Y_A_alpha - H @ (X_B_alpha_prime - U_0))
    temp4 = Y_B_alpha_prime - H.T @ X_A_alpha - U_0
    d_JU0 = 2 * temp3 - 2 * temp4

    d_JU1 = -2 * (Y_B_beta_prime - H.T @ X_A_beta - U_1)

    d_JU2 = 2 * NCherm(H) @ (Y_A_beta - H @ (X_B_beta_prime - U_2))

    return NCget_Fnorm(d_JH), NCget_Fnorm(d_JU0), NCget_Fnorm(d_JU1), NCget_Fnorm(d_JU2)


def NCcheck_Ugrad(Alice, U_0_hat):
    init_point = NCget_HU(Alice, U_0_hat)
    ds = NCget_grad(Alice, init_point)
    d = max(ds)
    if d < test_tol:
        return 1
    else:
        return 0


def NCcheck_U(Alice, U_0):

    X_A, X_B_prime, Y_A, Y_B_prime = Alice

    n_B = np.shape(X_B_prime)[0]
    Y_A_alpha = Y_A[:, :n_B]
    Y_B_alpha_prime = Y_B_prime[:, :n_B]
    X_B_alpha_prime = X_B_prime[:, :n_B]
    X_A_alpha = X_A[:, :n_B]

    T1 = X_B_alpha_prime - U_0
    T2 = Y_B_alpha_prime - U_0
    check_1 = NCcheck_T(Alice, T1, T2)
    check_2 = NCcheck_Ugrad(Alice, U_0)

    temp2 = (X_B_alpha_prime - U_0).T @ (
        Y_B_alpha_prime - U_0
    ) - Y_A_alpha.T @ X_A_alpha

    if (check_1 and check_2) and NCget_Fnorm(temp2) < test_tol:
        # print('perfect U_0')
        # print(temp)
        return 1
    else:
        # print('imperfect U_0')
        return 0


def NCcheck_T(Alice, T1, T2):
    X_A, X_B_prime, Y_A, Y_B_prime = Alice

    n_B = np.shape(X_B_prime)[0]
    Y_A_alpha = Y_A[:, :n_B]
    Y_B_alpha_prime = Y_B_prime[:, :n_B]
    X_A_alpha = X_A[:, :n_B]
    X_B_alpha_prime = X_B_prime[:, :n_B]
    Z = Y_A_alpha.T @ X_A_alpha
    Y = X_B_alpha_prime - Y_B_alpha_prime

    if NCget_Fnorm(T1 - T2 - Y) < test_tol and NCget_Fnorm(T1.T @ T2 - Z) < test_tol:
        # print('T satisfies')
        return True
    else:
        # print('T does not satisfies')
        return False


def NCbsect_T1_linear(T1, Y, Z):
    i = 0
    while 1:
        T2_a = np.linalg.inv(T1.T) @ Z
        T2_b = T1 - Y
        T2 = 0.5 * (T2_a + T2_b)
        T1 = T2 + Y
        ll = NCget_Fnorm(T2_a - T2_b)
        # print(ll)
        if ll < conv_tol:
            # print('converged')
            return [T1, T2]
        i += 1
        if i > iter_lim:
            # print('did not converge')
            return [T1, T2]


def NCbsect_T1_nonlinear(T1, Y, Z):
    i = 0
    while 1:
        T2_a = np.linalg.inv(T1.T) @ Z
        T2_b = T1 - Y
        T2 = 0.5 * (T2_a + T2_b)
        T1 = (Z @ np.linalg.inv(T2)).T
        ll = NCget_Fnorm(T2_a - T2_b)
        # print(ll)
        if ll < conv_tol:
            # print('converged')
            return [T1, T2]
        i += 1
        if i > iter_lim:
            # print('did not converge')
            return [T1, T2]


def NCbsect_T2_linear(T2, Y, Z):
    i = 0
    while 1:
        T1_a = (Z @ np.linalg.inv(T2)).T
        T1_b = T2 + Y
        T1 = 0.5 * (T1_a + T1_b)
        T2 = T1 - Y
        ll = NCget_Fnorm(T1_a - T1_b)
        # print(ll)
        if ll < conv_tol:
            # print('converged')
            return [T1, T2]
        i += 1
        if i > iter_lim:
            # print('did not converge')
            return [T1, T2]


def NCbsect_T2_nonlinear(T2, Y, Z):
    i = 0
    while 1:
        T1_a = (Z @ np.linalg.inv(T2)).T
        T1_b = T2 + Y
        T1 = 0.5 * (T1_a + T1_b)
        T2 = np.linalg.inv(T1.T) @ Z
        ll = NCget_Fnorm(T1_a - T1_b)
        # print(ll)
        if ll < conv_tol:
            # print('converged')
            return [T1, T2]
        i += 1
        if i > iter_lim:
            # print('did not converge')
            return [T1, T2]


def NCget_init_T(Alice, U_0_init):

    X_A, X_B_prime, Y_A, Y_B_prime = Alice

    n_B = np.shape(X_B_prime)[0]
    Y_A_alpha = Y_A[:, :n_B]
    Y_B_alpha_prime = Y_B_prime[:, :n_B]
    X_A_alpha = X_A[:, :n_B]
    X_B_alpha_prime = X_B_prime[:, :n_B]
    Z = Y_A_alpha.T @ X_A_alpha
    Y = X_B_alpha_prime - Y_B_alpha_prime
    T1 = X_B_alpha_prime - U_0_init
    # T2 = Y_B_alpha_prime - U_0_init

    aT1_lin, aT2_lin = NCbsect_T1_linear(T1, Y, Z)
    bT1_nonlin, bT2_nonlin = NCbsect_T1_nonlinear(T1, Y, Z)
    # cT1_lin, cT2_lin = NCbsect_T2_linear(T2, Y, Z)
    # dT1_nonlin, dT2_nonlin = NCbsect_T2_nonlinear(T2, Y, Z)

    res = []
    if NCcheck_T(Alice, aT1_lin, aT2_lin):
        res.append((aT1_lin, aT2_lin))
    if NCcheck_T(Alice, bT1_nonlin, bT2_nonlin):
        res.append((bT1_nonlin, bT2_nonlin))
    # if NCcheck_T(Alice, cT1_lin, cT2_lin):
    #     res.append((cT1_lin, cT2_lin))
    # if NCcheck_T(Alice, dT1_nonlin, dT2_nonlin):
    #     res.append((dT1_nonlin, dT2_nonlin))
    return res


def NCmain1(n_A, m_A, n_B, m_B, Pw, R):

    Alice, We = NCget_com_data(n_A, n_B, m_A, m_B, Pw)
    U_0 = We[5]

    X_A, X_B_prime, Y_A, Y_B_prime = Alice
    Y_B_alpha_prime = Y_B_prime[:, :n_B]
    if not NCcheck_U(Alice, U_0):
        raise Exception("Original U_0 does not satisfy")
    if not NCcheck_Ugrad(Alice, U_0):
        raise Exception("Original U_0 does not satisfy")

    U_data_raw = []
    for i in range(R):
        U_0_init = NCgen_H(n_B, n_B, Pw)
        Ts = NCget_init_T(Alice, U_0_init)
        for T in Ts:
            U_data_raw.append(Y_B_alpha_prime - T[1])

    U_data = []
    for Us_raw in U_data_raw:
        if NCcheck_U(Alice, Us_raw):
            U_data.append(Us_raw)

    U_unik = NCget_unik(U_data)

    dist = [None] * len(U_unik)
    powpow = [None] * len(U_unik)
    for j, Us in enumerate(U_unik):
        ll = NCget_Fnorm(U_0 - Us)
        dist[j] = ll
        powpow[j] = NCget_Fnorm(Us) / (n_B * n_B)

    temp_powpow = abs(np.array(powpow) - Pw)
    sol = False
    if powpow:
        idx = np.argmin(temp_powpow)
        if NCget_Fnorm(U_unik[idx] - U_0) < test_tol:
            sol = True

    return dist, powpow, sol, We, U_unik, Alice
