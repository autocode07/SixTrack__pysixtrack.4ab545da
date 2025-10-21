from scipy.constants import epsilon_0
import numpy as np


def _get_transv_field_gauss_round(sigma, Delta_x, Delta_y, x, y, mathlib):
    exp = mathlib.exp
    sqrt = mathlib.sqrt
    pi = mathlib.pi

    r2 = (x - Delta_x) * (x - Delta_x) + (y - Delta_y) * (y - Delta_y)
    if r2 < 1e-20:
        temp = sqrt(r2) / (2.0 * pi * epsilon_0 * sigma)  # linearised
    else:
        temp = (1 - exp(-0.5 * r2 / (sigma * sigma))) / (
            2.0 * pi * epsilon_0 * r2
        )

    Ex = temp * (x - Delta_x)
    Ey = temp * (y - Delta_y)

    return Ex, Ey


get_transv_field_gauss_round = np.vectorize(
    _get_transv_field_gauss_round, excluded=["mathlib"]
)


def _get_transv_field_gauss_ellip(sigmax, sigmay, Delta_x, Delta_y, x, y,
    mathlib):
    """TODO: Implement this function"""
    pass


get_transv_field_gauss_ellip = np.vectorize(
    _get_transv_field_gauss_ellip, excluded=["mathlib"]
)


def _get_Ex_Ey_Gx_Gy_gauss(
    x, y, sigma_x, sigma_y, min_sigma_diff, skip_Gs, mathlib
):

    abs = mathlib.abs
    pi = mathlib.pi
    exp = mathlib.exp

    if abs(sigma_x - sigma_y) < min_sigma_diff:

        sigma = 0.5 * (sigma_x + sigma_y)
        Delta_x = 0.0
        Delta_y = 0.0

        Ex, Ey = get_transv_field_gauss_round(
            sigma, Delta_x, Delta_y, x, y, mathlib
        )

        if not skip_Gs:
            if abs(x) + abs(y) < min_sigma_diff:
                Gx = 0.0
                Gy = 0.0
            else:
                Gx = (
                    1
                    / (2.0 * (x * x + y * y))
                    * (
                        y * Ey
                        - x * Ex
                        + 1.0
                        / (2 * pi * epsilon_0 * sigma * sigma)
                        * x
                        * x
                        * exp(-(x * x + y * y) / (2.0 * sigma * sigma))
                    )
                )
                Gy = (
                    1.0
                    / (2 * (x * x + y * y))
                    * (
                        x * Ex
                        - y * Ey
                        + 1.0
                        / (2 * pi * epsilon_0 * sigma * sigma)
                        * y
                        * y
                        * exp(-(x * x + y * y) / (2.0 * sigma * sigma))
                    )
                )
    else:

        sigma_x = sigma_x
        sigma_y = sigma_y
        Delta_x = 0.0
        Delta_y = 0.0

        Ex, Ey = get_transv_field_gauss_ellip(
            sigma_x, sigma_y, Delta_x, Delta_y, x, y, mathlib
        )

        Sig_11 = sigma_x * sigma_x
        Sig_33 = sigma_y * sigma_y
        if not skip_Gs:
            Gx = (
                -1.0
                / (2 * (Sig_11 - Sig_33))
                * (
                    x * Ex
                    + y * Ey
                    + 1.0
                    / (2 * pi * epsilon_0)
                    * (
                        sigma_y
                        / sigma_x
                        * exp(-x * x / (2 * Sig_11) - y * y / (2 * Sig_33))
                        - 1.0
                    )
                )
            )
            Gy = (
                1.0
                / (2 * (Sig_11 - Sig_33))
                * (
                    x * Ex
                    + y * Ey
                    + 1.0
                    / (2 * pi * epsilon_0)
                    * (
                        sigma_x
                        / sigma_y
                        * exp(-x * x / (2 * Sig_11) - y * y / (2 * Sig_33))
                        - 1.0
                    )
                )
            )

    if skip_Gs:
        return Ex, Ey
    else:
        return Ex, Ey, Gx, Gy


get_Ex_Ey_Gx_Gy_gauss = np.vectorize(
    _get_Ex_Ey_Gx_Gy_gauss, excluded=["mathlib"]
)
