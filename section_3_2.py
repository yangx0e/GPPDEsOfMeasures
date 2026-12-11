"""Section 3.2. An MFG with common noise on the one-dimensional torus."""

# %% Parameters

from copy import copy
from pathlib import Path
from types import SimpleNamespace
import json

import jax
import jax.numpy as jnp
from jax import lax, vmap
from jax.scipy.sparse.linalg import gmres
from jax.scipy.special import i0e
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

jax.config.update("jax_enable_x64", True)

cfg = SimpleNamespace(
    # Mean field game
    T=1.0,       # Terminal time.
    nu=0.05,     # Individual diffusion coefficient (noise amplitude sqrt(2*nu)).
    beta=0.05,   # Common diffusion coefficient (noise amplitude sqrt(2*beta)).
    a=0.1,       # Weight of the pairwise interaction in the running cost.
    lam=2.0,     # Weight of the congestion term in the running cost.

    # GP approximation
    Nm=2048,        # Number of collocation measures.
    Nx=25,          # Number of collocation states per measure on the torus.
    n_freq=4,       # Number of Fourier frequencies, each with a cosine and a sine.
    ell_x=1,        # Length scale of the periodic state kernel.
    ell_m=1,        # Length scale of the measure kernel in feature space.
    nugget=1.0e-8,  # Regularization added to the diagonal of the full kernel matrix.
    N_quad=128,     # Number of quadrature points for integrals on the torus.
    seed=95117,     # Random seed for sampling the collocation measures.

    # Backward integration of the collocation ODEs
    rtol=1.0e-8,   # Relative error tolerance for DOP853.
    atol=1.0e-10,  # Absolute error tolerance for DOP853.

    # Comparison with the reference solution
    N_test=1024,          # Number of independent test measures.
    Nx_test=64,           # Number of comparison states on the torus. Must divide Nx_FD.
    test_seed=202609203,  # Random seed for sampling the test measures.
    N_times=40,           # Number of equally spaced comparison times, including 0 and T.

    # Finite difference reference solver
    Nx_FD=1024,             # Number of spatial grid points on the torus.
    steps_per_interval=27,  # Time steps between consecutive comparison times.
    tol=8.0e-9,             # Newton stopping tolerance for the scaled HJB-FP residual.
    gmres_restart=12,       # Krylov basis size before restarting GMRES.
    gmres_maxiter=25,       # Maximum number of GMRES cycles per Newton step.
)
times = np.linspace(0, cfg.T, cfg.N_times)
output = Path("outputs/section32")


# %% Probability measures on the torus
def sample_measure_coeffs(N, seed):
    """Sample the coefficients of N probability measures on the torus.

    Each measure is a mixture of two von Mises distributions.

    Parameters
    ----------
    N : int, scalar
        Number of independent measures to generate.
    seed : int, scalar
        Random seed for reproducing the same measures.

    Returns
    -------
    coeffs : jax.Array, shape (N, N_coeff)
        N_coeff counts the coefficients (c1, c2, kappa1, kappa2, w) of one measure.
        The centers c1 and c2 are uniform on [0, 1), the concentrations
        kappa1 and kappa2 are uniform on [1, 3), and w is uniform on
        [0.2, 0.8). The two mixture weights are w and 1 - w.
    """
    rng = np.random.default_rng(seed)
    p = rng.uniform(size=(N, 5))

    centers = p[:, :2]
    concentrations = 1 + 2 * p[:, 2:4]
    weights = 0.2 + 0.6 * p[:, 4]

    return jnp.column_stack((centers, concentrations, weights))


def density(coeffs, y):
    """Evaluate the density of one two-component von Mises mixture on the torus.

    Parameters
    ----------
    coeffs : array_like, shape (N_coeff,)
        One row of sample_measure_coeffs: (c1, c2, kappa1, kappa2, w). The component
        weights are w and 1 - w.
    y : jax.Array, shape (Ny,)
        Points on the torus at which to evaluate the density.

    Returns
    -------
    rho : jax.Array, shape (Ny,)
        Entry j is the density at y[j], not the probability mass of a grid cell.
    """
    centers, kappa, w = coeffs[:2], coeffs[2:4], coeffs[4]
    phase = 2 * jnp.pi * (y[:, None] - centers)
    # Each column is one normalized density. For kappa >= 0,
    # i0e(kappa) = exp(-kappa) * I0(kappa), so the exponential factors cancel.
    components = jnp.exp(kappa * (jnp.cos(phase) - 1)) / i0e(kappa)
    return components @ jnp.array([w, 1 - w])


# %% GP approximation at a fixed time
def kernel_matrix(kernel, x, y):
    """Evaluate a scalar kernel on all pairs of inputs.

    Parameters
    ----------
    kernel : callable
        Function of two points returning a scalar covariance.
    x : array_like, shape (N,) or (N, d)
        First set of scalar or d-dimensional inputs.
    y : array_like, shape (M,) or (M, d)
        Second set of inputs.

    Returns
    -------
    K : jax.Array, shape (N, M)
        Entry (i, j) is kernel(x[i], y[j]).
    """
    row = vmap(kernel, in_axes=(None, 0))
    return vmap(row, in_axes=(0, None))(x, y)


class Ut:
    """Represent the GP approximation of the value function at a fixed time.

    The collocation points and kernel matrices are fixed. Call update(Y) to obtain the
    posterior mean for a given vector of solution values. Rows correspond to measures
    and columns to states.

    Parameters
    ----------
    x : array_like, shape (Nx,)
        Collocation states on the torus.
    measures : array_like, shape (Nm, N_coeff)
        One row of mixture coefficients per collocation measure.
    cfg : SimpleNamespace
        Number of frequencies n_freq, kernel lengths ell_x and ell_m,
        regularization nugget, and number of quadrature points N_quad.
        The feature dimension is M = 2 * n_freq.
    """

    def __init__(self, x, measures, cfg):
        if min(cfg.ell_x, cfg.ell_m, cfg.nugget) <= 0:
            raise ValueError("Kernel lengths and regularization must be positive.")
        if not isinstance(cfg.n_freq, (int, np.integer)) or cfg.n_freq < 1:
            raise ValueError("n_freq must be a positive integer.")
        self.n_freq = cfg.n_freq
        self.x = jnp.asarray(x)
        self.y = jnp.arange(cfg.N_quad) / cfg.N_quad
        self.ell_x, self.ell_m = cfg.ell_x, cfg.ell_m
        self.dy = 1 / len(self.y)
        self.rho = vmap(density, in_axes=(0, None))(measures, self.y)
        # For each measure m_i, approximate the integral of f against m_i by
        # sum_j f(y_j) * rho_i(y_j) * dy. Each row stores these quadrature weights.
        # Shape: (Nm, N_quad).
        self.quad_weights = self.rho * self.dy

        # Feature functions and their derivatives, each of shape (N_quad, M).
        # Entry psi[j, l] is the value of feature function l at y_j. M = 2 * n_freq.
        self.psi, self.dpsi, self.ddpsi = self.feature_functions(self.y)

        # z has shape (Nm, M). Row i is the feature vector w_M(m_i) of measure m_i.
        # Each z[i, l] approximates the integral of psi_l(y) against m_i(dy).
        self.z = self.quad_weights @ self.psi

        self.K_m = kernel_matrix(self.km, self.z, self.z)
        self.K_x = kernel_matrix(self.kx, self.x, self.x)
        lambda_m, self.Q_m = jnp.linalg.eigh(self.K_m)
        lambda_x, self.Q_x = jnp.linalg.eigh(self.K_x)
        # Broadcasting (Nm, 1) and (1, Nx) gives a denominator of shape (Nm, Nx).
        self.denominator = lambda_m[:, None] * lambda_x[None, :] + cfg.nugget

        # Spatial derivatives at the collocation and quadrature points.
        dx = jax.grad(self.kx)
        self.dK_x = kernel_matrix(dx, self.x, self.x)
        self.ddK_x = kernel_matrix(jax.grad(dx), self.x, self.x)
        self.dK_quad = kernel_matrix(dx, self.y, self.x)

        # The collocation measures are fixed, so both integrals are independent of time.
        # Shapes: (Nm, N_quad) @ (N_quad, M) -> (Nm, M).
        # Row i of int_ddpsi_m approximates \int psi''(y) m_i(dy) in the diffusion term.
        self.int_ddpsi_m = self.quad_weights @ self.ddpsi
        # Row i of common_noise_direction approximates v_i = \int psi'(y) m_i(dy).
        common_noise_direction = self.quad_weights @ self.dpsi

        # The common-noise integrals of D_x D_m U and D_mm^2 U require the first
        # and second derivatives of K_m along v_i in its first argument.
        # Both matrices are independent of time, so we compute them only once.
        # p_{ij} = v_i^\top (z_j - z_i) / \ell_m^2
        # DvK[i,j]  = v_i^\top \nabla_1 k_m(z_i,z_j)
        #           = k_m(z_i,z_j) p_{ij}
        # DvvK[i,j] = v_i^\top \nabla_1^2 k_m(z_i,z_j) v_i
        #           = k_m(z_i,z_j) (p_{ij}^2 - \|v_i\|^2 / \ell_m^2)
        self.DvK = self.Dv_Km(common_noise_direction)    # (Nm, Nm), used in int_DxmU_m
        self.DvvK = self.Dvv_Km(common_noise_direction)  # (Nm, Nm), used in int_DmmU_m

        # update(Y) sets the GP coefficients of shape (Nm, Nx) at a given time.
        self.alpha = None

    def feature_functions(self, y):
        """Evaluate the Fourier feature functions and their first two derivatives in y.

        Parameters
        ----------
        y : array_like, scalar or shape (Ny,)
            One point or Ny points on the torus.

        Returns
        -------
        psi : jax.Array, shape (M,) or (Ny, M)
            Cosine and sine pairs ordered by frequency, with M = 2 * n_freq.
            For multiple points, each row corresponds to one point.
        dpsi : jax.Array, same shape as psi
            First derivative of each feature function with respect to y.
        ddpsi : jax.Array, same shape as psi
            Second derivative of each feature function with respect to y.
        """
        y = jnp.asarray(y)
        omega = 2 * jnp.pi * jnp.arange(1, self.n_freq + 1)
        phase = y[..., None] * omega
        c, s = jnp.cos(phase), jnp.sin(phase)

        shape = y.shape + (2 * self.n_freq,)
        # For each y, stack and reshape give [cos(2*pi*y), sin(2*pi*y), cos(4*pi*y), sin(4*pi*y), ...].
        psi = jnp.stack((c, s), axis=-1).reshape(shape)
        dpsi = jnp.stack((-omega * s, omega * c), axis=-1).reshape(shape)
        ddpsi = -psi * jnp.repeat(omega**2, 2)
        return psi, dpsi, ddpsi

    def encode(self, m):
        """Compute the feature vector of one measure by periodic quadrature.

        Parameters
        ----------
        m : array_like, shape (N_coeff,)
            Mixture coefficients of the measure.

        Returns
        -------
        z : jax.Array, shape (M,)
            Integrals of the feature functions against the measure.
        """
        quad_weights = density(m, self.y) * self.dy
        return quad_weights @ self.psi

    def kx(self, x, x_prime):
        """Evaluate the periodic covariance kernel in the state variable.

        Parameters
        ----------
        x, x_prime : float, scalar
            Two states on the torus.

        Returns
        -------
        jax.Array, scalar
            Covariance between the two states.
        """
        return jnp.exp((jnp.cos(2 * jnp.pi * (x - x_prime)) - 1) / self.ell_x**2)

    def km(self, z, z_prime):
        """Evaluate the measure kernel in feature coordinates.

        Parameters
        ----------
        z, z_prime : array_like, shape (M,)
            Feature vectors of two measures.

        Returns
        -------
        jax.Array, scalar
            Gaussian kernel evaluated at the two feature vectors.
        """
        return jnp.exp(-0.5 * jnp.sum((z - z_prime)**2) / self.ell_m**2)

    def compute_coefficients(self, Y):
        """Solve the regularized GP system using the two cached eigendecompositions.

        Parameters
        ----------
        Y : array_like, shape (Nm * Nx,) or (Nm, Nx)
            Solution values at one time, ordered by measure and then by state.

        Returns
        -------
        alpha : jax.Array, shape (Nm, Nx)
            Kernel coefficients satisfying K_m @ alpha @ K_x.T + nugget * alpha = Y,
            with Y reshaped to (Nm, Nx).
        """
        Y = jnp.reshape(Y, (len(self.z), len(self.x)))
        C = self.Q_m.T @ Y @ self.Q_x
        B = C / self.denominator
        return self.Q_m @ B @ self.Q_x.T

    def update(self, Y):
        """Construct the GP posterior mean at one time.

        Parameters
        ----------
        Y : array_like, shape (Nm * Nx,) or (Nm, Nx)
            Current solution values at the collocation points.

        Returns
        -------
        Ut
            A new approximation with updated coefficients. The fixed matrices are
            shared with the original object.
        """
        u = copy(self)
        u.alpha = self.compute_coefficients(Y)
        return u

    def evaluate(self, x, m):
        """Evaluate the posterior mean for every query measure and state.

        Parameters
        ----------
        x : float or array_like, shape (Nx_test,)
            One state or a vector of query states.
        m : array_like, shape (N_coeff,) or (Nm_test, N_coeff)
            Mixture coefficients of one or more query measures.

        Returns
        -------
        values : jax.Array
            Shape (Nm_test, Nx_test) for batched inputs. A single measure or scalar
            state removes the corresponding axis. Two single inputs give a scalar.
        """
        z = vmap(self.encode)(jnp.atleast_2d(m))
        K_m = kernel_matrix(self.km, z, self.z)
        K_x = kernel_matrix(self.kx, jnp.atleast_1d(x), self.x)
        values = K_m @ self.alpha @ K_x.T
        return values.reshape(jnp.shape(m)[:-1] + jnp.shape(x))

    def Dx(self):
        """Differentiate the posterior mean with respect to the state.

        Returns
        -------
        jax.Array, shape (Nm, Nx)
            First state derivative at each collocation pair.
        """
        return self.K_m @ self.alpha @ self.dK_x.T

    def Dxx(self):
        """Differentiate the posterior mean twice with respect to the state.

        Returns
        -------
        jax.Array, shape (Nm, Nx)
            Second state derivative at each collocation pair.
        """
        return self.K_m @ self.alpha @ self.ddK_x.T

    def Dx_quad(self):
        """Evaluate the state gradient needed in the transport integral.

        Returns
        -------
        jax.Array, shape (Nm, N_quad)
            Entry (i, q) is the state derivative at quadrature point y[q] for
            collocation measure i.
        """
        return self.K_m @ self.alpha @ self.dK_quad.T

    def _Dv_log_Km(self, v):
        """Compute the common factor in the two Gaussian kernel derivatives.

        Both v and z have shape (Nm, M). The result has shape (Nm, Nm), with
        entry (i, j) equal to v[i] dot (z[j] - z[i]) / ell_m**2.
        """
        # A = v @ self.z.T has shape (Nm, Nm), with A[i, j] = v[i] dot z[j].
        # Compute its diagonal directly and keep it as a column vector.
        vz = jnp.sum(v * self.z, axis=1, keepdims=True)  # (Nm, 1)
        # Broadcasting across columns subtracts A[i, i] from every entry in row i.
        return (v @ self.z.T - vz) / self.ell_m**2

    def Dv_Km(self, v):
        """Differentiate the measure kernel in its first argument along v.

        Parameters
        ----------
        v : array_like, shape (Nm, M)
            Row i gives the direction at the feature vector z[i].

        Returns
        -------
        jax.Array, shape (Nm, Nm)
            Entry (i, j) is v[i] dot grad_1 km(z[i], z[j]).
        """
        return self.K_m * self._Dv_log_Km(v)

    def Dvv_Km(self, v):
        """Compute the second directional derivative in the first kernel argument.

        Parameters
        ----------
        v : array_like, shape (Nm, M)
            Row i gives the fixed direction at the feature vector z[i].

        Returns
        -------
        jax.Array, shape (Nm, Nm)
            Entry (i, j) is v[i].T @ Hessian_1 km(z[i], z[j]) @ v[i].
        """
        dlog = self._Dv_log_Km(v)                      # (Nm, Nm)
        norm_sq = jnp.sum(v**2, axis=1, keepdims=True)  # (Nm, 1)
        return self.K_m * (dlog**2 - norm_sq / self.ell_m**2)

    def Dz(self, v):
        """Differentiate the posterior mean along a direction in feature space.

        Parameters
        ----------
        v : array_like, shape (Nm, M)
            Direction for each collocation measure.

        Returns
        -------
        jax.Array, shape (Nm, Nx)
            Entry (i, j) is the feature gradient at collocation pair (i, j) dotted
            with v[i].
        """
        return self.Dv_Km(v) @ self.alpha @ self.K_x.T

    def Dm(self, x, m, y):
        """Evaluate the Lions derivative at one or more population states y.

        Parameters
        ----------
        x : float, scalar
            Individual state.
        m : array_like, shape (N_coeff,)
            Mixture coefficients of the population measure.
        y : array_like, scalar or shape (Ny,)
            Population states on the torus.

        Returns
        -------
        jax.Array, scalar or shape (Ny,)
            Lions derivative at each y, obtained by taking the inner product of
            the posterior gradient in feature space with the derivatives of the feature functions.
        """
        k_x = vmap(self.kx, in_axes=(None, 0))(x, self.x)

        def value(z):
            """Evaluate the posterior at fixed x for a feature vector z."""
            k_m = vmap(self.km, in_axes=(None, 0))(z, self.z)
            return k_m @ self.alpha @ k_x

        _, dpsi, _ = self.feature_functions(y)
        return dpsi @ jax.grad(value)(self.encode(m))

    def int_DmmU_m(self):
        r"""Compute the double integral of the second measure derivative.

        The master equation multiplies this integral by -beta in rhs().

        Returns
        -------
        jax.Array, shape (Nm, Nx)
            Entry (i, a) approximates
            \iint_{\mathbb T^2} D^2_{mm}\widehat U(t,x_a,m_i,y,y') m_i(dy) m_i(dy').
        """
        # Integrating in y and y' gives v_i.T @ Hessian_z(gamma_t) @ v_i.
        return self.DvvK @ self.alpha @ self.K_x.T

    def int_DxmU_m(self):
        r"""Integrate the mixed state-measure derivative against the population measure.

        The master equation multiplies this integral by -2*beta in rhs().

        Returns
        -------
        jax.Array, shape (Nm, Nx)
            Entry (i, a) approximates
            \int_{\mathbb T} \partial_x D_m\widehat U(t,x_a,m_i,y) m_i(dy).
        """
        # Integrating in y gives v_i.T @ grad_z(partial_x gamma_t).
        return self.DvK @ self.alpha @ self.dK_x.T


# %% The game and the master equation
class CommonNoiseMFG:
    """Define the costs and the master equation for the game on the torus.

    Parameters
    ----------
    cfg : SimpleNamespace
        Diffusion coefficients nu and beta and running cost parameters a and lam.
    """
    def __init__(self, cfg):
        self.nu, self.beta = cfg.nu, cfg.beta
        self.diffusion = self.nu + self.beta
        self.a, self.lam = cfg.a, cfg.lam

    def J(self, r):
        """Evaluate the periodic smoothing kernel in the costs.

        Parameters
        ----------
        r : scalar or array_like
            Differences between states on the torus.

        Returns
        -------
        jax.Array
            Kernel values with the same shape as r.
        """
        return jnp.exp(jnp.cos(2 * jnp.pi * r) - 1)

    def F(self, x, y, quad_weights):
        """Compute the running cost for each measure and state.

        Parameters
        ----------
        x : array_like, shape (Nx,)
            Individual states.
        y : array_like, shape (N_quad,)
            Uniform quadrature points on the torus.
        quad_weights : array_like, shape (Nm, N_quad)
            Density values multiplied by the grid spacing, one row per measure.

        Returns
        -------
        jax.Array, shape (Nm, Nx)
            Sum of the interaction and congestion costs.
        """
        log_Jm = jnp.log(quad_weights @ self.J(y[:, None] - y[None, :]))
        congestion = log_Jm @ self.J(x[:, None] - y[None, :]).T / len(y)
        interaction = quad_weights @ (1 - jnp.cos(2 * jnp.pi * (x[:, None] - y[None, :]))).T
        return self.lam * congestion + self.a * interaction

    def G(self, x, y, quad_weights):
        """Compute the terminal cost for each measure and state.

        Parameters
        ----------
        x : array_like, shape (Nx,)
            Individual states.
        y : array_like, shape (N_quad,)
            Uniform quadrature points on the torus.
        quad_weights : array_like, shape (Nm, N_quad)
            Density values multiplied by the grid spacing, one row per measure.

        Returns
        -------
        jax.Array, shape (Nm, Nx)
            Population density smoothed by the periodic kernel J.
        """
        return quad_weights @ self.J(x[:, None] - y[None, :]).T

    def rhs(self, u, F):
        """Evaluate the master equation at the collocation points.

        Parameters
        ----------
        u : Ut
            GP posterior mean reconstructed from the current solution values.
        F : array_like, shape (Nm, Nx)
            Running costs at the collocation points.

        Returns
        -------
        dY : jax.Array, shape (Nm * Nx,)
            Time derivatives of the collocation values, ordered by measure and then
            by state.
        """
        dY = 0.5 * u.Dx()**2 - self.diffusion * u.Dxx() - F

        # The transport and diffusion integrals share the same feature gradient.
        # Their sum is grad_z gamma_t(x, z_i) dot w_i(t), where
        # w_i(t) = \int [U_x(t,y,m_i) psi'(y) - (nu + beta) psi''(y)] m_i(dy).
        # Only the transport integral depends on the current GP approximation.
        U_x = u.Dx_quad()  # (Nm, N_quad)
        transport_diffusion_direction = (
            (u.quad_weights * U_x) @ u.dpsi - self.diffusion * u.int_ddpsi_m
        )  # (Nm, M)
        dY += u.Dz(transport_diffusion_direction)

        # The common-noise integrals use the fixed directions v_i computed in Ut.
        dY -= self.beta * u.int_DmmU_m()
        dY -= 2 * self.beta * u.int_DxmU_m()
        return dY.ravel()


# %% GP solution at the comparison points
def solve_master_equation():
    """Integrate the collocation values backward and evaluate the GP on the test set.

    The configuration cfg specifies the collocation grid, test sample and solver
    tolerances.

    Returns
    -------
    dict
        The keys times and x contain the comparison times and states. The array
        values has shape (N_times, N_test, Nx_test), ordered by time, measure and state.
    """
    # At each collocation pair (x_a, m_i), the ODE starts from
    # Y_ia(T) = G(x_a, m_i). F and G have shape (Nm, Nx), with states along columns.
    mfg = CommonNoiseMFG(cfg)
    x = jnp.arange(cfg.Nx) / cfg.Nx
    gp = Ut(x, sample_measure_coeffs(cfg.Nm, cfg.seed), cfg)
    F = mfg.F(x, gp.y, gp.quad_weights)
    Y_T = mfg.G(x, gp.y, gp.quad_weights).ravel()

    @jax.jit
    def rhs(t, Y):
        """Map time t and the flat vector Y to its derivative for DOP853."""
        return mfg.rhs(gp.update(Y), F)

    # DOP853 stores one flattened Y(t) per column, from T back to 0.
    # sol.y has shape (Nm * Nx, N_times).
    sol = solve_ivp(rhs, (cfg.T, 0.0), np.asarray(Y_T), method="DOP853",
                    t_eval=times[::-1], rtol=cfg.rtol, atol=cfg.atol)
    if not sol.success:
        raise RuntimeError(sol.message)

    # Evaluate the GP and the reference solution on the same independent test set.
    # test[i] holds the coefficients of measure m_i. Shape: (N_test, N_coeff).
    # x_test[j] = j / Nx_test for j = 0, ..., Nx_test - 1. Shape: (Nx_test,).
    # We omit x = 1 because it coincides with x = 0 on the torus.
    test = sample_measure_coeffs(cfg.N_test, cfg.test_seed)
    x_test = jnp.arange(cfg.Nx_test) / cfg.Nx_test

    # For one Y(t), the GP returns an (N_test, Nx_test) matrix. Apply this
    # reconstruction to every time using vmap, without solving the PDE again.
    predict = vmap(lambda Y: gp.update(Y).evaluate(x_test, test))
    # Transpose and reverse time to get (N_times, Nm * Nx) in increasing time order.
    # values[k, i, j] approximates U(times[k], x_test[j], m_i).
    # Shape: (N_times, N_test, Nx_test).
    values = predict(jnp.asarray(sol.y.T[::-1]))
    return dict(values=np.asarray(values), times=times, x=np.asarray(x_test))


# %% Spatial discretization of the reference HJB and FP equations
class FiniteDifferenceMFG:
    """Discretize the deterministic HJB-FP system in the translated coordinates.

    Parameters
    ----------
    model : CommonNoiseMFG
        Game parameters and smoothing kernel.
    n : int
        Number of equally spaced spatial points on the torus.
    """

    def __init__(self, model, n):
        self.model = model
        self.n, self.h = n, 1 / n
        self.x = jnp.arange(n) / n
        # J is fixed. Include the quadrature weight h in its Fourier transform
        # once, so int_J_m does not multiply by h again.
        self.J_fft = self.h * jnp.fft.rfft(model.J(self.x))  # (n // 2 + 1,)
        self.co = jnp.cos(2 * jnp.pi * self.x)
        self.si = jnp.sin(2 * jnp.pi * self.x)

        # Eigenvalues of the periodic negative discrete Laplacian in rfft order.
        k = jnp.arange(n // 2 + 1)
        self.neg_laplacian_eigenvalues = 4 * jnp.sin(jnp.pi * k / n)**2 / self.h**2

    def int_J_m(self, m):
        r"""Evaluate the integral of J(x-y) m(y) over the torus at every grid point.

        For x_i = i*h and h = 1/n, we approximate
            \int_{\mathbb T} J(x_i-y) m(y) dy
            by h \sum_{j=0}^{n-1} J(x_i-x_j) m(x_j).

        Since J is periodic, J(x_i-x_j) depends only on (i-j) modulo n.
        The sum is a circular convolution, so we compute it by FFT without
        forming the (n, n) matrix of kernel values.

        Parameters
        ----------
        m : array_like, shape (..., n)
            Values of the function to integrate on the periodic grid.
            For the terminal cost, m is the population density. The congestion
            cost applies the same integral again to log(int_J_m(m)).

        Returns
        -------
        jax.Array, shape (..., n)
            Entry [..., i] approximates the integral at x_i for each input.
        """
        # Both the Fourier product and rfft(m) have shape (..., n // 2 + 1).
        return jnp.fft.irfft(jnp.fft.rfft(m) * self.J_fft, n=self.n)

    def running_cost(self, m):
        """Evaluate the running cost on the reference grid.

        Parameters
        ----------
        m : array_like, shape (..., n)
            Density values on the periodic grid.

        Returns
        -------
        jax.Array, shape (..., n)
            Running cost at every grid point.
        """
        pair = jnp.mean(m, axis=-1, keepdims=True)
        pair -= ((m @ self.co)[..., None] * self.co + (m @ self.si)[..., None] * self.si) / self.n
        return self.model.lam * self.int_J_m(jnp.log(self.int_J_m(m))) + self.model.a * pair

    def spatial_HJB(self, u):
        """Discretize the diffusion and quadratic Hamiltonian at one time.

        Parameters
        ----------
        u : array_like, shape (n,)
            Value function on the periodic grid.

        Returns
        -------
        jax.Array, shape (n,)
            Negative diffusion plus the upwind Hamiltonian, before subtracting the
            running cost.
        """
        left, right = jnp.roll(u, 1), jnp.roll(u, -1)
        D_minus = (3 * u - 4 * left + jnp.roll(u, 2)) / (2 * self.h)
        D_plus = (-3 * u + 4 * right - jnp.roll(u, -2)) / (2 * self.h)
        lap = (left - 2 * u + right) / self.h**2
        p = jnp.where(D_minus > 0, D_minus, 0.)
        q = jnp.where(D_plus < 0, D_plus, 0.)
        return -self.model.nu * lap + 0.5 * (p**2 + q**2)

    def spatial_HJB_FP(self, u, m):
        """Compute the spatial terms of both equations at one time.

        Parameters
        ----------
        u, m : array_like, shape (n,)
            Value function and density on the periodic grid.

        Returns
        -------
        HJB, FP : jax.Array, each of shape (n,)
            Spatial HJB term including the running cost, and the FP term.
        """
        HJB, transpose = jax.vjp(self.spatial_HJB, u)
        return HJB - self.running_cost(m), transpose(m)[0]

    def full_fields(self, Z, initial):
        """Recover u and m at all Nt + 1 grid times, each of shape (Nt + 1, n).

        Z has shape (2, Nt, n) and initial has shape (n,). The initial density
        is prescribed, but the terminal value depends on the unknown m^Nt.
        """
        u, m = Z
        return jnp.vstack((u, self.int_J_m(m[-1]))), jnp.vstack((initial, m))

    def HJB_FP(self, Z, initial, dt):
        """Assemble one HJB and one FP residual per Crank-Nicolson time step.

        Parameters
        ----------
        Z : array_like, shape (2, Nt, n)
            Nt is the number of time steps, with grid times t_0, ..., t_Nt = T.
            For k = 0, ..., Nt - 1, Z[0, k] stores u^k and Z[1, k] stores m^(k+1).
        initial : array_like, shape (n,)
            Prescribed initial density.
        dt : float
            Time step.

        Returns
        -------
        jax.Array, shape (2, Nt, n)
            Row k of each residual corresponds to the interval [t_k, t_(k+1)].
        """
        u, m = self.full_fields(Z, initial)
        HJB, FP = vmap(self.spatial_HJB_FP)(u, m)
        backward = u[:-1] - u[1:] + 0.5 * dt * (HJB[:-1] + HJB[1:])
        forward = m[1:] - m[:-1] + 0.5 * dt * (FP[1:] + FP[:-1])
        return jnp.stack((backward, forward))

    def heat_preconditioner(self, rhs, dt):
        r"""Apply P^{-1} to a right-hand side of the Newton system.

        P keeps the time differences, diffusion and linearized boundary
        conditions. Only the preconditioner omits the other spatial terms.

        Parameters
        ----------
        rhs : array_like, shape (2, Nt, n)
            Right-hand sides of the HJB and FP equations, in that order.
        dt : float
            Time step.

        Returns
        -------
        jax.Array, shape (2, Nt, n)
            Corrections to u^0, ..., u^(Nt-1) and m^1, ..., m^Nt for P.
        """
        # Each spatial Fourier mode solves a scalar Crank-Nicolson equation:
        # (1 + a) w_new = (1 - a) w_old + b,  a = dt * nu * lambda / 2.
        # Here lambda is the eigenvalue of -Delta_h for this mode.
        a = 0.5 * dt * self.model.nu * self.neg_laplacian_eigenvalues
        weight = 1 / (1 + a)  # (n // 2 + 1,)

        def heat_step(w_old, b):
            w_new = (2 * weight - 1) * w_old + weight * b
            return w_new, w_new

        # Each transformed field has shape (Nt, n // 2 + 1).
        rhs_u, rhs_m = jnp.fft.rfft(rhs, axis=-1)

        # Forward FP sweep: delta m^0 = 0 since the initial density is fixed.
        dm_T, dm = lax.scan(heat_step, jnp.zeros_like(rhs_m[0]), rhs_m)

        # Backward HJB sweep: delta u^Nt = J * delta m^Nt (periodic convolution).
        du_T = self.J_fft * dm_T
        _, du = lax.scan(heat_step, du_T, rhs_u, reverse=True)
        return jnp.fft.irfft(jnp.stack((du, dm)), n=self.n, axis=-1)

    def newton_direction(self, Z, initial, dt, residual):
        """Solve DR(Z) delta = -R(Z) by left-preconditioned GMRES.

        Parameters
        ----------
        Z, residual : array_like, shape (2, Nt, n)
            Current Newton iterate and its coupled HJB-FP residual R(Z).
        initial : array_like, shape (n,)
            Prescribed initial density.
        dt : float
            Time step.

        Returns
        -------
        jax.Array, shape (2, Nt, n)
            Newton correction in the same order as Z.
        """
        # Since P is independent of Z, linearizing P^{-1} R gives P^{-1} DR.
        # Include the time sweeps in the linearization so JAX can transpose
        # the resulting operator for GMRES.
        def equations(z):
            r = self.HJB_FP(z.reshape(Z.shape), initial, dt)
            return self.heat_preconditioner(r, dt).ravel()

        _, matvec = jax.linearize(equations, Z.ravel())

        # Reuse R(Z) from the Newton iteration. GMRES measures the relative
        # residual against ||P^{-1} R(Z)||.
        rhs = self.heat_preconditioner(residual, dt).ravel()
        err = jnp.max(jnp.abs(residual)) / dt
        rtol = jnp.clip(0.005 * err, 5.0e-8, 0.015)
        delta, _ = gmres(
            matvec, -rhs,
            tol=rtol, atol=0.0, restart=cfg.gmres_restart, maxiter=cfg.gmres_maxiter,
            solve_method="incremental",
        )
        return delta.reshape(Z.shape)


# %% Preconditioned Newton-GMRES iteration
def solve_mfg(fd, initial, guess, dt, max_steps=18):
    """Solve the coupled space-time system by preconditioned Newton-GMRES.

    Parameters
    ----------
    fd : FiniteDifferenceMFG
        Spatial discretization with n periodic points.
    initial : array_like, shape (n,)
        Prescribed initial density.
    guess : array_like, shape (2, Nt, n)
        Initial guess for u^0, ..., u^(Nt-1) and m^1, ..., m^Nt over Nt steps.
    dt : float
        Time step.
    max_steps : int, optional
        Maximum number of Newton updates.

    Returns
    -------
    Z : jax.Array, shape (2, Nt, n)
        Last Newton iterate. Check the diagnostics before using the solution.
    diagnostics : jax.Array, shape (N_diag,)
        N_diag counts the diagnostics: final scaled residual norm, maximum mass error
        and minimum density over the space-time grid, in that order.
    """
    def update(state):
        Z, r, iteration = state
        Z = Z + fd.newton_direction(Z, initial, dt, r)
        return Z, fd.HJB_FP(Z, initial, dt), iteration + 1

    def unfinished(state):
        _, r, iteration = state
        return (iteration < max_steps) & (jnp.max(jnp.abs(r)) / dt >= cfg.tol)

    Z, r, _ = lax.while_loop(unfinished, update, (guess, fd.HJB_FP(guess, initial, dt), 0))
    err = jnp.max(jnp.abs(r)) / dt
    m = jnp.vstack((initial, Z[1]))
    mass_error = jnp.max(jnp.abs(jnp.mean(m, axis=-1) - 1))
    return Z, jnp.array([err, mass_error, jnp.min(m)])


# %% Reference values
def reference_at_time(fd, test, k):
    """Compute the reference value at one initial time for each test measure.

    Parameters
    ----------
    fd : FiniteDifferenceMFG
        Spatial discretization with n periodic points.
    test : array_like, shape (N_test, N_coeff)
        One row of coefficients from sample_measure_coeffs per test measure.
    k : int
        Index of the initial time in times, excluding the terminal time.

    Returns
    -------
    values : jax.Array, shape (N_test, Nx_test)
        Initial value function at the comparison states.
    diagnostics : jax.Array, shape (N_test, N_diag)
        One row of diagnostics from solve_mfg per test measure.
    """
    horizon = cfg.T - times[k]
    # Nt counts finite difference steps from times[k] to T, not comparison times.
    Nt = cfg.steps_per_interval * (len(times) - 1 - k)
    dt = horizon / Nt
    # Test point j / Nx_test is reference grid point j * stride.
    # Since Nx_test divides fd.n, we can sample the solution without interpolation.
    stride = fd.n // cfg.Nx_test

    def solve_one(m):
        """Return the initial value at the comparison states and diagnostics for one measure."""
        initial = density(m, fd.x)
        data = jnp.stack((fd.int_J_m(initial), initial))
        guess = jnp.broadcast_to(data[:, None, :], (2, Nt, fd.n))
        Z, diagnostics = solve_mfg(fd, initial, guess, dt)
        return Z[0, 0, ::stride], diagnostics

    # Solve one system at a time so only one GMRES basis is stored.
    values, diagnostics = lax.map(solve_one, test)
    err, mass_error, minimum = diagnostics.T
    if not jnp.all((err < cfg.tol) & (mass_error <= 2e-8) & (minimum >= 0)):
        raise RuntimeError(f"Reference solve failed at time index {k}")
    return values, diagnostics


def solve_reference():
    """Compute reference values on the same test grid as the GP.

    The configuration cfg specifies the test sample and reference grids. At maturity the
    terminal cost gives the reference directly.

    Returns
    -------
    dict
        The array values has shape (N_times, N_test, Nx_test), ordered by time, measure
        and state. The array times lists the comparison times. Each row of
        diagnostics contains the time and measure indices followed by the three
        Newton diagnostics. There is no solve at maturity.
    """
    if not isinstance(cfg.Nx_test, (int, np.integer)) or cfg.Nx_test < 1:
        raise ValueError("Nx_test must be a positive integer.")
    if cfg.Nx_FD % cfg.Nx_test:
        raise ValueError("Nx_FD must be divisible by Nx_test so the two grids align.")
    fd = FiniteDifferenceMFG(CommonNoiseMFG(cfg), cfg.Nx_FD)
    test = sample_measure_coeffs(cfg.N_test, cfg.test_seed)
    initial = vmap(density, in_axes=(0, None))(test, fd.x)
    # At T, evaluate the terminal cost on the same test grid. Shape: (N_test, Nx_test).
    terminal = fd.int_J_m(initial)[:, ::fd.n // cfg.Nx_test]

    # Different initial times have different numbers of time steps.
    results = [reference_at_time(fd, test, k) for k in range(len(times) - 1)]
    values, diagnostics = zip(*results)
    U = jnp.stack((*values, terminal))
    k, i = jnp.indices((len(times) - 1, len(test)))
    info = jnp.column_stack((k.ravel(), i.ravel(), jnp.stack(diagnostics).reshape(-1, 3)))
    if not bool(jnp.all(jnp.isfinite(U))):
        raise RuntimeError("Nonfinite reference values")
    return dict(values=np.asarray(U), times=times, diagnostics=np.asarray(info))


# %% Errors over the independent test measures
def compute_errors(U_dagger, U_ref):
    """Compare GP and reference values over all test measures, times and states.

    Parameters
    ----------
    U_dagger, U_ref : array_like, shape (N_times, N_test, Nx_test)
        GP and reference values on the same grid, including maturity.

    Returns
    -------
    E_rel : float
        Relative L2 error, expressed as a ratio.
    E_max : float
        Maximum pointwise absolute difference.
    """
    U = U_dagger[:, : cfg.N_test]
    reference = U_ref[:, : cfg.N_test]
    difference = jnp.asarray(U) - jnp.asarray(reference)
    E_rel = jnp.linalg.norm(difference) / jnp.linalg.norm(reference)
    E_max = jnp.max(jnp.abs(difference))
    return float(E_rel), float(E_max)


def save_results(gp, reference):
    """Print the errors and write errors.json in the output directory.

    Parameters
    ----------
    gp, reference : dict
        Outputs of solve_master_equation and solve_reference.

    Returns
    -------
    E_rel, E_max : float
        Relative L2 error and maximum absolute difference. Only the JSON report
        converts the relative error to a percentage.
    """
    E_rel, E_max = compute_errors(gp["values"], reference["values"])
    print("Relative L2 error:", E_rel)
    print("Maximum absolute error:", E_max)
    report = dict(independent=dict(relative_percent=100 * E_rel, maximum_absolute=E_max))
    (output / "errors.json").write_text(json.dumps(report, indent=2))
    return E_rel, E_max


# %% Figure 2
def plot_results(prediction, truth):
    """Plot the first three test measures and save figure2.pdf.

    Parameters
    ----------
    prediction, truth : dict
        GP and reference results on the same time and state grid.

    Returns
    -------
    matplotlib.figure.Figure
        Each row shows the density, the GP value and the absolute difference from
        the reference for one fixed measure.
    """
    gp, reference = prediction["values"], truth["values"]
    x = prediction["x"]
    times = prediction["times"]
    dt = times[1] - times[0]
    line = np.linspace(0, 1, 301)
    test = sample_measure_coeffs(cfg.N_test, cfg.test_seed)[:3]
    rho = vmap(density, in_axes=(0, None))(test, jnp.asarray(line))
    fig = plt.figure(figsize=(12, 10), layout="constrained")
    X, TT = np.meshgrid(np.r_[x, 1.0], times)
    for i in range(3):
        ax = fig.add_subplot(3, 3, 3 * i + 1)
        ax.plot(line, rho[i])
        ax.set(xlabel="y", ylabel="density", title=f"Test measure {i + 1}")
        val = gp[:, i]
        ax = fig.add_subplot(3, 3, 3 * i + 2, projection="3d")
        ax.plot_surface(X, TT, np.c_[val, val[:, 0]], cmap="viridis", rstride=1, cstride=1)
        ax.set(xlabel="x", ylabel="t", title="GP value")
        ax = fig.add_subplot(3, 3, 3 * i + 3)
        err = abs(val - reference[:, i])
        im = ax.imshow(
            np.c_[err, err[:, 0]],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            # Extend each spatial edge by half a grid cell to center the pixels
            # at the test points and at the repeated periodic endpoint x = 1.
            extent=(-0.5 / len(x), 1 + 0.5 / len(x), times[0] - dt / 2, times[-1] + dt / 2),
        )
        ax.set(xlabel="x", ylabel="t", xlim=(0, 1), ylim=(times[0], times[-1]),
               title="Absolute difference")
        fig.colorbar(im, ax=ax)
    fig.savefig(output / "figure2.pdf")
    return fig


# %% Run the example
if __name__ == "__main__":
    output.mkdir(parents=True, exist_ok=True)
    gp = solve_master_equation()
    np.savez_compressed(output / "gp.npz", **gp)
    reference = solve_reference()
    np.savez_compressed(output / "reference.npz", **reference)
    E_rel, E_max = save_results(gp, reference)
    fig = plot_results(gp, reference)
    plt.show()
