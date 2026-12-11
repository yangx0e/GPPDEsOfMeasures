"""Section 3.3. A displacement-monotone MFG in two dimensions."""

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
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import solve_ivp

jax.config.update("jax_enable_x64", True)

cfg = SimpleNamespace(
    # Mean field game
    T=0.5,                # Terminal time.
    nu=0.05,              # Diffusion coefficient.
    running=0.002,        # Multiplier of the running cost F.
    terminal=0.03,        # Multiplier of the terminal cost G.

    # GP approximation
    Nm=16384,             # Number of collocation measures.
    Nx=41,                # Collocation points per spatial coordinate, including endpoints.
    radius=4.0,           # Half-width of the square computational domain.
    max_components=8,     # Maximum number of Gaussian components per random measure.
    max_freq=3,           # Largest integer frequency index in each coordinate.
    ell_x=0.6,            # Spatial kernel length.
    ell_m=8.0,            # Kernel length in the measure features.
    nugget=1.0e-8,        # Diagonal regularization of the product kernel.
    N_quad=16,            # Gauss-Hermite nodes per coordinate and Gaussian component.
    seed=2026110301,      # Seed for the collocation centers and component counts.
    sigma_seed=3026110308,  # Independent seed for the collocation standard deviations.
    batch_size=8,         # Measures processed together when evaluating quadrature.

    # Backward integration of the collocation ODEs
    rtol=1.0e-8,          # Relative tolerance for DOP853.
    atol=1.0e-10,         # Absolute tolerance for DOP853.

    # Independent tests and the three measures in the figure
    N_test=200,           # Only these random measures enter the two error metrics.
    test_seed=2026110302, # Seed for independent test measures.
    sigma_test=0.15,      # Standard deviation of each test component.
    N_angles=128,         # Periodic quadrature nodes for the ring measure.
    N_times=20,           # Comparison times including zero and T.
    test_radius=2.0,      # Keep all FD cell centers in this smaller square.

    # Finite difference reference solver
    Nx_FD=512,            # Cells per spatial coordinate in the full domain.
    steps_per_interval=4, # Crank-Nicolson steps between comparison times.
    tol=8.0e-9,           # Newton tolerance for the scaled HJB-FP residual.
    gmres_restart=12,     # Krylov basis size before restarting.
    gmres_maxiter=25,     # Maximum number of GMRES cycles per Newton step.
)
times = np.linspace(0, cfg.T, cfg.N_times)
output = Path("outputs/section33")


# %% Spatial grids and probability measures
def square_grid(line):
    """Form a square grid with the second coordinate varying fastest.

    Parameters
    ----------
    line : array_like, shape (n,)
        Coordinates along either axis.

    Returns
    -------
    x : jax.Array, shape (n, n, 2)
        Entry x[i, j] is (line[i], line[j]).
    """
    return jnp.stack(jnp.meshgrid(line, line, indexing="ij"), axis=-1)


def comparison_grid(cfg):
    """Select the finite difference cell centers used for comparison.

    Parameters
    ----------
    cfg : SimpleNamespace
        Domain radius, number of cells and radius of the test square.

    Returns
    -------
    line : jax.Array, shape (Nx_FD,)
        All cell centers along one coordinate.
    indices : jax.Array, shape (Nx_test,)
        Indices of the centers in the test interval.
    test_line : jax.Array, shape (Nx_test,)
        Selected centers used by both solvers, without interpolation.
    """
    h = 2 * cfg.radius / cfg.Nx_FD
    line = -cfg.radius + (jnp.arange(cfg.Nx_FD) + 0.5) * h
    indices = jnp.where(jnp.abs(line) <= cfg.test_radius)[0]
    return line, indices, line[indices]


def sample_measure_coeffs(N, seed, cfg, collocation=False):
    """Sample the coefficients of N Gaussian mixtures on the plane.

    Parameters
    ----------
    N : int
        Number of independent measures.
    seed : int
        Seed for component counts and centers.
    cfg : SimpleNamespace
        Maximum component count C, seed for the collocation standard
        deviations and standard deviation of the test components.
    collocation : bool, optional
        Use the collocation distribution instead of the test distribution.

    Returns
    -------
    measures : dict
        Row i describes one measure. The arrays centers, weights and sigma
        have shapes (N, C, 2), (N, C) and (N,). Active components have equal
        weights and share one standard deviation. Unused entries have zero weight.
    """
    rng = np.random.default_rng(seed)
    centers = np.zeros((N, cfg.max_components, 2))
    counts = np.empty(N, dtype=int)
    # Draw each count followed by its centers to reproduce the paper's samples.
    for i in range(N):
        counts[i] = rng.integers(1, cfg.max_components + 1)
        centers[i, :counts[i]] = rng.uniform(-1, 1, (counts[i], 2))

    # For measure i, the first counts[i] entries have equal weight, the rest zero.
    active = np.arange(cfg.max_components) < counts[:, None]  # (N, C)
    weights = active / counts[:, None]
    if collocation:
        centers *= 1.25
        sigma = np.random.default_rng(cfg.sigma_seed).uniform(0.1, 0.3, N)
    else:
        sigma = np.full(N, cfg.sigma_test)
    return dict(centers=jnp.asarray(centers), weights=jnp.asarray(weights), sigma=jnp.asarray(sigma))


def density(measure, x):
    """Evaluate the density of one Gaussian mixture.

    Parameters
    ----------
    measure : dict
        One mixture with centers (C, 2), weights (C,) and scalar sigma.
    x : array_like, shape (..., 2)
        Points in the plane.

    Returns
    -------
    rho : jax.Array, shape (...)
        Density at each point, without quadrature weights.
    """
    delta = x[..., None, :] - measure["centers"]
    variance = measure["sigma"]**2
    components = jnp.exp(-jnp.sum(delta**2, axis=-1) / (2 * variance)) / (2 * jnp.pi * variance)
    return components @ measure["weights"]


def prescribed_measures(cfg):
    """Construct the three measures used in Figure 3.

    Parameters
    ----------
    cfg : SimpleNamespace
        Number of angular nodes and standard deviation of each component.

    Returns
    -------
    measures : dict
        Centers (3, N_angles, 2), weights (3, N_angles) and sigma (3,)
        for the central peak, two peaks and ring. Only the feature integrals
        use the discrete ring. The density itself is evaluated analytically.
    """
    theta = 2 * jnp.pi * jnp.arange(cfg.N_angles) / cfg.N_angles
    centers = jnp.zeros((3, cfg.N_angles, 2))
    centers = centers.at[1, :2, 0].set(jnp.array([-1., 1.]))
    centers = centers.at[2].set(jnp.column_stack((jnp.cos(theta), jnp.sin(theta))))
    weights = jnp.zeros((3, cfg.N_angles))
    weights = weights.at[0, 0].set(1.).at[1, :2].set(0.5).at[2].set(1 / cfg.N_angles)
    return dict(centers=centers, weights=weights, sigma=jnp.full(3, cfg.sigma_test))


def prescribed_densities(x, sigma):
    """Evaluate the three densities in Figure 3, including the continuous ring.

    Parameters
    ----------
    x : array_like, shape (..., 2)
        Points in the plane.
    sigma : float
        Common standard deviation of the Gaussian components.

    Returns
    -------
    rho : jax.Array, shape (3, ...)
        Densities of the central peak, two peaks and ring, in that order.
    """
    variance = sigma**2
    r = jnp.linalg.norm(x, axis=-1)
    central = jnp.exp(-r**2 / (2 * variance))
    offset = jnp.array([1., 0.])
    pair = 0.5 * (jnp.exp(-jnp.sum((x - offset)**2, axis=-1) / (2 * variance))
                  + jnp.exp(-jnp.sum((x + offset)**2, axis=-1) / (2 * variance)))
    # i0e(s) = exp(-s) I_0(s) for s >= 0.
    ring = jnp.exp(-(r - 1)**2 / (2 * variance)) * i0e(r / variance)
    return jnp.stack((central, pair, ring)) / (2 * jnp.pi * variance)


# %% The game and the master equation
class DisplacementMFG:
    """Define the costs, measure features and master equation on the plane.

    Parameters
    ----------
    cfg : SimpleNamespace
        Diffusion and cost coefficients, Fourier frequencies and quadrature order.
    """

    def __init__(self, cfg):
        """Cache the frequencies, feature scales and standard normal quadrature rule."""
        self.nu, self.running, self.terminal = cfg.nu, cfg.running, cfg.terminal
        # The last three features are g_l / scale_l. All preceding features
        # are cosine and sine pairs, so M = 2 * len(omega) + len(scale).
        self.scale = jnp.array([2., 4., 4.])
        indices = square_grid(jnp.arange(-cfg.max_freq, cfg.max_freq + 1)).reshape(-1, 2)
        # Use one of each pair +/- omega. Each frequency contributes cos then sin.
        self.omega = 0.5 * indices[(indices[:, 0] > 0) |
                                   ((indices[:, 0] == 0) & (indices[:, 1] > 0))]
        # For a standard normal in each coordinate, y = sqrt(2) * node.
        # The two factors of 1 / sqrt(pi) give the weight 1 / pi.
        nodes, weights = hermgauss(cfg.N_quad)
        self.nodes = jnp.sqrt(2.) * square_grid(nodes).reshape(-1, 2)
        self.weights = jnp.outer(weights, weights).ravel() / jnp.pi

    def potential(self, d):
        """Evaluate the interaction potential in the running cost.

        Parameters
        ----------
        d : array_like, shape (..., 2)
            Displacements x - y.

        Returns
        -------
        phi : jax.Array, shape (...)
            Interaction at each displacement.
        """
        return jnp.sqrt(0.04 + jnp.sum(d**2, axis=-1)) - 0.2

    def g(self, x):
        """Evaluate the functions in the terminal cost and their spatial derivatives.

        Parameters
        ----------
        x : array_like, shape (..., 2)
            Points in the plane.

        Returns
        -------
        g : jax.Array, shape (..., 3)
            Values of the three functions.
        grad : jax.Array, shape (..., 3, 2)
            Spatial gradient of each function.
        lap : jax.Array, shape (..., 3)
            Spatial Laplacian of each function.
        """
        a, b = x[..., 0], x[..., 1]
        zero = jnp.zeros_like(a)
        g = jnp.stack(((1 + b)**2, 2 * (jnp.logaddexp(2 * a, -2 * a) - jnp.log(2.)),
                       2 * b**2), axis=-1)
        grad = jnp.stack((jnp.stack((zero, 2 * (1 + b)), axis=-1),
                          jnp.stack((4 * jnp.tanh(2 * a), zero), axis=-1),
                          jnp.stack((zero, 4 * b), axis=-1)), axis=-2)
        lap = jnp.stack((zero + 2, 8 * (1 - jnp.tanh(2 * a)**2), zero + 4), axis=-1)
        return g, grad, lap

    def quadrature(self, measure):
        """Construct Gauss-Hermite quadrature for one mixture.

        Parameters
        ----------
        measure : dict
            One mixture with centers (C, 2), weights (C,) and scalar sigma.

        Returns
        -------
        y : jax.Array, shape (Q, 2)
            Nodes, with Q = C * N_quad**2, ordered by component.
        weights : jax.Array, shape (Q,)
            Quadrature weights including the mixture probabilities. Their sum is one.
        """
        y = measure["centers"][:, None, :] + measure["sigma"] * self.nodes
        weights = measure["weights"][:, None] * self.weights
        return y.reshape(-1, 2), weights.ravel()

    def encode(self, measure):
        """Integrate the feature functions and their Laplacians against one measure.

        Parameters
        ----------
        measure : dict
            One mixture with centers (C, 2), weights (C,) and scalar sigma.

        Returns
        -------
        z : jax.Array, shape (M,)
            Integrals of the feature functions, ordered as cosine and sine pairs
            followed by the scaled integrals of g.
        int_lap_psi : jax.Array, shape (M,)
            Integrals of their Laplacians in the same order.
        """
        # For each Gaussian, E[exp(i omega.y)] is exp(i omega.center)
        # times exp(-sigma^2 |omega|^2 / 2). Only g needs quadrature.
        phase = measure["centers"] @ self.omega.T
        omega2 = jnp.sum(self.omega**2, axis=1)
        amplitude = jnp.exp(-0.5 * measure["sigma"]**2 * omega2)
        trig = jnp.stack((measure["weights"] @ jnp.cos(phase),
                          measure["weights"] @ jnp.sin(phase)), axis=-1)
        trig = (amplitude[:, None] * trig).ravel()
        y, weights = self.quadrature(measure)
        g, _, lap_g = self.g(y)
        z = jnp.concatenate((trig, (weights @ g) / self.scale))
        # Each frequency contributes [cos, sin], both with eigenvalue -|omega|^2.
        int_lap_psi = jnp.concatenate((-jnp.repeat(omega2, 2) * trig, (weights @ lap_g) / self.scale))
        return z, int_lap_psi

    def grad_psi(self, y):
        """Differentiate the feature functions in the population state.

        Parameters
        ----------
        y : array_like, shape (..., 2)
            Population states.

        Returns
        -------
        grad_psi : jax.Array, shape (..., M, 2)
            Gradient of each feature function, in the same order as encode.
        """
        phase = y @ self.omega.T
        trig = jnp.stack((-jnp.sin(phase), jnp.cos(phase)), axis=-1)
        grad = trig[..., None] * self.omega[:, None, :]
        _, grad_g, _ = self.g(y)
        return jnp.concatenate((grad.reshape(*y.shape[:-1], -1, 2),
                                grad_g / self.scale[:, None]), axis=-2)

    def F(self, x, y, quad_weights):
        """Integrate the interaction potential against one measure.

        Parameters
        ----------
        x : array_like, shape (P, 2)
            Individual states.
        y : array_like, shape (Q, 2)
            Quadrature nodes for the population measure.
        quad_weights : array_like, shape (Q,)
            Weights returned by quadrature.

        Returns
        -------
        F : jax.Array, shape (P,)
            Running cost at each state.
        """
        return self.running * (self.potential(x[:, None] - y[None, :]) @ quad_weights)

    def G(self, x, int_g):
        """Evaluate the terminal cost at the given states.

        Parameters
        ----------
        x : array_like, shape (P, 2)
            Individual states.
        int_g : array_like, shape (..., 3)
            Integrals of the three unscaled functions g against each measure.

        Returns
        -------
        G : jax.Array, shape (..., P)
            Terminal cost for each measure and state.
        """
        return self.terminal * (int_g @ self.g(x)[0].T)

    def rhs(self, u, F):
        """Evaluate the master equation at the collocation points.

        Parameters
        ----------
        u : Ut
            GP posterior mean reconstructed from the current solution values.
        F : array_like, shape (Nm, P)
            Running costs at the collocation points, where P = Nx**2.

        Returns
        -------
        dY : jax.Array, shape (Nm * P,)
            Time derivatives ordered by measure and then by state.
        """
        # All three terms use the same spatial coefficients at each measure.
        grad, lap, transport = u.spatial_terms()
        dY = 0.5 * jnp.sum(grad**2, axis=0) - self.nu * lap

        # The two measure integrals equal grad_z gamma_t(x, z_i) dot w_i(t).
        # w_i = int [grad psi(y) grad_x U(t,y,m_i) - nu Delta psi(y)] m_i(dy).
        transport_diffusion_direction = transport - self.nu * u.int_lap_psi_m  # (Nm, M)
        dY += u.Dz(transport_diffusion_direction)
        dY -= F
        return dY.ravel()


# %% GP approximation at a fixed time
def kernel_matrix(x, y, length):
    """Evaluate the Gaussian kernel on all pairs of inputs.

    Parameters
    ----------
    x, y : array_like, shapes (N, d) and (P, d)
        Two sets of states or measure feature vectors.
    length : float
        Kernel length scale.

    Returns
    -------
    K : jax.Array, shape (N, P)
        Entry (i, j) is the covariance between x[i] and y[j].
    """
    # The Gram identity avoids an (Nm, Nm, M) array on the measure grid.
    distance2 = (jnp.sum(x * x, axis=1)[:, None] + jnp.sum(y * y, axis=1)[None, :]
                 - 2 * (x @ y.T))
    return jnp.exp(-0.5 * distance2 / length**2)


@jax.tree_util.register_pytree_node_class
class Ut:
    """Represent the GP approximation of the value function at a fixed time.

    Each row corresponds to one measure. The P = Nx**2 columns correspond
    to the spatial grid, with the second coordinate varying fastest.

    Parameters
    ----------
    line : array_like, shape (Nx,)
        Collocation coordinates along either spatial axis.
    measures : dict
        One row of mixture coefficients per collocation measure.
    model : DisplacementMFG
        Feature functions and quadrature rule.
    cfg : SimpleNamespace
        Kernel lengths, diagonal regularization and quadrature batch size.
    """

    def __init__(self, line, measures, model, cfg):
        self.model = model
        self.line = jnp.asarray(line)
        self.x = square_grid(self.line).reshape(-1, 2)  # (P, 2)
        self.ell_m, self.ell_x = cfg.ell_m, cfg.ell_x
        self.z, self.int_lap_psi_m = vmap(model.encode)(measures)  # (Nm, M) each

        self.K_m = kernel_matrix(self.z, self.z, self.ell_m)
        K_x = kernel_matrix(self.x, self.x, self.ell_x)
        self.lambda_m, self.Q_m = jnp.linalg.eigh(self.K_m)
        self.lambda_x, self.Q_x = jnp.linalg.eigh(K_x)
        # The denominator for B[i,a] is lambda_m[i] * lambda_x[a] + nugget.
        self.denominator = self.lambda_m[:, None] * self.lambda_x[None, :] + cfg.nugget
        if float(self.denominator.min()) <= 0:
            raise ValueError("The regularized kernel must be positive definite.")

        # Differentiate the first spatial argument and multiply by Q_x once.
        # grad k_x = -(x - x') k_x / ell_x^2, shape (2, P, P) on the grid.
        # Delta k_x = (|x - x'|^2 / ell_x^4 - 2 / ell_x^2) k_x, shape (P, P).
        delta = self.x[:, None, :] - self.x[None, :, :]
        self.grad_K_x = (-jnp.moveaxis(delta, -1, 0) * K_x / self.ell_x**2) @ self.Q_x
        self.lap_K_x = (K_x * (jnp.sum(delta**2, axis=-1) / self.ell_x**4
                               - 2 / self.ell_x**2)) @ self.Q_x

        # Integrate before time stepping. Process only a few measures together
        # to limit temporary storage for the quadrature nodes and derivatives.
        self.int_grad_psi_grad_K_x = lax.map(
            self.integrate_spatial_kernel, measures, batch_size=cfg.batch_size
        )  # (Nm, M, P)
        self.B = None

    # Pass the large arrays to jit as arguments rather than compiled constants.
    def tree_flatten(self):
        """Separate the numerical arrays from the fixed model for JAX."""
        arrays = {name: value for name, value in vars(self).items() if name != "model"}
        return (arrays,), self.model

    @classmethod
    def tree_unflatten(cls, model, children):
        """Restore the GP from its arrays without repeating the eigendecompositions."""
        gp = cls.__new__(cls)
        gp.model = model
        vars(gp).update(children[0])
        return gp

    def integrate_spatial_kernel(self, m):
        """Compute the fixed integrals used in the transport term.

        Parameters
        ----------
        m : dict
            Centers (C, 2), weights (C,) and scalar sigma of one measure.

        Returns
        -------
        jax.Array, shape (M, P)
            H @ Q_x, where H[l,a] integrates grad psi_l(y) dot grad k_x(y,x_a)
            against m. Columns are expressed in the spatial eigenbasis.
        """
        y, quad_weights = self.model.quadrature(m)
        # The two-dimensional kernel is a product of two one-dimensional kernels.
        # K[d,q,a] and dK[d,q,a] use coordinate d of node y_q and grid point a.
        delta = jnp.moveaxis(y, 1, 0)[..., None] - self.line  # (2, Q, Nx)
        K = jnp.exp(-0.5 * (delta / self.ell_x)**2)
        dK = -delta * K / self.ell_x**2
        grad = quad_weights[:, None, None] * self.model.grad_psi(y)  # (Q, M, 2)
        # Sum over quadrature nodes q, retaining feature l and grid indices a,b.
        H = (jnp.einsum("ql,qa,qb->lab", grad[..., 0], dK[0], K[1])
             + jnp.einsum("ql,qa,qb->lab", grad[..., 1], K[0], dK[1]))
        return H.reshape(self.z.shape[1], len(self.x)) @ self.Q_x

    def compute_eigenbasis_coefficients(self, Y):
        """Solve the diagonal GP system in the two eigenbases.

        Parameters
        ----------
        Y : array_like, shape (Nm * P,) or (Nm, P)
            Solution values at one time, ordered by measure and then by state.

        Returns
        -------
        B : jax.Array, shape (Nm, P)
            Coefficients in the eigenbases, with alpha = Q_m @ B @ Q_x.T.
        """
        Y = jnp.reshape(Y, self.denominator.shape)
        return (self.Q_m.T @ Y @ self.Q_x) / self.denominator

    def compute_coefficients(self, Y):
        """Recover the coefficients multiplying the original kernels.

        Parameters
        ----------
        Y : array_like, shape (Nm * P,) or (Nm, P)
            Solution values at one time.

        Returns
        -------
        alpha : jax.Array, shape (Nm, P)
            Kernel coefficients satisfying K_m @ alpha @ K_x.T + nugget * alpha = Y.
        """
        return self.update(Y).alpha

    @property
    def alpha(self):
        """Return the original kernel coefficients (Nm, P) only when requested."""
        return self.Q_m @ self.B @ self.Q_x.T

    def update(self, Y):
        """Construct the GP posterior mean at one time.

        Parameters
        ----------
        Y : array_like, shape (Nm * P,) or (Nm, P)
            Current values at the collocation points.

        Returns
        -------
        Ut
            A new approximation sharing the fixed matrices.
        """
        # Keep B for differentiation so we need not form alpha at every ODE step.
        u = copy(self)
        u.B = self.compute_eigenbasis_coefficients(Y)
        return u

    def evaluate(self, x, m):
        """Evaluate the posterior mean for every query measure and state.

        Parameters
        ----------
        x : array_like, shape (2,) or (Nx_test, 2)
            One state or a list of states.
        m : dict
            Mixture coefficients of one measure or a batch with a leading test axis.

        Returns
        -------
        values : jax.Array
            Shape (N_test, Nx_test) for batched inputs. A single measure or state
            removes the corresponding axis. Two single inputs give a scalar.
        """
        single_measure = jnp.ndim(m["sigma"]) == 0
        if single_measure:
            m = jax.tree_util.tree_map(lambda a: jnp.expand_dims(a, 0), m)
        z, _ = vmap(self.model.encode)(m)
        K_m = kernel_matrix(z, self.z, self.ell_m)
        K_x = kernel_matrix(jnp.atleast_2d(x), self.x, self.ell_x)
        values = (K_m @ self.Q_m) @ self.B @ (K_x @ self.Q_x).T
        if single_measure:
            return values.reshape(jnp.shape(x)[:-1])
        return values.reshape((len(z),) + jnp.shape(x)[:-1])

    def evaluate_grid(self, line, z):
        """Evaluate the posterior mean on a square grid without forming its full kernel.

        Parameters
        ----------
        line : array_like, shape (n,)
            Query coordinates along either axis.
        z : array_like, shape (N_test, M)
            Feature vectors computed once for all comparison times.

        Returns
        -------
        values : jax.Array, shape (N_test, n, n)
            One square array of GP values per measure.
        """
        K_m = kernel_matrix(z, self.z, self.ell_m)
        weights = ((K_m @ self.Q_m) @ self.B) @ self.Q_x.T  # (N_test, P)
        K = kernel_matrix(line[:, None], self.line[:, None], self.ell_x)  # (n, Nx)
        # Apply the one-dimensional kernel along each coordinate.
        return K @ weights.reshape(len(z), len(self.line), len(self.line)) @ K.T

    def Dv_Km(self, v):
        """Differentiate the measure kernel in its first argument along v.

        Parameters
        ----------
        v : array_like, shape (Nm, M)
            Row i gives the direction at z_i.

        Returns
        -------
        jax.Array, shape (Nm, Nm)
            Entry (i, j) is k_m(z_i,z_j) times v_i dot (z_j - z_i) / ell_m^2.
        """
        vz = jnp.sum(v * self.z, axis=1, keepdims=True)  # (Nm, 1)
        return self.K_m * ((v @ self.z.T - vz) / self.ell_m**2)

    def Dz(self, v):
        """Differentiate the posterior mean along one feature direction per measure.

        Parameters
        ----------
        v : array_like, shape (Nm, M)
            Direction at each collocation measure.

        Returns
        -------
        jax.Array, shape (Nm, P)
            Entry (i, a) is the feature gradient at (x_a, m_i) dotted with v[i].
        """
        # alpha @ K_x.T = Q_m @ B @ Lambda_x @ Q_x.T, shape (Nm, P).
        weights_x = (self.Q_m @ (self.B * self.lambda_x)) @ self.Q_x.T
        return self.Dv_Km(v) @ weights_x

    def spatial_terms(self):
        """Compute the spatial derivatives and the transport integral together.

        Returns
        -------
        grad : jax.Array, shape (2, Nm, P)
            Spatial gradient at the collocation points.
        lap : jax.Array, shape (Nm, P)
            Spatial Laplacian at the collocation points.
        transport : jax.Array, shape (Nm, M)
            Row i integrates grad psi(y) grad_x U(t,y,m_i) against m_i.
        """
        # K_m @ alpha = weights @ Q_x.T. The fixed matrices already include Q_x.
        weights = self.Q_m @ (self.lambda_m[:, None] * self.B)  # (Nm, P)
        grad = weights @ self.grad_K_x.transpose(0, 2, 1)
        lap = weights @ self.lap_K_x.T
        # Sum over spatial modes p for each measure i and feature l.
        transport = jnp.einsum("ip,ilp->il", weights, self.int_grad_psi_grad_K_x)
        return grad, lap, transport


# %% GP solution at the comparison points
def solve_master_equation():
    """Integrate the collocation values backward and evaluate the GP on the test set.

    Returns
    -------
    dict
        The keys times and line contain the comparison times and coordinates.
        values has shape (N_times, N_test, Nx_test, Nx_test). The three surfaces
        at time zero have shape (3, Nx_test, Nx_test) and are used only in Figure 3.
    """
    mfg = DisplacementMFG(cfg)
    line = jnp.linspace(-cfg.radius, cfg.radius, cfg.Nx)
    measures = sample_measure_coeffs(cfg.Nm, cfg.seed, cfg, collocation=True)
    gp = Ut(line, measures, mfg, cfg)

    # Both costs are fixed. Undo the scaling of the last features to recover
    # the integrals of g used in the terminal condition. F and G have shape (Nm, P).
    def running_cost(m):
        y, quad_weights = mfg.quadrature(m)
        return mfg.F(gp.x, y, quad_weights)

    F = lax.map(running_cost, measures, batch_size=cfg.batch_size)
    int_g = gp.z[:, -len(mfg.scale):] * mfg.scale
    Y_T = mfg.G(gp.x, int_g).ravel()

    @jax.jit
    def rhs(gp, Y, F):
        return mfg.rhs(gp.update(Y), F)

    sol = solve_ivp(lambda t, Y: np.asarray(rhs(gp, Y, F)), (cfg.T, 0.0),
                    np.asarray(Y_T), method="DOP853", t_eval=times[::-1],
                    rtol=cfg.rtol, atol=cfg.atol)
    if not sol.success:
        raise RuntimeError(sol.message)

    # Evaluate directly at the finite difference cell centers. The test and
    # figure measures do not change with time, so encode each measure once.
    _, _, line = comparison_grid(cfg)
    test = sample_measure_coeffs(cfg.N_test, cfg.test_seed, cfg)
    z_test, _ = vmap(mfg.encode)(test)
    z_plot, _ = vmap(mfg.encode)(prescribed_measures(cfg))

    # Reverse the DOP853 output to increasing time order. Use the posterior
    # at time zero for both the independent tests and the three plotted measures.
    Y = jnp.asarray(sol.y.T[::-1])
    u_0 = gp.update(Y[0])
    surfaces = u_0.evaluate_grid(line, z_plot)
    values = np.empty((len(times), cfg.N_test, len(line), len(line)))
    values[0] = u_0.evaluate_grid(line, z_test)
    predict = vmap(lambda y: gp.update(y).evaluate_grid(line, z_test))
    values[1:] = predict(Y[1:])
    return dict(values=values, times=times, line=np.asarray(line),
                surfaces=np.asarray(surfaces))


# %% Spatial discretization of the reference HJB and FP equations
class FiniteDifferenceMFG:
    """Discretize the HJB-FP system with reflecting boundaries on a square.

    Parameters
    ----------
    model : DisplacementMFG
        Game costs and diffusion coefficient.
    cfg : SimpleNamespace
        Number of cells per coordinate and radii of the full and test squares.
    """

    def __init__(self, model, cfg):
        self.model = model
        self.n = cfg.Nx_FD
        self.h = 2 * cfg.radius / self.n
        self.line, self.indices, self.test_line = comparison_grid(cfg)
        self.x = square_grid(self.line)
        self.g = model.g(self.x)[0]  # (n, n, 3)

        # Zero padding implements the nonperiodic integral of phi(x-y) m(y).
        # Both the positive and negative grid offsets are needed in the FFT.
        offsets = self.h * jnp.concatenate((jnp.arange(self.n), jnp.arange(-self.n, 0)))
        self.phi_fft = self.h**2 * jnp.fft.rfft2(model.potential(square_grid(offsets)))

        # Cosine modes diagonalize the reflected negative discrete Laplacian.
        k = jnp.arange(self.n)
        eigenvalues = 4 * jnp.sin(jnp.pi * k / (2 * self.n))**2 / self.h**2
        self.neg_laplacian_eigenvalues = eigenvalues[:, None] + eigenvalues[None, :]

        # Orthonormal cosine transform C (n, n): f_hat = C @ f @ C.T.
        C = jnp.sqrt(2.0 / self.n) * jnp.cos(jnp.pi / self.n * k[:, None] * (k + 0.5))
        self.C = C.at[0, :].set(1 / jnp.sqrt(float(self.n)))

        # Transform each of the three terminal cost functions g_l once.
        self.g_hat = self.C @ jnp.moveaxis(self.g, -1, 0) @ self.C.T  # (3, n, n)

    def running_cost(self, m):
        """Integrate the interaction potential against the density on the square.

        Parameters
        ----------
        m : array_like, shape (n, n)
            Density at the cell centers.

        Returns
        -------
        F : jax.Array, shape (n, n)
            Running cost at each cell center.
        """
        # F_i = running * h^2 sum_j phi(x_i - x_j) m_j.
        # The factor h^2 is already included in phi_fft.
        padded = jnp.fft.rfft2(m, s=(2 * self.n, 2 * self.n))
        integral = jnp.fft.irfft2(padded * self.phi_fft)
        return self.model.running * integral[:self.n, :self.n]

    def terminal_cost(self, m):
        """Evaluate the terminal cost on the reference grid.

        Parameters
        ----------
        m : array_like, shape (n, n)
            Density at the cell centers.

        Returns
        -------
        G : jax.Array, shape (n, n)
            Terminal cost at each cell center.
        """
        # int_g[l] approximates the integral of g_l against m.
        int_g = self.h**2 * jnp.einsum("ij,ijl->l", m, self.g)
        return self.model.terminal * (self.g @ int_g)

    def spatial_HJB(self, u):
        """Discretize the diffusion and quadratic Hamiltonian at one time.

        Parameters
        ----------
        u : array_like, shape (n, n)
            Value function on the reference grid.

        Returns
        -------
        jax.Array, shape (n, n)
            Negative diffusion plus the upwind Hamiltonian, before subtracting the cost.
        """
        # Reflect across each boundary face. The first axis of each neighbor
        # array selects the coordinate direction, giving shape (2, n, n).
        padded = jnp.pad(u, 2, mode="symmetric")
        left = jnp.stack((padded[1:-3, 2:-2], padded[2:-2, 1:-3]))
        right = jnp.stack((padded[3:-1, 2:-2], padded[2:-2, 3:-1]))
        left2 = jnp.stack((padded[:-4, 2:-2], padded[2:-2, :-4]))
        right2 = jnp.stack((padded[4:, 2:-2], padded[2:-2, 4:]))
        D_minus = (3 * u - 4 * left + left2) / (2 * self.h)
        D_plus = (-3 * u + 4 * right - right2) / (2 * self.h)
        lap = (left - 2 * u + right) / self.h**2
        p = jnp.where(D_minus > 0, D_minus, 0.)
        q = jnp.where(D_plus < 0, D_plus, 0.)
        return jnp.sum(-self.model.nu * lap + 0.5 * (p**2 + q**2), axis=0)

    def spatial_HJB_FP(self, u, m):
        """Compute the spatial terms of both equations at one time.

        Parameters
        ----------
        u, m : array_like, shape (n, n)
            Value function and density at the cell centers.

        Returns
        -------
        HJB, FP : jax.Array, each of shape (n, n)
            Spatial HJB term including the running cost, and the FP term.
        """
        # Apply the transpose of the linearized HJB operator to m, including
        # the reflected stencil at the boundary.
        HJB, transpose = jax.vjp(self.spatial_HJB, u)
        return HJB - self.running_cost(m), transpose(m)[0]

    def full_fields(self, Z, initial):
        """Recover both fields by imposing the initial density and terminal cost.

        Parameters
        ----------
        Z : array_like, shape (2, Nt, n, n)
            For each of the Nt time steps, Z[0, k] stores u^k and Z[1, k] stores m^(k+1).
        initial : array_like, shape (n, n)
            Prescribed initial density.

        Returns
        -------
        u, m : jax.Array, each of shape (Nt + 1, n, n)
            Values and densities at all grid times, including both endpoints.
        """
        u, m = Z
        return (jnp.concatenate((u, self.terminal_cost(m[-1])[None])),
                jnp.concatenate((initial[None], m)))

    def HJB_FP(self, Z, initial, dt):
        """Assemble one HJB and one FP residual per Crank-Nicolson time step.

        Parameters
        ----------
        Z : array_like, shape (2, Nt, n, n)
            For each of the Nt time steps, Z[0, k] stores u^k and Z[1, k] stores m^(k+1).
        initial : array_like, shape (n, n)
            Prescribed initial density.
        dt : float
            Time step.

        Returns
        -------
        jax.Array, shape (2, Nt, n, n)
            Row k of each residual corresponds to the interval [t_k, t_(k+1)].
        """
        u, m = self.full_fields(Z, initial)
        HJB, FP = vmap(self.spatial_HJB_FP)(u, m)
        backward = u[:-1] - u[1:] + 0.5 * dt * (HJB[:-1] + HJB[1:])
        forward = m[1:] - m[:-1] + 0.5 * dt * (FP[:-1] + FP[1:])
        return jnp.stack((backward, forward))

    def heat_preconditioner(self, rhs, dt):
        """Apply the inverse diffusion preconditioner to a Newton right-hand side.

        Parameters
        ----------
        rhs : array_like, shape (2, Nt, n, n)
            Right-hand sides of the HJB and FP equations, in that order.
        dt : float
            Time step.

        Returns
        -------
        jax.Array, shape (2, Nt, n, n)
            Corrections to u^0, ..., u^(Nt-1) and m^1, ..., m^Nt.
        """
        # For each cosine mode, (1 + a) w_new = (1 - a) w_old + b,
        # where a = dt * nu * lambda / 2 and lambda is an eigenvalue of -Delta_h.
        weight = 1 / (1 + 0.5 * dt * self.model.nu * self.neg_laplacian_eigenvalues)

        def heat_step(w_old, b):
            w_new = (2 * weight - 1) * w_old + weight * b
            return w_new, w_new

        C = self.C
        rhs_u, rhs_m = C @ rhs @ C.T  # Each field has shape (Nt, n, n).

        # Forward FP sweep with zero correction to the initial density.
        dm_T, dm = lax.scan(heat_step, jnp.zeros_like(rhs_m[0]), rhs_m)

        # Orthogonality gives <g_l, dm> = <g_hat_l, dm_hat>, so we can
        # apply the terminal condition directly in cosine coordinates.
        int_g = self.h**2 * jnp.einsum("lij,ij->l", self.g_hat, dm_T)  # (3,)
        du_T = self.model.terminal * jnp.einsum("l,lij->ij", int_g, self.g_hat)

        # Backward HJB sweep from the linearized terminal cost.
        _, du = lax.scan(heat_step, du_T, rhs_u, reverse=True)
        return C.T @ jnp.stack((du, dm)) @ C

    def newton_direction(self, Z, initial, dt, residual):
        """Solve DR(Z) delta = -R(Z) by left-preconditioned GMRES.

        Parameters
        ----------
        Z : array_like, shape (2, Nt, n, n)
            For each of the Nt time steps, Z[0, k] stores u^k and Z[1, k] stores m^(k+1).
        initial : array_like, shape (n, n)
            Prescribed initial density.
        dt : float
            Time step.
        residual : array_like, same shape as Z
            Coupled HJB-FP residual R(Z).

        Returns
        -------
        jax.Array, same shape as Z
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
            tol=rtol, atol=0., restart=cfg.gmres_restart, maxiter=cfg.gmres_maxiter,
            solve_method="incremental",
        )
        return delta.reshape(Z.shape)


# %% Preconditioned Newton-GMRES iteration
def solve_mfg(fd, initial, guess, dt, max_steps=18):
    """Solve the coupled equations by full Newton steps with preconditioned GMRES.

    Parameters
    ----------
    fd : FiniteDifferenceMFG
        Cell-centered discretization.
    initial : array_like, shape (n, n)
        Prescribed initial density.
    guess : array_like, shape (2, Nt, n, n)
        Initial iterate, excluding the two prescribed time boundaries.
    dt : float
        Time step.
    max_steps : int
        Maximum number of Newton updates.

    Returns
    -------
    Z : jax.Array, shape (2, Nt, n, n)
        Last iterate.
    diagnostics : jax.Array, shape (N_diag,)
        Scaled residual, maximum mass error and minimum density, in order.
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
    m = jnp.concatenate((initial[None], Z[1]))
    mass_error = jnp.max(jnp.abs(fd.h**2 * jnp.sum(m, axis=(1, 2)) - 1))
    return Z, jnp.array([err, mass_error, jnp.min(m)])


# %% Reference values
def reference_value(fd, rho, k):
    """Solve the reference system for one initial time and measure.

    Parameters
    ----------
    fd : FiniteDifferenceMFG
        Spatial discretization on the full square.
    rho : array_like, shape (n, n)
        Initial density sampled at all cell centers, before normalization.
    k : int
        Index of the initial time in times, excluding the terminal time.

    Returns
    -------
    values : jax.Array, shape (n, n)
        Initial value function on the full square.
    diagnostics : jax.Array, shape (N_diag,)
        Residual, mass error and minimum density returned by solve_mfg.
    """
    initial = rho / (fd.h**2 * jnp.sum(rho))
    Nt = cfg.steps_per_interval * (len(times) - 1 - k)
    dt = (cfg.T - times[k]) / Nt
    # Start from the prescribed density at every time and its terminal cost.
    data = jnp.stack((fd.terminal_cost(initial), initial))
    guess = jnp.broadcast_to(data[:, None], (2, Nt, fd.n, fd.n))
    Z, diagnostics = solve_mfg(fd, initial, guess, dt)
    return Z[0, 0], diagnostics


# Reuse the compiled solver for all measures at the same comparison time.
reference_value = jax.jit(reference_value, static_argnums=(0, 2))


def solve_reference():
    """Compute reference values on the same test grid as the GP.

    Returns
    -------
    dict
        values has shape (N_times, N_test, Nx_test, Nx_test). The three surfaces
        at time zero are stored separately. Each diagnostic row contains the time
        and measure indices, scaled residual, mass error and minimum density.
        At maturity the terminal cost gives the reference directly.
    """
    fd = FiniteDifferenceMFG(DisplacementMFG(cfg), cfg)
    test = sample_measure_coeffs(cfg.N_test, cfg.test_seed, cfg)
    n = len(fd.test_line)
    values = np.empty((len(times), cfg.N_test, n, n))
    surfaces = np.empty((3, n, n))
    diagnostics = []
    indices = jnp.ix_(fd.indices, fd.indices)

    def compare(rho, k, i):
        mass = fd.h**2 * jnp.sum(rho)
        if abs(float(mass) - 1) > 1.e-8:
            raise ValueError("Initial density is not resolved on the FD grid.")
        if k == len(times) - 1:
            return fd.terminal_cost(rho / mass)[indices]
        u, checks = reference_value(fd, rho, k)
        err, mass_error, minimum = np.asarray(checks)
        # Report the minimum density as in Section 3.2. The tolerance in this
        # example is on cell mass, so multiply the density by the cell area.
        if not (err < cfg.tol and mass_error <= 2e-8 and fd.h**2 * minimum >= -1e-11):
            raise RuntimeError(f"Reference solve failed at time {k}, measure {i}: {checks}")
        diagnostics.append([k, i, err, mass_error, minimum])
        return u[indices]

    # Solve one system at a time so only one GMRES basis is stored.
    for i in range(cfg.N_test):
        measure = {key: value[i] for key, value in test.items()}
        rho = density(measure, fd.x)
        for k in range(len(times)):
            values[k, i] = compare(rho, k, i)
    for j, rho in enumerate(prescribed_densities(fd.x, cfg.sigma_test)):
        surfaces[j] = compare(rho, 0, cfg.N_test + j)
    return dict(values=values, times=times, line=np.asarray(fd.test_line),
                surfaces=surfaces, diagnostics=np.asarray(diagnostics))


# %% Errors over the independent test measures
def compute_errors(U_dagger, U_ref):
    """Compare GP and reference values over all test measures, times and states.

    Parameters
    ----------
    U_dagger, U_ref : array_like, shape (N_times, N_test, Nx_test, Nx_test)
        GP and reference values on the same grid, including maturity.

    Returns
    -------
    E_rel, E_max : float
        Relative L2 error as a ratio and maximum absolute difference.
    """
    # Accumulate by time to avoid another full space-time array.
    squared_error = squared_reference = maximum = 0.
    for prediction, reference in zip(U_dagger, U_ref, strict=True):
        difference = jnp.asarray(prediction) - jnp.asarray(reference)
        squared_error += float(jnp.vdot(difference, difference))
        squared_reference += float(jnp.vdot(reference, reference))
        maximum = max(maximum, float(jnp.max(jnp.abs(difference))))
    E_rel = np.sqrt(squared_error / squared_reference)
    return float(E_rel), maximum


def save_results(gp, reference):
    """Check the grids, print the errors and write errors.json.

    Parameters
    ----------
    gp, reference : dict
        Outputs of solve_master_equation and solve_reference.

    Returns
    -------
    E_rel, E_max : float
        Relative L2 error as a ratio and maximum absolute difference.
    """
    for key in ("times", "line"):
        np.testing.assert_array_equal(gp[key], reference[key])
    E_rel, E_max = compute_errors(gp["values"], reference["values"])
    report = dict(relative=E_rel, maximum_absolute=E_max)
    (output / "errors.json").write_text(json.dumps(report, indent=2))
    print(f"Relative L2 error: {E_rel:.8e}, maximum absolute error: {E_max:.8e}")
    return E_rel, E_max


# %% Figure 3
def plot_results(prediction, truth):
    """Plot the three prescribed measures and compare values at time zero.

    Parameters
    ----------
    prediction, truth : dict
        GP and reference results on the same grid.

    Returns
    -------
    matplotlib.figure.Figure
        Each row shows the density, GP value and absolute difference.
    """
    line = prediction["line"]
    X, Y = np.meshgrid(line, line, indexing="ij")
    rho = np.asarray(prescribed_densities(jnp.stack((X, Y), axis=-1), cfg.sigma_test))
    gp = prediction["surfaces"]
    error = np.abs(gp - truth["surfaces"])
    half = (line[1] - line[0]) / 2
    bounds = (line[0] - half, line[-1] + half)
    fig = plt.figure(figsize=(12, 11), layout="constrained")
    for j, label in enumerate(("Central peak", "Two peaks", "Ring")):
        for col, field in enumerate((rho[j], gp[j])):
            ax = fig.add_subplot(3, 3, 3 * j + col + 1, projection="3d")
            ax.plot_surface(X, Y, field, cmap="viridis", vmin=0,
                            vmax=None if col == 0 else gp.max(), rstride=1, cstride=1,
                            rasterized=True)
            ax.set(xlabel=r"$x_1$" if col else r"$y_1$", ylabel=r"$x_2$" if col else r"$y_2$",
                   title=label if col == 0 else "GP value")
            ax.view_init(30, -58)
            if col:
                ax.set_zlim(0, gp.max())
        ax = fig.add_subplot(3, 3, 3 * j + 3)
        image = ax.imshow(error[j].T, origin="lower", interpolation="nearest",
                          extent=(*bounds, *bounds), cmap="viridis", vmin=0)
        ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", title="Absolute difference")
        fig.colorbar(image, ax=ax)
    return fig


# %% Run the example
if __name__ == "__main__":
    output.mkdir(parents=True, exist_ok=True)
    gp = solve_master_equation()
    np.savez(output / "gp.npz", **gp)
    reference = solve_reference()
    np.savez(output / "reference.npz", **reference)
    save_results(gp, reference)
    plot_results(gp, reference).savefig(output / "figure3.pdf")
