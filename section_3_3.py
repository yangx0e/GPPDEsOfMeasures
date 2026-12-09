"""Section 3.3. A displacement-monotone MFG in two dimensions."""

# %% Parameters
import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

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

    # GP collocation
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
    """Return the Cartesian product of a length-n vector with itself, shape (n, n, 2)."""
    return jnp.stack(jnp.meshgrid(line, line, indexing="ij"), axis=-1)


def comparison_grid(cfg):
    """Return all FD centers, indices inside the test interval, and the selected centers.

    For the paper these vectors have lengths 512, 256 and 256. Both the error
    calculation and the figure use the same central square of cell centers.
    """
    h = 2 * cfg.radius / cfg.Nx_FD
    line = -cfg.radius + (jnp.arange(cfg.Nx_FD) + 0.5) * h
    indices = jnp.where(jnp.abs(line) <= cfg.test_radius)[0]
    return line, indices, line[indices]


def sample_measure_coeffs(N, seed, cfg, collocation=False):
    """Sample N Gaussian mixtures using the paper's original random stream.

    Each row describes one measure. centers has shape (N, C, 2), weights
    (N, C) and sigma (N,), where C is the maximum component count. Unused
    centers have zero weight. Components of a measure share the same sigma.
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
    """Evaluate one mixture at x (..., 2). Return its density, shape (...,)."""
    delta = x[..., None, :] - measure["centers"]
    variance = measure["sigma"]**2
    components = jnp.exp(-jnp.sum(delta**2, axis=-1) / (2 * variance)) / (2 * jnp.pi * variance)
    return components @ measure["weights"]


def prescribed_measures(cfg):
    """Return mixture parameters for the central peak, two peaks and ring.

    Only the feature integrals use angular quadrature for the ring. Its
    density on the FD and plotting grids is evaluated analytically below.
    """
    theta = 2 * jnp.pi * jnp.arange(cfg.N_angles) / cfg.N_angles
    centers = jnp.zeros((3, cfg.N_angles, 2))
    centers = centers.at[1, :2, 0].set(jnp.array([-1., 1.]))
    centers = centers.at[2].set(jnp.column_stack((jnp.cos(theta), jnp.sin(theta))))
    weights = jnp.zeros((3, cfg.N_angles))
    weights = weights.at[0, 0].set(1.).at[1, :2].set(0.5).at[2].set(1 / cfg.N_angles)
    return dict(centers=centers, weights=weights, sigma=jnp.full(3, cfg.sigma_test))


def prescribed_densities(x, sigma):
    """Return the three figure densities, shape (3, ...), at x (..., 2)."""
    variance = sigma**2
    r = jnp.linalg.norm(x, axis=-1)
    central = jnp.exp(-r**2 / (2 * variance))
    offset = jnp.array([1., 0.])
    pair = 0.5 * (jnp.exp(-jnp.sum((x - offset)**2, axis=-1) / (2 * variance))
                  + jnp.exp(-jnp.sum((x + offset)**2, axis=-1) / (2 * variance)))
    # i0e(s) = exp(-s) I_0(s) for s >= 0.
    ring = jnp.exp(-(r - 1)**2 / (2 * variance)) * i0e(r / variance)
    return jnp.stack((central, pair, ring)) / (2 * jnp.pi * variance)


# %% Game costs and measure features
class DisplacementMFG:
    """Costs and feature functions for the two-dimensional master equation."""

    def __init__(self, cfg):
        """Cache the frequencies, feature scales and standard normal quadrature rule."""
        self.nu, self.running, self.terminal = cfg.nu, cfg.running, cfg.terminal
        self.scale = jnp.array([2., 4., 4.])
        indices = square_grid(jnp.arange(-cfg.max_freq, cfg.max_freq + 1)).reshape(-1, 2)
        # Use one of each pair +/- omega. Each frequency contributes cos then sin.
        self.omega = 0.5 * indices[(indices[:, 0] > 0) |
                                   ((indices[:, 0] == 0) & (indices[:, 1] > 0))]
        nodes, weights = hermgauss(cfg.N_quad)
        self.nodes = jnp.sqrt(2.) * square_grid(nodes).reshape(-1, 2)
        self.weights = jnp.outer(weights, weights).ravel() / jnp.pi

    def potential(self, d):
        """Return phi(x-y) for displacements d (..., 2), with output shape (...,)."""
        return jnp.sqrt(0.04 + jnp.sum(d**2, axis=-1)) - 0.2

    def g(self, x):
        """Return g, its gradient and Laplacian at x (..., 2).

        Shapes are (..., 3), (..., 3, 2) and (..., 3). The last three
        feature functions are the components of g divided by self.scale.
        """
        a, b = x[..., 0], x[..., 1]
        zero = jnp.zeros_like(a)
        g = jnp.stack(((1 + b)**2, 2 * (jnp.logaddexp(2*a, -2*a) - jnp.log(2.)),
                       2 * b**2), axis=-1)
        grad = jnp.stack((jnp.stack((zero, 2*(1+b)), axis=-1),
                          jnp.stack((4*jnp.tanh(2*a), zero), axis=-1),
                          jnp.stack((zero, 4*b), axis=-1)), axis=-2)
        lap = jnp.stack((zero + 2, 8 * (1 - jnp.tanh(2*a)**2), zero + 4), axis=-1)
        return g, grad, lap

    def quadrature(self, measure):
        """Return nodes (Q, 2) and weights (Q,) for integration against one mixture.

        Q = C * N_quad**2. The weights already include the mixture probabilities.
        """
        y = measure["centers"][:, None, :] + measure["sigma"] * self.nodes
        weights = measure["weights"][:, None] * self.weights
        return y.reshape(-1, 2), weights.ravel()

    def encode(self, measure):
        """Return z = int psi dm and int Delta psi dm, each of length M.

        For a Gaussian component, E[exp(i omega.y)] is its phase at the
        center times exp(-sigma^2 |omega|^2 / 2). Only g needs quadrature.
        """
        phase = measure["centers"] @ self.omega.T
        omega2 = jnp.sum(self.omega**2, axis=1)
        amplitude = jnp.exp(-0.5 * measure["sigma"]**2 * omega2)
        trig = jnp.stack((measure["weights"] @ jnp.cos(phase),
                          measure["weights"] @ jnp.sin(phase)), axis=-1)
        trig = (amplitude[:, None] * trig).ravel()
        y, weights = self.quadrature(measure)
        g, _, lap_g = self.g(y)
        z = jnp.concatenate((trig, (weights @ g) / self.scale))
        int_lap = jnp.concatenate((-jnp.repeat(omega2, 2) * trig, (weights @ lap_g) / self.scale))
        return z, int_lap

    def grad_psi(self, y):
        """Return spatial gradients of all M feature functions, shape (..., M, 2)."""
        phase = y @ self.omega.T
        trig = jnp.stack((-jnp.sin(phase), jnp.cos(phase)), axis=-1)
        grad = trig[..., None] * self.omega[:, None, :]
        _, grad_g, _ = self.g(y)
        return jnp.concatenate((grad.reshape(*y.shape[:-1], -1, 2),
                                grad_g / self.scale[:, None]), axis=-2)

    def F(self, x, y, quad_weights):
        """Evaluate the running cost at x (P, 2) using nodes y (Q, 2) and weights (Q,)."""
        return self.running * (self.potential(x[:, None] - y[None, :]) @ quad_weights)

    def G(self, x, int_g):
        """Evaluate G at x (P, 2) for one or more integrals of g (..., 3). Return (..., P)."""
        return self.terminal * (int_g @ self.g(x)[0].T)


# %% GP reconstruction and the master equation
def kernel_matrix(x, y, length):
    """Gaussian kernel, shape (N, P), for row vectors x (N, d), y (P, d)."""
    # The Gram identity avoids an (Nm, Nm, M) array on the measure grid.
    distance2 = (jnp.sum(x*x, axis=1)[:, None] + jnp.sum(y*y, axis=1)[None, :]
                 - 2 * (x @ y.T))
    return jnp.exp(-0.5 * distance2 / length**2)


class Ut(NamedTuple):
    """Fixed GP matrices. Passing them to jit as arrays avoids embedding large constants.

    Let P = Nx**2. Coefficients C are stored in the two eigenbases, so
    the coefficients multiplying the original kernels are Q_m @ C @ Q_x.T.
    """
    z: jax.Array
    K_m: jax.Array
    Q_m: jax.Array
    Q_x: jax.Array
    lambda_m: jax.Array
    lambda_x: jax.Array
    denominator: jax.Array
    grad_Kx: jax.Array
    lap_Kx: jax.Array
    int_grad_psi_grad_Kx: jax.Array
    int_lap_psi: jax.Array
    F: jax.Array
    ell_m: float
    ell_x: float
    nu: float
    line: jax.Array

    @classmethod
    def build(cls, model, measures, cfg):
        """Precompute the time-independent matrices for Nm collocation measures."""
        line = jnp.linspace(-cfg.radius, cfg.radius, cfg.Nx)
        x = square_grid(line).reshape(-1, 2)
        z, int_lap_psi = vmap(model.encode)(measures)  # (Nm, M) each
        K_m = kernel_matrix(z, z, cfg.ell_m)
        K_x = kernel_matrix(x, x, cfg.ell_x)
        lambda_m, Q_m = jnp.linalg.eigh(K_m)
        lambda_x, Q_x = jnp.linalg.eigh(K_x)
        denominator = lambda_m[:, None] * lambda_x[None, :] + cfg.nugget
        if float(denominator.min()) <= 0:
            raise ValueError("The regularized kernel must be positive definite.")

        # Derivatives in the first spatial argument, in the spatial eigenbasis.
        delta = x[:, None, :] - x[None, :, :]
        grad_Kx = (-jnp.moveaxis(delta, -1, 0) * K_x / cfg.ell_x**2) @ Q_x
        lap_Kx = (K_x * (jnp.sum(delta**2, axis=-1) / cfg.ell_x**4 - 2 / cfg.ell_x**2)) @ Q_x

        def integrate(measure):
            # H[l,j] = int grad psi_l(y) . grad k_x(y,x_j) m(dy).
            # Separate the two coordinates of k_x on the Cartesian grid.
            y, weights = model.quadrature(measure)
            d = jnp.moveaxis(y, 1, 0)[..., None] - line  # (2, Q, Nx)
            K = jnp.exp(-0.5 * (d / cfg.ell_x)**2)
            dK = -d * K / cfg.ell_x**2
            grad = weights[:, None, None] * model.grad_psi(y)
            H = (jnp.einsum("ql,qa,qb->lab", grad[..., 0], dK[0], K[1])
                 + jnp.einsum("ql,qa,qb->lab", grad[..., 1], K[0], dK[1]))
            return H.reshape(z.shape[1], len(x)) @ Q_x, model.F(x, y, weights)

        # Bound temporary storage for the quadrature. H has shape (Nm, M, P).
        H, F = lax.map(integrate, measures, batch_size=cfg.batch_size)
        return cls(z, K_m, Q_m, Q_x, lambda_m, lambda_x, denominator, grad_Kx,
                   lap_Kx, H, int_lap_psi, F, cfg.ell_m, cfg.ell_x, cfg.nu, line)

    def compute_coefficients(self, Y):
        """Map collocation values Y (Nm, P) to coefficients C (Nm, P) in the eigenbases."""
        Y = Y.reshape(self.denominator.shape)
        return (self.Q_m.T @ Y @ self.Q_x) / self.denominator

    def evaluate(self, C, z_test, line):
        """Evaluate the GP on a square grid for each test feature vector.

        C has shape (Nm, P), z_test (N_test, M), and line (n,). Return
        (N_test, n, n). Separability avoids a large (n**2, P) kernel matrix.
        """
        K_m = kernel_matrix(z_test, self.z, self.ell_m)
        weights = ((K_m @ self.Q_m) @ C) @ self.Q_x.T
        K = kernel_matrix(line[:, None], self.line[:, None], self.ell_x)
        return K @ weights.reshape(len(z_test), len(self.line), len(self.line)) @ K.T

    def Dz(self, direction, C):
        """Differentiate in one feature direction per measure at the collocation points.

        direction has shape (Nm, M). For row i, differentiate the first
        argument of k_m(z_i,z_j) along direction[i]. Return (Nm, P).
        """
        p = direction @ self.z.T - jnp.sum(direction * self.z, axis=1, keepdims=True)
        Dv_Km = self.K_m * (p / self.ell_m**2)
        weights_x = (self.Q_m @ (C * self.lambda_x)) @ self.Q_x.T
        return Dv_Km @ weights_x

    def rhs(self, Y):
        """Evaluate dY/dt at the collocation pairs. Input and output have length Nm * P."""
        C = self.compute_coefficients(Y)
        # B[i,:] represents the spatial GP at m_i in the spatial eigenbasis.
        B = self.Q_m @ (self.lambda_m[:, None] * C)
        grad = B @ self.grad_Kx.transpose(0, 2, 1)  # (2, Nm, P)
        lap = B @ self.lap_Kx.T
        # v_i = int (grad psi . grad_x U - nu Delta psi) dm_i, shape (Nm, M).
        transport = jnp.einsum("ip,ilp->il", B, self.int_grad_psi_grad_Kx)
        direction = transport - self.nu * self.int_lap_psi
        return (0.5 * jnp.sum(grad**2, axis=0) - self.nu * lap
                + self.Dz(direction, C) - self.F).ravel()


def solve_master_equation():
    """Integrate the collocation ODE and evaluate on FD centers without interpolation.

    values has shape (N_times, N_test, n, n). Only the three plotted measures
    need additional evaluations, all at time zero.
    """
    model = DisplacementMFG(cfg)
    measures = sample_measure_coeffs(cfg.Nm, cfg.seed, cfg, collocation=True)
    u = Ut.build(model, measures, cfg)
    x = square_grid(u.line).reshape(-1, 2)
    terminal = model.G(x, u.z[:, -3:] * model.scale)
    rhs = jax.jit(Ut.rhs)
    sol = solve_ivp(lambda t, Y: np.asarray(rhs(u, Y)), (cfg.T, 0.), np.asarray(terminal).ravel(),
                    method="DOP853", t_eval=times[::-1], rtol=cfg.rtol, atol=cfg.atol)
    if not sol.success:
        raise RuntimeError(sol.message)

    _, _, line = comparison_grid(cfg)
    test = sample_measure_coeffs(cfg.N_test, cfg.test_seed, cfg)
    z_test, _ = vmap(model.encode)(test)
    z_plot, _ = vmap(model.encode)(prescribed_measures(cfg))

    # Reverse the DOP853 output so C[k] contains the coefficients at times[k].
    C = vmap(u.compute_coefficients)(jnp.asarray(sol.y.T[::-1]))  # (N_times, Nm, Nx**2)
    values = vmap(u.evaluate, in_axes=(0, None, None))(C, z_test, line)
    surfaces = u.evaluate(C[0], z_plot, line)
    return dict(values=np.asarray(values), times=times, line=np.asarray(line),
                surfaces=np.asarray(surfaces))


# %% Finite differences on a cell-centered square
class FiniteDifferenceMFG:
    """Coupled HJB-FP system with reflecting boundaries on [-radius, radius]^2."""

    def __init__(self, model, cfg):
        """Cache the grid, costs and Neumann spectrum. Each spatial field has shape (n, n)."""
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
        """Return F(x,m) on the grid for density m (n, n), using a padded convolution."""
        padded = jnp.fft.rfft2(m, s=(2*self.n, 2*self.n))
        integral = jnp.fft.irfft2(padded * self.phi_fft)
        return self.model.running * integral[:self.n, :self.n]

    def terminal_cost(self, m):
        """Return G(x,m) (n, n). The cell area h^2 enters the integral of g once."""
        int_g = self.h**2 * jnp.einsum("ij,ijl->l", m, self.g)
        return self.model.terminal * (self.g @ int_g)

    def spatial_HJB(self, u):
        """Discretize -nu Delta u + |grad u|^2/2 on one (n, n) time slice.

        Reflection across the cell faces gives u[-1] = u[0], u[-2] = u[1]
        on the left, and similarly on the other three sides.
        """
        padded = jnp.pad(u, 2, mode="symmetric")
        left = jnp.stack((padded[1:-3, 2:-2], padded[2:-2, 1:-3]))
        right = jnp.stack((padded[3:-1, 2:-2], padded[2:-2, 3:-1]))
        left2 = jnp.stack((padded[:-4, 2:-2], padded[2:-2, :-4]))
        right2 = jnp.stack((padded[4:, 2:-2], padded[2:-2, 4:]))
        D_minus = (3*u - 4*left + left2) / (2*self.h)
        D_plus = (-3*u + 4*right - right2) / (2*self.h)
        lap = (left - 2*u + right) / self.h**2
        p = jnp.where(D_minus > 0, D_minus, 0.)
        q = jnp.where(D_plus < 0, D_plus, 0.)
        return jnp.sum(-self.model.nu * lap + 0.5 * (p**2 + q**2), axis=0)

    def spatial_HJB_FP(self, u, m):
        """Return the HJB and FP spatial terms at one time, both of shape (n, n).

        The FP operator is the transpose of the linearized spatial HJB
        operator applied to m. This includes the boundary stencil.
        """
        HJB, transpose = jax.vjp(self.spatial_HJB, u)
        return HJB - self.running_cost(m), transpose(m)[0]

    def full_fields(self, Z, initial):
        """Recover both fields (Nt+1, n, n) by imposing m^0 and u^Nt = G(.,m^Nt)."""
        u, m = Z
        return (jnp.concatenate((u, self.terminal_cost(m[-1])[None])),
                jnp.concatenate((initial[None], m)))

    def HJB_FP(self, Z, initial, dt):
        """Return the Crank-Nicolson residual, shape (2, Nt, n, n).

        Z[0,k] = u^k and Z[1,k] = m^(k+1). Each row k corresponds to
        [t_k,t_(k+1)]. initial is the prescribed (n,n) density; dt is the step.
        """
        u, m = self.full_fields(Z, initial)
        HJB, FP = vmap(self.spatial_HJB_FP)(u, m)
        backward = u[:-1] - u[1:] + 0.5 * dt * (HJB[:-1] + HJB[1:])
        forward = m[1:] - m[:-1] + 0.5 * dt * (FP[:-1] + FP[1:])
        return jnp.stack((backward, forward))

    def heat_preconditioner(self, rhs, dt):
        """Apply the inverse diffusion preconditioner to rhs (2, Nt, n, n).

        The correction has the same shape. We retain the time differences,
        the Neumann diffusion and the linear terminal coupling. The cosine
        transform acts only in space, leaving the time axis unchanged.
        """
        weight = 1 / (1 + 0.5 * dt * self.model.nu * self.neg_laplacian_eigenvalues)

        def heat_step(previous, b):
            current = (2 * weight - 1) * previous + weight * b
            return current, current

        C = self.C
        rhs_u, rhs_m = C @ rhs @ C.T  # Each field has shape (Nt, n, n).
        dm_T, dm = lax.scan(heat_step, jnp.zeros_like(rhs_m[0]), rhs_m)

        # Orthogonality gives <g_l, dm> = <g_hat_l, dm_hat>, so we can
        # apply the terminal condition directly in cosine coordinates.
        int_g = self.h**2 * jnp.einsum("lij,ij->l", self.g_hat, dm_T)  # (3,)
        du_T = self.model.terminal * jnp.einsum("l,lij->ij", int_g, self.g_hat)
        _, du = lax.scan(heat_step, du_T, rhs_u, reverse=True)
        return C.T @ jnp.stack((du, dm)) @ C

    def newton_direction(self, Z, initial, dt, residual):
        """Solve DR(Z) delta = -R(Z) by preconditioned GMRES without forming DR.

        Z, residual and delta have shape (2, Nt, n, n). initial has shape (n, n).
        The linear tolerance decreases with the scaled nonlinear residual.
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


# %% Coupled Newton iteration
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
        Scaled residual, maximum mass error and minimum cell mass, in order.
    """
    def update(state):
        iteration, Z, r = state
        Z = Z + fd.newton_direction(Z, initial, dt, r)
        return iteration + 1, Z, fd.HJB_FP(Z, initial, dt)

    _, Z, r = lax.while_loop(
        lambda state: (state[0] < max_steps) & (jnp.max(jnp.abs(state[2])) / dt >= cfg.tol),
        update, (0, guess, fd.HJB_FP(guess, initial, dt)),
    )
    m = jnp.concatenate((initial[None], Z[1]))
    mass = fd.h**2 * jnp.sum(m, axis=(1, 2))
    diagnostics = jnp.array([jnp.max(jnp.abs(r))/dt, jnp.max(jnp.abs(mass-1)), fd.h**2*m.min()])
    return Z, diagnostics


def reference_value(fd, rho, k):
    """Return the full initial value field (n,n) and diagnostics for one density.

    The input rho is sampled at all FD centers. k indexes a comparison time
    before T. The spatial restriction is applied only after solving the PDE.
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
    """Solve the HJB-FP system separately for each initial time and test measure.

    Return values (N_times, N_test, n, n) and the three surfaces (3, n, n)
    at time zero. Here n counts the selected cell centers per coordinate.
    No spatial interpolation is used. The solution at T is the terminal cost.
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
        if k == len(times)-1:
            return fd.terminal_cost(rho / mass)[indices]
        u, checks = reference_value(fd, rho, k)
        err, mass_error, minimum = np.asarray(checks)
        if not (err < cfg.tol and mass_error <= 2.e-8 and minimum >= -1.e-11):
            raise RuntimeError(f"Reference solve failed at time {k}, measure {i}: {checks}")
        diagnostics.append([k, i, err, mass_error, minimum])
        return u[indices]

    for i in range(cfg.N_test):
        measure = {key: value[i] for key, value in test.items()}
        rho = density(measure, fd.x)
        for k in range(len(times)):
            values[k, i] = compare(rho, k, i)
    for j, rho in enumerate(prescribed_densities(fd.x, cfg.sigma_test)):
        surfaces[j] = compare(rho, 0, cfg.N_test + j)
    return dict(values=values, times=times, line=np.asarray(fd.test_line),
                surfaces=surfaces, diagnostics=np.asarray(diagnostics))


# %% Errors and Figure 3
def compute_errors(U_dagger, U_ref):
    """Return relative L2 and maximum absolute errors over the independent tests.

    Both inputs have shape (N_times, N_test, n, n). Accumulate by time so
    computing the norms does not allocate another full space-time array.
    """
    squared_error = squared_reference = maximum = 0.
    for prediction, reference in zip(U_dagger, U_ref, strict=True):
        difference = jnp.asarray(prediction) - jnp.asarray(reference)
        squared_error += float(jnp.vdot(difference, difference))
        squared_reference += float(jnp.vdot(reference, reference))
        maximum = max(maximum, float(jnp.max(jnp.abs(difference))))
    return np.sqrt(squared_error / squared_reference), maximum


def save_results(gp, reference):
    """Check the two grids and write the errors as a ratio and an absolute value."""
    for key in ("times", "line"):
        np.testing.assert_array_equal(gp[key], reference[key])
    relative, maximum = compute_errors(gp["values"], reference["values"])
    report = dict(relative=relative, maximum_absolute=maximum)
    (output / "errors.json").write_text(json.dumps(report, indent=2))
    print(f"Relative L2 error: {relative:.8e}, maximum absolute error: {maximum:.8e}")
    return relative, maximum


def plot_results(prediction, truth):
    """Plot the three densities, GP values and pointwise errors at t=0 on the same cells."""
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
            ax = fig.add_subplot(3, 3, 3*j+col+1, projection="3d")
            ax.plot_surface(X, Y, field, cmap="viridis", vmin=0,
                            vmax=None if col == 0 else gp.max(), rstride=1, cstride=1,
                            rasterized=True)
            ax.set(xlabel=r"$x_1$" if col else r"$y_1$", ylabel=r"$x_2$" if col else r"$y_2$",
                   title=label if col == 0 else "GP value")
            ax.view_init(30, -58)
            if col:
                ax.set_zlim(0, gp.max())
        ax = fig.add_subplot(3, 3, 3*j+3)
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
