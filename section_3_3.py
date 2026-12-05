"""Section 3.3. A displacement-monotone MFG in two dimensions."""

# %% Parameters
from pathlib import Path
from types import SimpleNamespace
import os, json
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import i0e
from joblib import Parallel, delayed, parallel_config
from numba import njit
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
from numpy.polynomial.hermite import hermgauss
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.special import j0

cfg = SimpleNamespace(
    T=0.5,
    nu=0.05,
    running=0.002,
    terminal=0.03,
    # GP collocation. Nx counts points per spatial coordinate.
    Nm=16384,
    Nx=41,
    ell_x=0.6,
    ell_m=8,
    nugget=1.0e-8,
    N_quad=16,
    seed=2026110301,
    rtol=1.0e-8,
    atol=1.0e-10,
    # Test measures and comparison times, including 0 and T.
    N_test=200,
    test_seed=2026110302,
    N_times=20,
    # Finite differences. Each comparison interval contains this many time steps.
    Nx_FD=512,
    steps_per_interval=4,
    tol=8.0e-9,
    workers=int(os.environ.get("MFG_WORKERS", "1")),
    threads=int(os.environ.get("MFG_THREADS", "8")),
)
if min(cfg.workers, cfg.threads) < 1:
    raise ValueError("Worker and thread counts must be positive.")
times = np.linspace(0, cfg.T, cfg.N_times)
output = Path("outputs/section33")


# %% Covariance kernel
def spatial_jet(x, centers, length):
    d = np.asarray(x)[:, None] - np.asarray(centers)[None]
    k = np.exp(-0.5 * np.sum(d * d, -1) / length**2)
    return k, -k[..., None] * d / length**2, k * (np.sum(d * d, -1) / length**4 - 2 / length**2)


# %% The game, sampling and feature functions
class DisplacementMFG:
    def __init__(self, cfg):
        self.nu = cfg.nu
        self.running, self.terminal = cfg.running, cfg.terminal
        self.trough_scale, self.vertical_scale = 2.0, 2.0
        self.ell_x, self.ell_m = cfg.ell_x, cfg.ell_m
        self.order, self.threads = cfg.N_quad, cfg.threads
        self.scale = np.array([2.0, 4.0, 4.0])
        self.frequencies = 0.5 * np.array(
            [(p, q) for p in range(4) for q in range(-3, 4) if p > 0 or q > 0]
        )

    def potential(self, displacement):
        return np.sqrt(0.04 + np.sum(np.asarray(displacement) ** 2, axis=-1)) - 0.2

    def g(self, x):
        a, b = np.asarray(x)[..., 0], np.asarray(x)[..., 1]
        return np.stack(
            (
                (1 + b) ** 2,
                self.trough_scale * (np.logaddexp(2 * a, -2 * a) - np.log(2)),
                self.vertical_scale * b * b,
            ),
            axis=-1,
        )

    def grad_g(self, x):
        a, b = np.asarray(x)[..., 0], np.asarray(x)[..., 1]
        zero = np.zeros_like(a)
        return np.stack(
            (
                np.stack((zero, 2 * (1 + b)), -1),
                np.stack((2 * self.trough_scale * np.tanh(2 * a), zero), -1),
                np.stack((zero, 2 * self.vertical_scale * b), -1),
            ),
            axis=-2,
        )

    def lap_g(self, x):
        a = np.asarray(x)[..., 0]
        return np.stack(
            (
                np.full_like(a, 2.0),
                4 * self.trough_scale * (1 - np.tanh(2 * a) ** 2),
                np.full_like(a, 2 * self.vertical_scale),
            ),
            axis=-1,
        )

    def F(self, x, y, mass):
        distance = cdist(x, y, "sqeuclidean")
        return self.running * ((np.sqrt(0.04 + distance) - 0.2) @ mass)

    def G(self, x, int_g):
        return self.terminal * int_g @ self.g(x).T

    def sample(self, count, seed, training=False):
        rng = np.random.default_rng(seed)
        centers, weights = np.zeros((count, 8, 2)), np.zeros((count, 8))
        for i in range(count):
            components = rng.integers(1, 9)
            centers[i, :components] = rng.uniform(-1, 1, (components, 2))
            weights[i, :components] = 1 / components
        scales = np.full((count, 8), 0.15)
        if training:
            centers *= 1.25
            sigma = np.random.default_rng(seed + 1000000007).uniform(0.1, 0.3, count)
            scales = np.broadcast_to(sigma[:, None], scales.shape).copy()
        return dict(centers=centers, weights=weights, scales=scales)

    def subset(self, laws, indices):
        return {key: value[indices] for key, value in laws.items()}

    def prescribed_measures(self, angles=128):
        theta = 2 * np.pi * np.arange(angles) / angles
        centers, weights = np.zeros((3, angles, 2)), np.zeros((3, angles))
        weights[0, 0] = 1.0
        centers[1, :2] = [[-1.0, 0.0], [1.0, 0.0]]
        weights[1, :2] = 0.5
        centers[2] = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
        weights[2] = 1 / angles
        return dict(centers=centers, weights=weights, scales=np.full((3, angles), 0.15))

    def quadrature(self, laws):
        h, w = hermgauss(self.order)
        nodes = np.stack(np.meshgrid(h, h, indexing="ij"), -1).reshape(-1, 2)
        weights = np.outer(w, w).ravel() / np.pi
        q = laws["centers"][:, :, None] + np.sqrt(2) * laws["scales"][:, :, None, None] * nodes
        mass = laws["weights"][:, :, None] * weights
        return q.reshape(len(q), -1, 2), mass.reshape(len(q), -1)

    def density(self, laws, x):
        d = np.asarray(x)[None, None] - laws["centers"][:, :, None]
        variance = laws["scales"][:, :, None] ** 2
        return np.sum(
            laws["weights"][:, :, None]
            * np.exp(-0.5 * np.sum(d * d, -1) / variance)
            / (2 * np.pi * variance),
            axis=1,
        )

    def prescribed_densities(self, x, sigma=0.15):
        r2 = np.sum(np.asarray(x) ** 2, axis=-1)
        central = np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2)
        pair = 0.5 * sum(
            np.exp(-np.sum((x - c) ** 2, -1) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
            for c in (np.array([-1.0, 0.0]), np.array([1.0, 0.0]))
        )
        r = np.sqrt(r2)
        ring = np.exp(-((r - 1) ** 2) / (2 * sigma**2)) * i0e(r / sigma**2) / (2 * np.pi * sigma**2)
        return np.stack((central, pair, ring))

    def grid(self, side, radius, cells=False):
        line = (
            -radius + (np.arange(side) + 0.5) * 2 * radius / side
            if cells
            else np.linspace(-radius, radius, side)
        )
        return np.stack(np.meshgrid(line, line, indexing="ij"), -1).reshape(-1, 2)

    def nonlinear_moments(self, laws):
        values, lap = [], []
        for start in range(0, len(laws["weights"]), 8):
            q, mass = self.quadrature(self.subset(laws, slice(start, start + 8)))
            values.append(np.einsum("bq,bqa->ba", mass, self.g(q)))
            lap.append(np.einsum("bq,bqa->ba", mass, self.lap_g(q)))
        return np.concatenate(values), np.concatenate(lap)

    def encode(self, laws):
        phase = laws["centers"] @ self.frequencies.T
        amp = np.exp(-0.5 * laws["scales"][..., None] ** 2 * np.sum(self.frequencies**2, axis=1))
        fourier = np.sum(
            laws["weights"][..., None, None]
            * np.stack((np.cos(phase), np.sin(phase)), -1)
            * amp[..., None],
            axis=1,
        )
        return np.column_stack(
            (fourier.reshape(len(fourier), -1), self.nonlinear_moments(laws)[0] / self.scale)
        )

    def encode_prescribed(self):
        z = self.encode(self.prescribed_measures())
        a = j0(np.linalg.norm(self.frequencies, axis=1)) * np.exp(
            -0.5 * 0.15**2 * np.sum(self.frequencies**2, axis=1)
        )
        z[2, :-3] = np.stack((a, np.zeros_like(a)), axis=-1).ravel()
        return z

    def grad_psi(self, q):
        phase = q @ self.frequencies.T
        fourier = (
            np.stack((-np.sin(phase), np.cos(phase)), -1)[..., None] * self.frequencies[:, None, :]
        ).reshape(*q.shape[:-1], 48, 2)
        return np.concatenate((fourier, self.grad_g(q) / self.scale[:, None]), axis=-2)

    def kernel(self, X, Y, length):
        K = cdist(X / length, Y / length, "sqeuclidean")
        K *= -0.5
        return np.exp(K, out=K)

    def build_transport_matrix(self, i):
        # H[i,l,j] = integral grad psi_l(y) dot grad_x k_x(y,x_j) m_i(dy).
        # On the Cartesian grid the spatial Gaussian separates in y_1 and y_2.
        y, mass = self.quadrature(self.subset(self.measures, slice(i, i + 1)))
        keep = mass[0] > 0
        y, mass = y[0, keep], mass[0, keep]
        line = np.unique(self.x[:, 0])
        dx1 = y[:, 0, None] - line
        dx2 = y[:, 1, None] - line
        K1 = np.exp(-0.5 * (dx1 / self.ell_x) ** 2)
        K2 = np.exp(-0.5 * (dx2 / self.ell_x) ** 2)
        grad = self.grad_psi(y) * mass[:, None, None]
        dK1 = -dx1 * K1 / self.ell_x**2
        dK2 = -dx2 * K2 / self.ell_x**2
        H = np.einsum("ql,qa,qb->lab", grad[:, :, 0], dK1, K2, optimize=True)
        H += np.einsum("ql,qa,qb->lab", grad[:, :, 1], K1, dK2, optimize=True)
        self.H[i] = H.reshape(self.z.shape[1], len(self.x))
        self.F_values[i] = self.F(self.x, y, mass)

    def build_matrices(self, measures, x, nugget):
        self.measures, self.x = measures, x
        self.z = self.encode(measures)
        self.K_m = self.kernel(self.z, self.z, self.ell_m)
        K_x, dK_x, lapK_x = spatial_jet(x, x, self.ell_x)
        lambda_m, self.Q_m = eigh(self.K_m, driver="evd")
        lambda_x, self.Q_x = eigh(K_x, driver="evd")
        self.D = lambda_m[:, None] * lambda_x + nugget
        if self.D.min() <= 0.5 * nugget:
            raise ValueError("Check the regularization of the Gram matrix.")
        # Recover both spectra from D using the same normalization as the paper run.
        xmax = self.Q_x[:, -1] @ (K_x @ self.Q_x[:, -1])
        self.lambda_m = (self.D[:, -1] - nugget) / xmax
        self.lambda_x = (self.D[-1] - nugget) / self.lambda_m[-1]
        self.lapK_x = lapK_x @ self.Q_x
        self.dK_x = [dK_x[..., j] @ self.Q_x for j in range(2)]

        omega2 = np.repeat(np.sum(self.frequencies**2, axis=1), 2)
        self.int_lap_psi = np.column_stack(
            (-self.z[:, :-3] * omega2, self.nonlinear_moments(measures)[1] / self.scale)
        )
        self.F_values = np.empty_like(self.D)
        self.H = np.empty((len(self.z), self.z.shape[1], len(x)))
        with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(self.threads) as pool:
            for _ in pool.map(self.build_transport_matrix, range(len(self.z))):
                pass
        # Store H in the spatial eigenbasis, in blocks to limit memory.
        for i in range(0, len(self.z), 128):
            block = self.H[i : i + 128].reshape(-1, len(x))
            block[:] = block @ self.Q_x

    def terminal_values(self):
        return self.G(self.x, self.z[:, -3:] * self.scale).ravel()

    def compute_U_dagger_coeffs(self, Y):
        """Return C in the eigenbases. The physical coefficients are Q_m C Q_x.T."""
        Y = Y.reshape(self.D.shape)
        return (self.Q_m.T @ Y @ self.Q_x) / self.D

    def U_dagger(self, z_query, x_query, C):
        Km = self.kernel(z_query, self.z, self.ell_m) @ self.Q_m
        Kx = self.kernel(x_query, self.x, self.ell_x) @ self.Q_x
        return (Km @ C) @ Kx.T

    def grad_U_dagger(self, B):
        return [B @ dK.T for dK in self.dK_x]

    def lap_U_dagger(self, B):
        return B @ self.lapK_x.T

    def first_measure_terms(self, B, C):
        # Integrate grad psi_l dot grad U - nu Delta psi_l against m_i.
        transport = np.einsum("ij,ilj->il", B, self.H)
        direction = (transport - self.nu * self.int_lap_psi) / self.ell_m**2
        weights_x = (self.Q_m @ (C * self.lambda_x)) @ self.Q_x.T
        result = np.empty_like(B)
        for i in range(0, len(B), 512):
            rows = slice(i, i + 512)
            # Directional derivative in the first argument of k_m.
            dKm = direction[rows] @ self.z.T
            dKm -= (direction[rows] * self.z[rows]).sum(1)[:, None]
            dKm *= self.K_m[rows]
            result[rows] = dKm @ weights_x
        return result

    def rhs(self, t, Y):
        C = self.compute_U_dagger_coeffs(Y)
        B = self.Q_m @ (self.lambda_m[:, None] * C)
        dY = -self.nu * self.lap_U_dagger(B) - self.F_values
        for U_x in self.grad_U_dagger(B):
            dY += 0.5 * U_x**2
        dY += self.first_measure_terms(B, C)
        return dY.ravel()


# %% Spatial discretization of the reference HJB and FP equations
@njit
def spatial_HJB_FP(u, m, du, dm, neighbors, h, sign, linear, nu):
    # Gather the HJB stencil and scatter its transpose into the FP residual.
    HJB, FP = np.zeros_like(u), np.zeros_like(m)
    for t in range(u.shape[0]):
        for j in range(u.shape[1]):
            for axis in range(neighbors.shape[1]):
                l2, left, right, r2 = neighbors[j, axis]
                D_minus = (3 * u[t, j] - 4 * u[t, left] + u[t, l2]) / (2 * h)
                D_plus = (-3 * u[t, j] + 4 * u[t, right] - u[t, r2]) / (2 * h)
                active_minus, active_plus = sign * D_minus > 0, sign * D_plus < 0
                D_minus, D_plus = D_minus * active_minus, D_plus * active_plus
                viscosity = nu / (h * h)
                if linear:
                    delta_minus = (3 * du[t, j] - 4 * du[t, left] + du[t, l2]) / (2 * h)
                    delta_plus = (-3 * du[t, j] + 4 * du[t, right] - du[t, r2]) / (2 * h)
                    HJB[t, j] += (
                        viscosity * (2 * du[t, j] - du[t, left] - du[t, right])
                        + D_minus * delta_minus
                        + D_plus * delta_plus
                    )
                    P = (dm[t, j] * D_minus + m[t, j] * delta_minus * active_minus) / (2 * h)
                    Q = (dm[t, j] * D_plus + m[t, j] * delta_plus * active_plus) / (2 * h)
                    diffusion = viscosity * dm[t, j]
                else:
                    HJB[t, j] += viscosity * (2 * u[t, j] - u[t, left] - u[t, right]) + 0.5 * (
                        D_minus * D_minus + D_plus * D_plus
                    )
                    P, Q = m[t, j] * D_minus / (2 * h), m[t, j] * D_plus / (2 * h)
                    diffusion = viscosity * m[t, j]
                FP[t, j] += 2 * diffusion + 3 * (P - Q)
                FP[t, left] -= diffusion + 4 * P
                FP[t, l2] += P
                FP[t, right] += 4 * Q - diffusion
                FP[t, r2] -= Q
    return HJB, FP


@njit
def heat_sweep(du, dm, inverse):
    for t in range(len(du) - 2, -1, -1):
        du[t] = du[t] * inverse + (2 * inverse - 1) * du[t + 1]
    for t in range(1, len(dm)):
        dm[t] = dm[t] * inverse + (2 * inverse - 1) * dm[t - 1]


# %% The coupled finite difference system
class FiniteDifferenceMFG:
    """Cell-centered square grid. Reflect the HJB stencil and transpose it for FP."""

    dim = 2

    def __init__(self, model, measures, n, steps, remaining, radius=4.0):
        self.model, self.measures = model, measures
        self.n, self.size, self.steps = n, n * n, steps
        self.dt, self.h = remaining / steps, 2 * radius / n
        self.line = -radius + (np.arange(n) + 0.5) * self.h
        ix = np.stack(np.unravel_index(np.arange(n * n), (n, n)), axis=-1)
        neighbors = []
        for axis in range(2):
            layer = []
            for offset in (-2, -1, 1, 2):
                w = ix.copy()
                j = w[:, axis] + offset
                w[:, axis] = np.where(j < 0, -1 - j, np.where(j >= n, 2 * n - 1 - j, j))
                layer.append(np.ravel_multi_index(tuple(w.T), (n, n)))
            neighbors.append(np.stack(layer, axis=-1))
        self.nb = np.stack(neighbors, axis=1).astype(np.int32)
        self.xy = np.stack(np.meshgrid(self.line, self.line, indexing="ij"), axis=-1)
        self.phi = self.model.g(self.xy).reshape(-1, 3)
        offsets = np.r_[np.arange(n), 0, np.arange(1 - n, 0)] * self.h
        self.mult = fft.rfft2(
            self.model.potential(np.stack(np.meshgrid(offsets, offsets, indexing="ij"), -1))
        )
        e = 4 * np.sin(np.pi * np.arange(n) / (2 * n)) ** 2 / self.h**2
        self.inv = 1 / (1 + 0.5 * self.dt * self.model.nu * (e[:, None] + e).ravel())

    def initial(self, i):
        if i < len(self.measures["weights"]):
            rho = self.model.density(
                self.model.subset(self.measures, slice(i, i + 1)), self.xy.reshape(-1, 2)
            )[0]
        else:
            rho = self.model.prescribed_densities(self.xy)[
                i - len(self.measures["weights"])
            ].ravel()
        mass = rho.sum() * self.h**2
        if abs(mass - 1) > 1e-8:
            raise ValueError("Initial density is not resolved on this grid")
        return rho / mass

    def costs(self, m, direction=None):
        # Both population costs are linear in the measure in this example.
        v = m if direction is None else direction
        n = self.n
        f = np.empty_like(v)
        for t in range(len(v)):
            padded = fft.rfft2(v[t].reshape(n, n), s=(2 * n, 2 * n))
            f[t] = fft.irfft2(padded * self.mult)[:n, :n].ravel() * (self.model.running * self.h**2)
        return f, self.model.terminal * self.h**2 * (self.phi @ (v[-1] @ self.phi))

    def HJB_FP(self, Z, m_initial):
        """Stack both residuals at all time levels, including u(T) and m(t)."""
        return self.assemble(Z, m_initial)

    def Jacobian(self, Z, dZ):
        """Apply the Jacobian of the entire HJB-FP system to (du, dm)."""
        return self.assemble(Z, None, dZ)

    def assemble(self, Z, m_initial, dZ=None):
        shape = (2, self.steps + 1, self.size)
        u, m = Z.reshape(shape)
        linear = dZ is not None
        v, rho = dZ.reshape(shape) if linear else (u, m)
        # Keep the one-sided stencil of this example in the HJB equation
        # and its transpose in the FP equation, including at the boundary.
        HJB, FP = spatial_HJB_FP(u, m, v, rho, self.nb, self.h, 1, linear, self.model.nu)
        F, G = self.costs(m, rho if linear else None)
        HJB -= F

        # Crank-Nicolson in time. The two blocks share the same (u,m).
        residual = np.empty(shape)
        R_HJB, R_FP = residual
        R_HJB[:-1] = v[:-1] - v[1:] + 0.5 * self.dt * (HJB[:-1] + HJB[1:])
        R_HJB[-1] = v[-1] - G
        R_FP[1:] = rho[1:] - rho[:-1] + 0.5 * self.dt * (FP[1:] + FP[:-1])
        R_FP[0] = rho[0] if linear else rho[0] - m_initial
        return residual.ravel()

    def precondition(self, r):
        q = r.reshape(2, self.steps + 1, *((self.n,) * self.dim))
        s = fft.dctn(q, axes=(-2, -1), norm="ortho")
        a, b = s.reshape(2, self.steps + 1, -1)
        heat_sweep(a, b, self.inv)
        return fft.idctn(s, axes=(-2, -1), norm="ortho").ravel()

    def solve_mfg(self, i, initial=None, *, guess=None, trajectory=False, max_steps=18):
        initial = self.initial(i) if initial is None else initial
        if guess is None:
            z = np.empty((2, self.steps + 1, self.size))
            z[1] = initial
            _, g = self.costs(initial[None])
            z[0] = g
        else:
            z = np.asarray(guess).reshape(2, self.steps + 1, self.size)
        z = z.ravel()
        history = []
        for it in range(max_steps):
            r = self.HJB_FP(z, initial)
            blocks = r.reshape(2, self.steps + 1, -1)
            err = max(
                abs(blocks[0, -1]).max(),
                abs(blocks[1, 0]).max(),
                abs(blocks[0, :-1]).max() / self.dt,
                abs(blocks[1, 1:]).max() / self.dt,
            )
            history.append(float(err))
            if not np.isfinite(err):
                raise ValueError("Nonfinite residual")
            if err < cfg.tol:
                u, m = z.reshape(2, self.steps + 1, -1)
                mass_error = abs(m.sum(-1) * self.h**self.dim - 1).max()
                minimum = m.min() * self.h**2
                if mass_error > 2e-8 or minimum < -1e-11:
                    raise ValueError(f"Invalid density: {minimum}, mass {mass_error}")
                value = z.reshape(2, self.steps + 1, self.size) if trajectory else u[0].copy()
                return value, history, float(mass_error), float(minimum)
            shape = (z.size, z.size)
            A = LinearOperator(shape, matvec=lambda v: self.Jacobian(z, v), dtype=float)
            M = LinearOperator(shape, matvec=self.precondition, dtype=float)
            delta, info = gmres(
                A, -r, M=M, rtol=min(0.015, max(5e-8, 0.005 * err)), atol=0, restart=12, maxiter=25
            )
            if info:
                raise ValueError(f"GMRES failed: {info}, Newton residual {err}")
            old = np.linalg.norm(r)
            for j in range(14):
                candidate = z + (0.5**j) * delta
                try:
                    improvement = np.linalg.norm(self.HJB_FP(candidate, initial)) < old
                except ValueError:
                    improvement = False
                if improvement:
                    z = candidate
                    break
            else:
                raise ValueError("Newton line search failed")
        raise ValueError(f"Newton did not converge: {history}")


# %% GP solution at the comparison points
def solve_master_equation():
    mfg = DisplacementMFG(cfg)
    measures = mfg.sample(cfg.Nm, cfg.seed, training=True)
    x = mfg.grid(cfg.Nx, 4.0)
    test = mfg.sample(cfg.N_test, cfg.test_seed)
    z_test = np.vstack((mfg.encode(test), mfg.encode_prescribed()))
    x_test = mfg.grid(33, 2.0)

    with threadpool_limits(limits=cfg.threads, user_api="blas"):
        mfg.build_matrices(measures, x, cfg.nugget)
        Y_T = mfg.terminal_values()
        with threadpool_limits(limits=1, user_api="blas"):
            sol = solve_ivp(
                mfg.rhs,
                (cfg.T, 0.0),
                Y_T,
                method="DOP853",
                t_eval=times[::-1],
                rtol=cfg.rtol,
                atol=cfg.atol,
            )
        if not sol.success:
            raise RuntimeError(sol.message)

        # Return values in increasing time order, also using the GP at T.
        U = []
        for Y in sol.y.T[::-1]:
            weights = mfg.compute_U_dagger_coeffs(Y)
            U.append(mfg.U_dagger(z_test, x_test, weights))
        weights = mfg.compute_U_dagger_coeffs(sol.y[:, -1])
        surface = mfg.U_dagger(z_test[-3:], mfg.grid(129, 2.0), weights)
        return dict(
            values=np.stack(U), times=times, query=x_test, surfaces=surface.reshape(3, 129, 129)
        )


# %% Reference values
def sample_grid(solver, u, dense):
    spline = RectBivariateSpline(solver.line, solver.line, u.reshape(solver.n, solver.n))
    q = np.linspace(-2, 2, 33)
    v = spline(q, q).ravel()
    q = np.linspace(-2, 2, 129)
    return v, spline(q, q) if dense else None


def terminal_reference(model, test):
    mesh = FiniteDifferenceMFG(model, test, cfg.Nx_FD, 1, cfg.T)
    int_g = np.stack([mesh.initial(i) @ mesh.phi for i in range(cfg.N_test + 3)]) * mesh.h**2
    return model.G(model.grid(33, 2.0), int_g)


def reference_at_time(k, indices):
    model = DisplacementMFG(cfg)
    test = model.sample(cfg.N_test, cfg.test_seed)
    steps = cfg.steps_per_interval * (len(times) - 1 - k)
    args = (model, test, cfg.Nx_FD, steps, cfg.T - times[k])
    fd = FiniteDifferenceMFG(*args)
    rows = []
    for i in indices:
        u, history, mass_error, minimum = fd.solve_mfg(i)
        values, surface = sample_grid(fd, u, k == 0 and i >= cfg.N_test)
        rows.append((k, i, values, surface, history[-1], mass_error, minimum))
    return rows


def collect_reference(batches):
    model = DisplacementMFG(cfg)
    test = model.sample(cfg.N_test, cfg.test_seed)
    G = terminal_reference(model, test)
    U = np.full((len(times), *G.shape), np.nan)
    U[-1] = G
    surfaces = np.full((3, 129, 129), np.nan)
    diagnostics = []
    for rows in batches:
        for k, i, values, surface, residual, mass_error, minimum in rows:
            U[k, i] = values
            if surface is not None:
                surfaces[i - cfg.N_test] = surface
            diagnostics.append((k, i, residual, mass_error, minimum))
    if (
        len(diagnostics) != (len(times) - 1) * len(G)
        or not np.isfinite(U).all()
        or not np.isfinite(surfaces).all()
    ):
        raise RuntimeError("Incomplete reference computation")
    return dict(values=U, times=times, diagnostics=np.array(sorted(diagnostics)), surfaces=surfaces)


def solve_reference():
    N = cfg.N_test + 3
    with parallel_config(backend="loky", inner_max_num_threads=1), threadpool_limits(limits=1):
        batches = Parallel(n_jobs=cfg.workers, verbose=5)(
            delayed(reference_at_time)(k, range(i, min(i + 1, N)))
            for k in range(len(times) - 1)
            for i in range(0, N, 1)
        )
        return collect_reference(batches)


# %% Errors over the independent test measures
def compute_errors(U_dagger, U_ref):
    U = U_dagger[:, : cfg.N_test]
    reference = U_ref[:, : cfg.N_test]
    difference = U - reference
    E_rel = np.linalg.norm(difference) / np.linalg.norm(reference)
    E_max = np.max(np.abs(difference))
    return float(E_rel), float(E_max)


def save_results(gp, reference):
    E_rel, E_max = compute_errors(gp["values"], reference["values"])
    print("Relative L2 error:", E_rel)
    print("Maximum absolute error:", E_max)
    report = dict(independent=dict(relative_percent=100 * E_rel, maximum_absolute=E_max))
    (output / "errors.json").write_text(json.dumps(report, indent=2))
    return E_rel, E_max


# %% Figure 3
def plot_results(prediction, truth):
    model = DisplacementMFG(cfg)
    gp_surface, reference_surface = prediction["surfaces"], truth["surfaces"]
    line = np.linspace(-2, 2, 129)
    X, Y = np.meshgrid(line, line, indexing="ij")
    rho = model.prescribed_densities(np.stack((X, Y), axis=-1))
    fig = plt.figure(figsize=(12, 11), layout="constrained")
    vmax = gp_surface.max()
    for j, label in enumerate(("Central peak", "Two peaks", "Ring")):
        for col, field in enumerate((rho[j], gp_surface[j])):
            ax = fig.add_subplot(3, 3, 3 * j + col + 1, projection="3d")
            ax.plot_surface(
                X,
                Y,
                field,
                cmap="viridis",
                vmin=0,
                vmax=vmax if col else field.max(),
                rcount=129,
                ccount=129,
                rasterized=True,
            )
            ax.view_init(30, -58)
            ax.set(
                xlabel="x1" if col else "y1",
                ylabel="x2" if col else "y2",
                title="GP value" if col else label,
            )
            if col:
                ax.set_zlim(0, vmax)
        ax = fig.add_subplot(3, 3, 3 * j + 3)
        half = (line[1] - line[0]) / 2
        im = ax.imshow(
            abs(gp_surface[j] - reference_surface[j]).T,
            origin="lower",
            interpolation="nearest",
            extent=(-2 - half, 2 + half, -2 - half, 2 + half),
            vmin=0,
        )
        ax.set(xlabel="x1", ylabel="x2", xlim=(-2, 2), ylim=(-2, 2), title="Absolute difference")
        fig.colorbar(im, ax=ax)
    fig.savefig(output / "figure3.pdf")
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
