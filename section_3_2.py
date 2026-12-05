"""Section 3.2. An MFG with common noise on the circle."""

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
from scipy.linalg import cholesky, solve_triangular
from scipy.interpolate import CubicSpline
from scipy.signal import resample
from scipy.special import ive

cfg = SimpleNamespace(
    T=1.0,
    nu=0.05,
    beta=0.05,
    a=0.1,
    lam=2.0,
    # GP collocation. Nx counts points per spatial coordinate.
    Nm=2048,
    Nx=25,
    ell_x=1,
    ell_m=1,
    nugget=1.0e-8,
    N_quad=128,
    seed=95117,
    rtol=1.0e-8,
    atol=1.0e-10,
    # Test measures and comparison times, including 0 and T.
    N_test=1024,
    test_seed=202609203,
    N_times=40,
    # Finite differences. Each comparison interval contains this many time steps.
    Nx_FD=1024,
    steps_per_interval=27,
    tol=8.0e-9,
    workers=int(os.environ.get("MFG_WORKERS", "1")),
    threads=int(os.environ.get("MFG_THREADS", "4")),
)
if min(cfg.workers, cfg.threads) < 1:
    raise ValueError("Worker and thread counts must be positive.")
times = np.linspace(0, cfg.T, cfg.N_times)
output = Path("outputs/section32")


# %% Covariance kernel
def periodic_kernel(x, y, length):
    phase = 2 * np.pi * (np.asarray(x)[:, None] - np.asarray(y)[None, :])
    value = np.exp((np.cos(phase) - 1) / length**2)
    grad = -2 * np.pi * np.sin(phase) / length**2 * value
    lap = (
        (2 * np.pi * np.sin(phase) / length**2) ** 2 - (2 * np.pi) ** 2 * np.cos(phase) / length**2
    ) * value
    return value, grad, lap


def periodic_eigenvalues(nx, length):
    """Positive Fourier eigenvalues, including aliases (no kernel truncation).

    The absolutely convergent Bessel sum is evaluated well past float64
    significance, avoiding cancellation in an FFT of tiny eigenvalues.
    """
    a = 1 / length**2
    aliases = max(2, int(np.ceil((a + 20 * np.sqrt(a + 1) + 64) / nx)))
    modes = np.arange(nx // 2 + 1)[:, None] + nx * np.arange(-aliases, aliases + 1)[None]
    return nx * np.sum(ive(np.abs(modes), a), axis=1)


class ProductCholesky:
    """Exact product-kernel solve with a global additive nugget."""

    def __init__(self, km, nx, spatial_length, nugget):
        if nugget <= 0 or spatial_length <= 0:
            raise ValueError("Positive nugget and length required")
        self.nmu, self.nx, self.nugget = len(km), nx, nugget
        self.eigenvalues = np.ones(1) if nx == 1 else periodic_eigenvalues(nx, spatial_length)
        factors = []
        for lam in self.eigenvalues:
            matrix = lam * np.asarray(km)
            matrix.flat[:: self.nmu + 1] += nugget
            factors.append(cholesky(matrix, lower=True, check_finite=True))
        self.factors = np.asarray(np.stack(factors))

    def solve(self, values):
        transformed = np.fft.rfft(values.reshape(self.nmu, self.nx), axis=1).T
        # Each Fourier mode requires one real Cholesky solve with two right-hand sides.
        weights = []
        for L, y in zip(self.factors, transformed):
            rhs = np.column_stack((y.real, y.imag))
            a = solve_triangular(L, rhs, lower=True, check_finite=False)
            b = solve_triangular(L.T, a, check_finite=False)
            weights.append(b[:, 0] + 1j * b[:, 1])
        return np.fft.irfft(np.stack(weights).T, n=self.nx, axis=1)


# %% The game, sampling and feature functions
class CommonNoiseMFG:
    def __init__(self, cfg):
        self.nu, self.beta = cfg.nu, cfg.beta
        self.a, self.lam = cfg.a, cfg.lam
        self.ell_x, self.ell_m = cfg.ell_x, cfg.ell_m
        self.y = np.arange(cfg.N_quad) / cfg.N_quad

    def J(self, r):
        return np.exp(np.cos(2 * np.pi * r) - 1)

    def F(self, x, rho):
        # Each row of rho is a density evaluated on the quadrature grid.
        y = self.y
        mass = rho / len(y)
        log_Jm = np.log(mass @ self.J(y[:, None] - y[None, :]))
        congestion = log_Jm @ self.J(x[:, None] - y[None, :]).T / len(y)
        interaction = mass @ (1 - np.cos(2 * np.pi * (x[:, None] - y[None, :]))).T
        return self.lam * congestion + self.a * interaction

    def G(self, x, rho):
        return (rho / len(self.y)) @ self.J(x[:, None] - self.y[None, :]).T

    def sample(self, N, seed):
        p = np.random.default_rng(seed).uniform(size=(N, 5))
        return dict(
            centers=p[:, :2].T,
            concentrations=(1 + 2 * p[:, 2:4]).T,
            weights=np.stack([0.2 + 0.6 * p[:, 4], 0.8 - 0.6 * p[:, 4]]),
        )

    def density(self, measures, y):
        return sum(
            w[:, None]
            * np.exp(k[:, None] * (np.cos(2 * np.pi * (y[None, :] - c[:, None])) - 1))
            / i0e(k)[:, None]
            for c, k, w in zip(measures["centers"], measures["concentrations"], measures["weights"])
        )

    def features(self, y):
        omega = 2 * np.pi * np.arange(1, 5)
        phase = 2 * np.pi * y[:, None] * np.arange(1, 5)
        psi = np.stack((np.cos(phase), np.sin(phase)), -1).reshape(len(y), -1)
        dpsi = np.stack((-omega * np.sin(phase), omega * np.cos(phase)), -1).reshape(len(y), -1)
        return psi, dpsi

    def encode(self, measures):
        psi, _ = self.features(self.y)
        return self.density(measures, self.y) @ psi / len(self.y)

    def Km(self, z, z_prime):
        diff = z[:, None, :] - z_prime[None, :, :]
        return np.exp(-0.5 * np.sum(diff * diff, axis=-1) / self.ell_m**2)

    def dKm(self, direction):
        # Row i differentiates k_m(z_i,z_j) in its first argument along direction[i].
        return (
            self.K_m
            * (direction @ self.z.T - np.sum(direction * self.z, axis=1)[:, None])
            / self.ell_m**2
        )

    def build_matrices(self, measures, x, nugget):
        self.x = x
        self.rho = self.density(measures, self.y)
        self.mass = self.rho / len(self.y)
        self.z = self.encode(measures)
        self.K_m = self.Km(self.z, self.z)
        self.K_x, self.dK_x, self.ddK_x = periodic_kernel(x, x, self.ell_x)
        _, self.dK_quad, _ = periodic_kernel(self.y, x, self.ell_x)
        self.Gram = ProductCholesky(self.K_m, len(x), self.ell_x, nugget)
        self.F_values = self.F(x, self.rho)

        # v[i,l] = integral psi_l'(y) m_i(dy). Common noise differentiates
        # the measure kernel once and twice along v, keeping v fixed.
        _, self.dpsi = self.features(self.y)
        self.int_ddpsi = -self.z * np.repeat((2 * np.pi * np.arange(1, 5)) ** 2, 2)
        v = self.mass @ self.dpsi
        projection = (v @ self.z.T - np.sum(v * self.z, axis=1)[:, None]) / self.ell_m**2
        self.DvK = self.K_m * projection
        self.DvvK = self.K_m * (projection**2 - np.sum(v * v, axis=1)[:, None] / self.ell_m**2)

    def terminal_values(self):
        return self.G(self.x, self.rho).ravel()

    def compute_U_dagger_coeffs(self, Y):
        """Row i of the coefficient matrix corresponds to m_i, column j to x_j."""
        return self.Gram.solve(Y)

    def U_dagger(self, z_query, x_query, weights):
        K_x, _, _ = periodic_kernel(x_query, self.x, self.ell_x)
        return (self.Km(z_query, self.z) @ weights) @ K_x.T

    def dU_dagger_dx(self, B):
        return B @ self.dK_x.T

    def d2U_dagger_dx2(self, B):
        return B @ self.ddK_x.T

    def first_measure_terms(self, B, weights):
        # Integrate psi_l' U_x - (nu+beta) psi_l'' against each original m_i.
        U_x_quad = B @ self.dK_quad.T
        transport = np.einsum("iq,ql,iq->il", self.mass, self.dpsi, U_x_quad)
        direction = transport - (self.nu + self.beta) * self.int_ddpsi
        return (self.dKm(direction) @ weights) @ self.K_x.T

    def common_noise_measure_term(self, weights):
        return (self.beta * (self.DvvK @ weights)) @ self.K_x.T

    def common_noise_mixed_term(self, weights):
        return (2 * self.beta * (self.DvK @ weights)) @ self.dK_x.T

    def rhs(self, t, Y):
        weights = self.compute_U_dagger_coeffs(Y)
        B = self.K_m @ weights
        U_x = self.dU_dagger_dx(B)
        U_xx = self.d2U_dagger_dx2(B)
        dY = 0.5 * U_x**2
        dY += -(self.nu + self.beta) * U_xx + self.first_measure_terms(B, weights) - self.F_values
        dY -= self.common_noise_measure_term(weights)
        dY -= self.common_noise_mixed_term(weights)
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
    """One periodic mesh for the deterministic, translated HJB-FP system."""

    dim = 1

    def __init__(self, model, measures, n, steps, remaining):
        self.model, self.measures = model, measures
        self.n = self.size = n
        self.steps, self.dt, self.h = steps, remaining / steps, 1 / n
        self.line = np.arange(n) / n
        self.nb = ((np.arange(n)[:, None, None] + np.array([-2, -1, 1, 2])) % n).astype(np.int32)
        self.mult = fft.rfft(np.exp(np.cos(2 * np.pi * self.line) - 1)) / n
        self.co, self.si = np.cos(2 * np.pi * self.line), np.sin(2 * np.pi * self.line)
        eig = 4 * np.sin(np.pi * np.arange(n // 2 + 1) / n) ** 2 / self.h**2
        self.inv = 1 / (1 + 0.5 * self.dt * self.model.nu * eig)

    def initial(self, i):
        p = self.measures
        return sum(
            w[i] * np.exp(k[i] * (np.cos(2 * np.pi * (self.line - c[i])) - 1)) / i0e(k[i])
            for c, k, w in zip(p["centers"], p["concentrations"], p["weights"])
        )

    def smooth(self, m):
        return fft.irfft(fft.rfft(m) * self.mult, n=self.n)

    def costs(self, m, direction=None):
        n = self.n
        v = m if direction is None else direction
        rho = self.smooth(m)
        if np.min(rho) <= 0:
            raise ValueError("Convolution is nonpositive")
        g = self.smooth(v[-1])
        core = np.log(rho) if direction is None else self.smooth(v) / rho
        pair = (
            v.mean(-1)[:, None]
            - (v @ self.co)[:, None] * self.co / n
            - (v @ self.si)[:, None] * self.si / n
        )
        return self.model.lam * self.smooth(core) + self.model.a * pair, g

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
        HJB, FP = spatial_HJB_FP(u, m, v, rho, self.nb, self.h, -1, linear, self.model.nu)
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
        s = fft.rfft(q)
        a, b = s.reshape(2, self.steps + 1, -1)
        heat_sweep(a, b, self.inv)
        return fft.irfft(s, n=self.n).ravel()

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
                minimum = m.min() * 1
                if mass_error > 2e-8 or minimum < 0:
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


# The coarse-grid solves below supply only an initial guess. The final Newton solve uses the original fine-grid equations and the same residual tolerance.


class ContinuationMFG(FiniteDifferenceMFG):
    def solve_mfg(self, i):
        horizon = self.steps * self.dt
        coarse = FiniteDifferenceMFG(
            self.model, self.measures, 64, max(8, self.steps // 16), horizon
        )
        initial = coarse.initial(i)
        F, G = coarse.costs(np.ones((1, coarse.n)))
        remaining = np.linspace(horizon, 0, coarse.steps + 1)[:, None]
        state = np.stack((G + remaining * F, np.ones((coarse.steps + 1, coarse.n))))
        level, increment = 0.0, 1.0
        while level < 1:
            target = min(1.0, level + increment)
            try:
                state, *_ = coarse.solve_mfg(
                    i, 1 + target * (initial - 1), guess=state, trajectory=True, max_steps=35
                )
            except ValueError:
                increment *= 0.5
                if increment < 1 / 256:
                    raise
                continue
            level, increment = target, min(1.0, increment * 1.5)
        for grid in [
            FiniteDifferenceMFG(self.model, self.measures, 256, max(16, self.steps // 4), horizon),
            self,
        ]:
            # No archived reference or GP values enter the Newton initial guess.
            guess = resample(state, grid.n, axis=2)
            guess = CubicSpline(np.linspace(0, 1, state.shape[1]), guess, axis=1)(
                np.linspace(0, 1, grid.steps + 1)
            )
            guess[1, 0] = grid.initial(i)
            _, guess[0, -1] = grid.costs(guess[1, -1:])
            out = FiniteDifferenceMFG.solve_mfg(
                grid, i, guess=guess, trajectory=grid is not self, max_steps=60
            )
            state = out[0]
        return out


# %% GP solution at the comparison points
def solve_master_equation():
    mfg = CommonNoiseMFG(cfg)
    measures = mfg.sample(cfg.Nm, cfg.seed)
    x = np.arange(cfg.Nx) / cfg.Nx
    test = mfg.sample(cfg.N_test, cfg.test_seed)
    z_test = mfg.encode(test)
    x_test = np.arange(64) / 64

    with threadpool_limits(limits=cfg.threads, user_api="blas"):
        mfg.build_matrices(measures, x, cfg.nugget)
        Y_T = mfg.terminal_values()
        with threadpool_limits(limits=cfg.threads, user_api="blas"):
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
        return dict(values=np.stack(U), times=times, x=x_test)


# %% Reference values


def terminal_reference(model, test):
    mesh = FiniteDifferenceMFG(model, test, cfg.Nx_FD, 1, cfg.T)
    return mesh.smooth(model.density(test, mesh.line))[:, :: cfg.Nx_FD // 64]


def reference_at_time(k, indices):
    model = CommonNoiseMFG(cfg)
    test = model.sample(cfg.N_test, cfg.test_seed)
    steps = cfg.steps_per_interval * (len(times) - 1 - k)
    args = (model, test, cfg.Nx_FD, steps, cfg.T - times[k])
    fd = FiniteDifferenceMFG(*args)
    rows = []
    for i in indices:
        try:
            u, history, mass_error, minimum = fd.solve_mfg(i)
        except ValueError:
            # Continuation only supplies an initial guess for the same fine-grid system.
            u, history, mass_error, minimum = ContinuationMFG(*args).solve_mfg(i)
        values, surface = u[:: cfg.Nx_FD // 64], None
        rows.append((k, i, values, surface, history[-1], mass_error, minimum))
    return rows


def collect_reference(batches):
    model = CommonNoiseMFG(cfg)
    test = model.sample(cfg.N_test, cfg.test_seed)
    G = terminal_reference(model, test)
    U = np.full((len(times), *G.shape), np.nan)
    U[-1] = G

    diagnostics = []
    for rows in batches:
        for k, i, values, surface, residual, mass_error, minimum in rows:
            U[k, i] = values

            diagnostics.append((k, i, residual, mass_error, minimum))
    if len(diagnostics) != (len(times) - 1) * len(G) or not np.isfinite(U).all():
        raise RuntimeError("Incomplete reference computation")
    return dict(values=U, times=times, diagnostics=np.array(sorted(diagnostics)))


def solve_reference():
    N = cfg.N_test
    with parallel_config(backend="loky", inner_max_num_threads=1), threadpool_limits(limits=1):
        batches = Parallel(n_jobs=cfg.workers, verbose=5)(
            delayed(reference_at_time)(k, range(i, min(i + 4, N)))
            for k in range(len(times) - 1)
            for i in range(0, N, 4)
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


# %% Figure 2
def plot_results(prediction, truth):
    model = CommonNoiseMFG(cfg)
    gp, reference = prediction["values"], truth["values"]
    x = prediction["x"]
    T, K = cfg.T, len(times) - 1
    line = np.linspace(0, 1, 301)
    rho = model.density(model.sample(cfg.N_test, cfg.test_seed), line)[:3]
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
            extent=(-0.5 / 64, 1 + 0.5 / 64, -0.5 / K, T + 0.5 / K),
        )
        ax.set(xlabel="x", ylabel="t", xlim=(0, 1), ylim=(0, T), title="Absolute difference")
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
