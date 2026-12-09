"""Section 3.1. A linear-quadratic HJB equation on probability measures."""

# %% Parameters
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

jax.config.update("jax_enable_x64", True)

cfg = SimpleNamespace(
    T=1.0,                   # Terminal time.
    nu=0.1,                  # Diffusion coefficient.
    Nm=(32, 64, 128, 256, 512),  # Sizes of the nested collocation sets.
    ell_m=1.0,               # Kernel length in the two feature coordinates.
    nugget=1.0e-10,          # Diagonal regularization of the covariance matrix.
    seed=20261028,           # Gaussian collocation measures.
    rtol=1.0e-9,             # Relative tolerance for DOP853.
    atol=1.0e-11,            # Absolute tolerance for DOP853.
    N_test=1024,             # Independent measures in each test family.
    test_seed=20261029,      # Gaussian test measures.
    uniform_seeds=(20261030, 20261035),  # Uniform tests inside and outside the training range.
    N_times=8,               # Comparison times, including zero but excluding T.
    N_plot=80,               # Cell centers per coordinate in the figure.
)
output = Path("outputs/section31")


# %% Probability measures and the exact solution
def sample_measure_coeffs(N, seed, uniform=False, sigma_min=0.0):
    """Return N rows (mean, standard deviation), shape (N, 2).

    Means are uniform on [-1, 1] and standard deviations on
    [sigma_min, sigma_min + 1]. Keep the original NumPy draw order for
    the Gaussian and uniform test families so the paper samples agree.
    """
    rng = np.random.default_rng(seed)
    if uniform:
        mu = rng.uniform(-1, 1, N)
        sigma = rng.uniform(sigma_min, sigma_min + 1, N)
    else:
        p = rng.random((N, 2))
        mu, sigma = 2 * p[:, 0] - 1, sigma_min + p[:, 1]
    return jnp.column_stack((mu, sigma))


def encode(measures):
    """Map (..., 2) rows (mu, sigma) to the integrals of y and y^2.

    For either family the feature vector is (mu, mu^2 + sigma^2).
    The output has the same shape as the input.
    """
    mu, sigma = jnp.moveaxis(jnp.asarray(measures), -1, 0)
    return jnp.stack((mu, mu**2 + sigma**2), axis=-1)


def exact_value(t, measures):
    """Evaluate the exact solution at one time t for measures of shape (..., 2).

    The last axis holds (mu, sigma). The result has shape (...,).
    This function is used only to measure the approximation error.
    """
    mu, sigma = jnp.moveaxis(jnp.asarray(measures), -1, 0)
    tau = cfg.T - t
    return (0.5 * jnp.tanh(tau) * sigma**2
            + jnp.tanh(jnp.sqrt(2.) * tau) * mu**2 / jnp.sqrt(2.)
            + cfg.nu * jnp.log(jnp.cosh(tau)))


# %% GP approximation on the space of measures
class Vt:
    """Reconstruct V at a fixed time from its values on Nm collocation measures."""

    def __init__(self, measures, cfg):
        """Set up the kernel and its derivatives for (Nm, 2) measure parameters."""
        self.z = encode(measures)
        self.ell_m = cfg.ell_m
        self.nu = cfg.nu
        self.T, self.rtol, self.atol = cfg.T, cfg.rtol, cfg.atol
        self.F = 0.5 * (self.z[:, 1] + self.z[:, 0]**2)  # (Nm,)
        K_m = self.km(self.z, self.z)
        self.L = jnp.linalg.cholesky(K_m + cfg.nugget * jnp.eye(len(self.z)))

        # D_l = (partial_l K_m) (K_m + nugget I)^(-1), shape (Nm, Nm).
        # At every ODE evaluation, D_l @ Y gives the feature derivative.
        difference = self.z[None, :, :] - self.z[:, None, :]
        dK = K_m[..., None] * difference / self.ell_m**2
        self.Dz = jax.vmap(lambda A: self.compute_coefficients(A.T).T,
                           in_axes=2)(dK)  # (2, Nm, Nm)

    def km(self, z, z_prime):
        """Return the Gaussian kernel matrix (N, P) for (N, 2) and (P, 2) features."""
        difference = (z[:, None, :] - z_prime[None, :, :]) / self.ell_m
        return jnp.exp(-0.5 * jnp.sum(difference**2, axis=-1))

    def compute_coefficients(self, Y):
        """Solve (K_m + nugget I) alpha = Y for one or more columns of length Nm."""
        return cho_solve((self.L, True), Y)

    def evaluate(self, Y, measures):
        """Return GP values of shape (...,) from Y (Nm,) and measures (..., 2)."""
        z = encode(measures)
        values = self.km(z.reshape(-1, 2), self.z) @ self.compute_coefficients(Y)
        return values.reshape(z.shape[:-1])

    def rhs(self, Y):
        r"""Return dY/dt, shape (Nm,), for the current collocation values Y.

        Write p = partial_1 gamma_t and q = partial_2 gamma_t.
        Then D_m V(y) = p + 2 y q and partial_y D_m V = 2 q.
        Integrating the square uses only the two columns of z.
        """
        p, q = self.Dz @ Y
        kinetic = 0.5 * p**2 + 2 * p * q * self.z[:, 0] + 2 * q**2 * self.z[:, 1]
        return kinetic - 2 * self.nu * q - self.F

    def solve(self, times):
        """Integrate backward from zero terminal data. Return (N_times, Nm) in time order."""
        rhs = jax.jit(self.rhs)
        sol = solve_ivp(lambda t, Y: rhs(Y), (self.T, 0.), np.zeros(len(self.z)),
                        method="DOP853", t_eval=times[::-1], rtol=self.rtol, atol=self.atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        return jnp.asarray(sol.y.T[::-1])


# %% Tables 1 and 2
def compute_errors(v, Y, times, test):
    """Compare the GP and exact solution over all times and test measures.

    Y has shape (N_times, Nm), times (N_times,), and test (N_test, 2).
    Return the relative L2 error (a ratio) and the maximum absolute error.
    """
    prediction = jax.vmap(v.evaluate, in_axes=(0, None))(Y, test)
    exact = jax.vmap(exact_value, in_axes=(0, None))(times, test)
    difference = prediction - exact
    return (float(jnp.linalg.norm(difference) / jnp.linalg.norm(exact)),
            float(jnp.max(jnp.abs(difference))))


def solve_hjb():
    """Compute both tables. Return their rows and the largest GP with its values at t=0."""
    times = np.linspace(0, cfg.T, cfg.N_times, endpoint=False)
    test = sample_measure_coeffs(cfg.N_test, cfg.test_seed)
    gaussian = []
    for Nm in cfg.Nm:
        v = Vt(sample_measure_coeffs(Nm, cfg.seed), cfg)
        Y = v.solve(times)
        gaussian.append((Nm, *compute_errors(v, Y, times, test)))

    families = [("Gaussian", "[0,1]", gaussian[-1][1])]
    for lower, seed in enumerate(cfg.uniform_seeds):
        test = sample_measure_coeffs(cfg.N_test, seed, uniform=True, sigma_min=lower)
        relative, _ = compute_errors(v, Y, times, test)
        families.append(("Uniform", f"[{lower},{lower+1}]", relative))
    return gaussian, families, v, Y[0]


# %% Figure 1
def plot_results(v, Y0):
    """Plot exact values, GP values and absolute errors at t=0. Return figure and peak error."""
    points = (np.arange(cfg.N_plot) + 0.5) / cfg.N_plot
    mu, sigma = np.meshgrid(2 * points - 1, points)
    measures = jnp.stack((mu, sigma), axis=-1)
    exact = np.asarray(exact_value(0., measures))
    prediction = np.asarray(v.evaluate(Y0, measures))
    error = np.abs(prediction - exact)
    fig = plt.figure(figsize=(13, 4), layout="constrained")
    for i, (values, title) in enumerate(((exact, r"Exact $V^*$"), (prediction, r"GP $V^\dagger$"))):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.plot_surface(mu, sigma, values, cmap="viridis", rstride=1, cstride=1, rasterized=True)
        ax.set(xlabel=r"$\mu$", ylabel=r"$\sigma$", title=title)
    ax = fig.add_subplot(1, 3, 3)
    image = ax.imshow(error, extent=(-1, 1, 0, 1), origin="lower", aspect="auto", vmin=0)
    ax.set(xlabel=r"$\mu$", ylabel=r"$\sigma$", title="Absolute error")
    fig.colorbar(image, ax=ax)
    return fig, float(error.max())


# %% Run the example
if __name__ == "__main__":
    output.mkdir(parents=True, exist_ok=True)
    gaussian, families, v, Y0 = solve_hjb()
    fig, peak = plot_results(v, Y0)
    fig.savefig(output / "figure1.pdf")
    report = dict(gaussian=gaussian, families=families, figure_max=peak)
    (output / "errors.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
