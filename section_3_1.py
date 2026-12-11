"""Section 3.1. A linear-quadratic HJB equation on probability measures."""

# %% Parameters

from copy import copy
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax import vmap
from jax.scipy.linalg import cho_solve
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

jax.config.update("jax_enable_x64", True)

cfg = SimpleNamespace(
    # Linear-quadratic control problem
    T=1.0,                   # Terminal time.
    nu=0.1,                  # Diffusion coefficient.

    # GP approximation
    Nm=(32, 64, 128, 256, 512),  # Sizes of the nested collocation sets.
    ell_m=1.0,               # Kernel length in the two feature coordinates.
    nugget=1.0e-10,          # Diagonal regularization of the covariance matrix.
    seed=20261028,           # Random seed for the Gaussian collocation measures.

    # Backward integration of the collocation ODEs
    rtol=1.0e-9,             # Relative tolerance for DOP853.
    atol=1.0e-11,            # Absolute tolerance for DOP853.

    # Comparison with the exact solution
    N_test=1024,             # Independent measures in each test family.
    test_seed=20261029,      # Gaussian test measures.
    uniform_seeds=(20261030, 20261035),  # Uniform tests inside and outside the training range.
    N_times=8,               # Comparison times, including zero but excluding T.
    N_plot=80,               # Cell centers per coordinate in the figure.
)
output = Path("outputs/section31")


# %% Probability measures and the exact solution
def sample_measure_coeffs(N, seed, uniform=False, sigma_min=0.0):
    """Sample the mean and standard deviation of each probability measure.

    Parameters
    ----------
    N : int
        Number of measures.
    seed : int
        Random seed.
    uniform : bool, optional
        Use the draw order of the uniform tests instead of the Gaussian tests.
    sigma_min : float, optional
        Lower endpoint of the interval for the standard deviation.

    Returns
    -------
    coeffs : jax.Array, shape (N, N_coeff)
        Each row contains (mu, sigma), sampled independently and uniformly
        from [-1, 1] and [sigma_min, sigma_min + 1], respectively.
    """
    # Keep the original draw order in each experiment to reproduce the tables.
    rng = np.random.default_rng(seed)
    if uniform:
        mu = rng.uniform(-1, 1, N)
        sigma = rng.uniform(sigma_min, sigma_min + 1, N)
    else:
        p = rng.random((N, 2))
        mu, sigma = 2 * p[:, 0] - 1, sigma_min + p[:, 1]
    return jnp.column_stack((mu, sigma))


def encode(measures):
    """Compute the feature vector of each measure.

    Parameters
    ----------
    measures : array_like, shape (..., N_coeff)
        Mean and standard deviation (mu, sigma) of each measure.

    Returns
    -------
    z : jax.Array, shape (..., M)
        The two features are the integrals of y and y^2 against the measure.
    """
    mu, sigma = jnp.moveaxis(jnp.asarray(measures), -1, 0)
    return jnp.stack((mu, mu**2 + sigma**2), axis=-1)


def exact_value(t, measures):
    """Evaluate the exact HJB solution for comparison with the GP.

    Parameters
    ----------
    t : float
        Time of evaluation.
    measures : array_like, shape (..., N_coeff)
        Mean and standard deviation of each query measure.

    Returns
    -------
    values : jax.Array, shape (...)
        Exact value at time t for each measure.
    """
    mu, sigma = jnp.moveaxis(jnp.asarray(measures), -1, 0)
    tau = cfg.T - t
    return (0.5 * jnp.tanh(tau) * sigma**2
            + jnp.tanh(jnp.sqrt(2.) * tau) * mu**2 / jnp.sqrt(2.)
            + cfg.nu * jnp.log(jnp.cosh(tau)))


# %% GP approximation at a fixed time
class Vt:
    """Represent the GP approximation of the value function at a fixed time.

    Parameters
    ----------
    measures : array_like, shape (Nm, N_coeff)
        One row (mu, sigma) per collocation measure.
    cfg : SimpleNamespace
        Measure kernel length and diagonal regularization.
    """

    def __init__(self, measures, cfg):
        self.z = encode(measures)  # (Nm, M), M = 2
        self.ell_m = cfg.ell_m
        K_m = self.km(self.z, self.z)
        self.L = jnp.linalg.cholesky(K_m + cfg.nugget * jnp.eye(len(self.z)))

        # dK[i,j,l] = partial_l k_m(z_i,z_j) in the first argument.
        # For each l, precompute D_l = dK[:,:,l] @ (K_m + nugget I)^(-1).
        # Solve on the transpose since the inverse acts on the right.
        difference = self.z[None, :, :] - self.z[:, None, :]  # (Nm, Nm, M)
        dK = K_m[..., None] * difference / self.ell_m**2
        self.dK_weights = vmap(lambda A: self.compute_coefficients(A.T).T,
                               in_axes=2)(dK)  # (M, Nm, Nm)
        self.Y = None
        self.alpha = None

    def km(self, z, z_prime):
        """Evaluate the measure kernel on all pairs of feature vectors.

        Parameters
        ----------
        z, z_prime : array_like, shapes (N, M) and (P, M)
            First and second sets of feature vectors.

        Returns
        -------
        K_m : jax.Array, shape (N, P)
            Gaussian covariance between each pair of measures.
        """
        difference = (z[:, None, :] - z_prime[None, :, :]) / self.ell_m
        return jnp.exp(-0.5 * jnp.sum(difference**2, axis=-1))

    def compute_coefficients(self, Y):
        """Solve the regularized GP system using the cached Cholesky factor.

        Parameters
        ----------
        Y : array_like, shape (Nm,) or (Nm, P)
            One or more right-hand sides, with one row per collocation measure.

        Returns
        -------
        alpha : jax.Array, same shape as Y
            Kernel coefficients satisfying (K_m + nugget I) @ alpha = Y.
        """
        return cho_solve((self.L, True), Y)

    def update(self, Y):
        """Construct the GP posterior mean at one time.

        Parameters
        ----------
        Y : array_like, shape (Nm,)
            Current values at the collocation measures.

        Returns
        -------
        Vt
            A new approximation sharing the fixed matrices.
        """
        v = copy(self)
        v.Y = Y
        v.alpha = self.compute_coefficients(Y)
        return v

    def evaluate(self, m):
        """Evaluate the posterior mean at one or more measures.

        Parameters
        ----------
        m : array_like, shape (..., N_coeff)
            Mean and standard deviation of each query measure.

        Returns
        -------
        values : jax.Array, shape (...)
            One value per measure, or a scalar for a single measure.
        """
        z = encode(m)
        values = self.km(z.reshape(-1, self.z.shape[1]), self.z) @ self.alpha
        return values.reshape(z.shape[:-1])

    def Dz(self):
        """Differentiate the posterior mean in both feature coordinates.

        Returns
        -------
        p, q : jax.Array, each of shape (Nm,)
            Partial derivatives of gamma_t in its first and second coordinates
            at the collocation measures.
        """
        p, q = self.dK_weights @ self.Y
        return p, q


# %% The control problem and the HJB equation
class LinearQuadraticMFC:
    """Define the running cost and the HJB equation on probability measures.

    Parameters
    ----------
    cfg : SimpleNamespace
        Diffusion coefficient nu.
    """

    def __init__(self, cfg):
        self.nu = cfg.nu

    def F(self, z):
        """Integrate the running cost excluding the control cost.

        Parameters
        ----------
        z : array_like, shape (Nm, M)
            First and second moments, one row per collocation measure.

        Returns
        -------
        F : jax.Array, shape (Nm,)
            Half the sum of the second moment and the squared mean.
        """
        return 0.5 * (z[:, 1] + z[:, 0]**2)

    def rhs(self, v, F):
        """Evaluate the HJB equation at the collocation measures.

        Parameters
        ----------
        v : Vt
            GP posterior mean reconstructed from the current solution values.
        F : array_like, shape (Nm,)
            Running costs at the collocation measures.

        Returns
        -------
        dY : jax.Array, shape (Nm,)
            Time derivative of the value at each collocation measure.
        """
        # D_m V(t,m,y) = p + 2 y q, so partial_y D_m V = 2 q.
        # Integrating (p + 2 y q)^2 / 2 uses only the two moments in z.
        p, q = v.Dz()
        kinetic = 0.5 * p**2 + 2 * p * q * v.z[:, 0] + 2 * q**2 * v.z[:, 1]
        return kinetic - 2 * self.nu * q - F


# %% GP solution at the comparison times
def solve_hjb(gp, times):
    """Integrate the collocation values backward from zero terminal data.

    Parameters
    ----------
    gp : Vt
        GP on the collocation measures.
    times : array_like, shape (N_times,)
        Comparison times in increasing order.

    Returns
    -------
    Y : jax.Array, shape (N_times, Nm)
        Row k contains the collocation values at times[k].
    """
    mfc = LinearQuadraticMFC(cfg)
    F = mfc.F(gp.z)
    Y_T = np.zeros(len(gp.z))

    @jax.jit
    def rhs(t, Y):
        return mfc.rhs(gp.update(Y), F)

    sol = solve_ivp(rhs, (cfg.T, 0.0), Y_T, method="DOP853",
                    t_eval=times[::-1], rtol=cfg.rtol, atol=cfg.atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return jnp.asarray(sol.y.T[::-1])


# %% Errors over the independent test measures
def compute_errors(V_dagger, V_ref):
    """Compare the GP and exact values at all comparison times and measures.

    Parameters
    ----------
    V_dagger, V_ref : array_like, shape (N_times, N_test)
        GP and exact values on the same test set.

    Returns
    -------
    E_rel, E_max : float
        Relative L2 error as a ratio and maximum absolute error.
    """
    difference = V_dagger - V_ref
    E_rel = jnp.linalg.norm(difference) / jnp.linalg.norm(V_ref)
    E_max = jnp.max(jnp.abs(difference))
    return float(E_rel), float(E_max)


def errors_on_measures(gp, Y, times, test):
    """Evaluate both solutions on one test set and compare them.

    Parameters
    ----------
    gp : Vt
        GP on the collocation measures.
    Y : array_like, shape (N_times, Nm)
        Collocation values at the comparison times.
    times : array_like, shape (N_times,)
        Comparison times.
    test : array_like, shape (N_test, N_coeff)
        Mean and standard deviation of each test measure.

    Returns
    -------
    E_rel, E_max : float
        Relative L2 error and maximum absolute error.
    """
    prediction = vmap(lambda values: gp.update(values).evaluate(test))(Y)
    exact = vmap(exact_value, in_axes=(0, None))(times, test)
    return compute_errors(prediction, exact)


# %% Tables 1 and 2
def compute_tables():
    """Compare nested collocation sets and test the largest GP on uniform measures.

    Returns
    -------
    gaussian : list
        Rows (Nm, E_rel, E_max) of Table 1.
    families : list
        Rows (distribution, standard deviation interval, E_rel) of Table 2.
    v : Vt
        Posterior mean at time zero for the largest collocation set.
    """
    times = np.linspace(0, cfg.T, cfg.N_times, endpoint=False)
    test = sample_measure_coeffs(cfg.N_test, cfg.test_seed)
    gaussian = []
    for Nm in sorted(cfg.Nm):
        gp = Vt(sample_measure_coeffs(Nm, cfg.seed), cfg)
        Y = solve_hjb(gp, times)
        gaussian.append((Nm, *errors_on_measures(gp, Y, times, test)))

    # Table 2 and Figure 1 use the same solution as the last row of Table 1.
    families = [("Gaussian", "[0,1]", gaussian[-1][1])]
    for lower, seed in enumerate(cfg.uniform_seeds):
        test = sample_measure_coeffs(cfg.N_test, seed, uniform=True, sigma_min=lower)
        E_rel, _ = errors_on_measures(gp, Y, times, test)
        families.append(("Uniform", f"[{lower},{lower + 1}]", E_rel))
    return gaussian, families, gp.update(Y[0])


def save_results(gaussian, families, peak):
    """Print both tables and write errors.json in the output directory.

    Parameters
    ----------
    gaussian, families : list
        Rows of Tables 1 and 2 returned by compute_tables.
    peak : float
        Maximum absolute error on the plotting grid at time zero.
    """
    report = dict(gaussian=gaussian, families=families, figure_max=peak)
    (output / "errors.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


# %% Figure 1
def plot_results(v):
    """Plot the exact and GP values and their absolute difference at time zero.

    Parameters
    ----------
    v : Vt
        Posterior mean at time zero.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Values on the grid of means and standard deviations.
    peak : float
        Maximum absolute error on this grid.
    """
    points = (np.arange(cfg.N_plot) + 0.5) / cfg.N_plot
    mu, sigma = np.meshgrid(2 * points - 1, points)
    measures = jnp.stack((mu, sigma), axis=-1)
    exact = np.asarray(exact_value(0., measures))
    prediction = np.asarray(v.evaluate(measures))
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
    gaussian, families, v = compute_tables()
    fig, peak = plot_results(v)
    fig.savefig(output / "figure1.pdf")
    save_results(gaussian, families, peak)
