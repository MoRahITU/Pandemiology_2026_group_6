#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

#%%
figsize = (6,4)
fontsize = 12

tmax = 160
Nt = 160
t = np.linspace(0, tmax, Nt + 1)

def derivative(X, t):
    S, I, R = X

    return np.array([
        -beta * S * I / N,
        beta * S * I / N - gamma * I,
        gamma * I,
    ])

N = 20000.0
I0, R0 = 1.0, 0.0

S0 = N - I0 - R0

gamma = 0.2
beta = 0.4

X0 = S0, I0, R0
res = integrate.odeint(derivative, X0, t)
S, I, R = res.T

plt.figure(figsize=figsize)
plt.grid()
plt.title("SIR model without a core group")
plt.plot(t, S, color="orange", label="Susceptible")
plt.plot(t, I, color="red", label="Infected")
plt.plot(t, R, color="green", label="Recovered with immunity")
plt.xlabel("Time [days]", fontsize=fontsize)
plt.ylabel("Number of individuals", fontsize=fontsize)
plt.ylim(0, N)
plt.xlim(0, tmax)
plt.legend(fontsize=fontsize)
plt.savefig("figures/SIR.png")
plt.show()


Reff = (beta / gamma) * S / N

plt.figure(figsize=figsize)
plt.plot(t, Reff, label=r"$\mathcal{R}_{\mathrm{eff}}(t)$")
plt.axhline(1, color="black", linestyle="--", label="Threshold = 1")
plt.xlabel("Time [days]", fontsize=fontsize)
plt.ylabel("Effective reproduction number", fontsize=fontsize)
plt.grid()
plt.legend(fontsize=fontsize)

plt.show()

# %%
#model implementation from https://www.zoology.ubc.ca/let/pdfs/Diekmann2010.pdf
tmax = 160
Nt = 160
t = np.linspace(0, tmax, Nt + 1)

def derivative(X, t):
    S, Sc, I, Ic, R = X
    
    dotS = -(beta11*I+beta12*Ic)*S/N
    dotSc = -(beta21*I+beta22*Ic)*Sc/N
    dotI = (beta11*I+beta12*Ic)*S/N - gamma * I
    dotIc = (beta21*I+beta22*Ic)*Sc/N - gamma * Ic
    dotR = gamma * (I + Ic)

    return np.array([dotS, dotSc, dotI, dotIc, dotR])

N = 20000.0
p = 0.2
I0, I0c, R0 = 1.0, 0.0, 0.0

S0 = (1 - p) * N - I0
S0c = p * N - I0c
X0 = S0, S0c, I0, I0c, R0

gamma = 0.2
beta = 0.4

beta11 = beta*(p/(1-p))**2  # general infected -> general susceptible
beta12 = beta*1             # core infected    -> general susceptible
beta21 = beta*1             # general infected -> core susceptible
beta22 = beta*((1-p)/p)**2  # core infected    -> core susceptible


K = np.array([
    [(1 - p) * beta11, (1 - p) * beta12],
    [p * beta21,       p * beta22],
]) / gamma # Next-generation matrix for R0 calculation from https://www.zoology.ubc.ca/let/pdfs/Diekmann2010.pdf

R0_model = np.max(np.abs(np.linalg.eigvals(K)))
print("R0 =", R0_model)  # 2.0

res = integrate.odeint(derivative, X0, t)
S, Sc, I, Ic, R = res.T


plt.figure(figsize = figsize)
plt.grid()
plt.title("SIR model with a core group")
plt.plot(t, S + Sc, color="orange", label="Susceptible")
plt.plot(t, I + Ic, color="red", label="Infected")
plt.plot(t, R, color="green", label="Recovered with immunity")
plt.xlabel("Time [days]", fontsize = fontsize)
plt.ylabel("Number of individuals", fontsize = fontsize)
plt.ylim(0, N)
plt.xlim(0, tmax)
plt.legend(fontsize=fontsize)
plt.savefig('figures/SIR_core_group.png')
plt.show()

# %%
from scipy.stats import poisson, nbinom

mean = 2.0
x = np.arange(21)

distributions = [
    ("Poisson", poisson(mu=mean)),
    (r"Negative binomial: $k = 1$", nbinom(n=1, p=1 / (1 + mean))),
    (r"Negative binomial: $k = 0.1$", nbinom(n=0.1, p=0.1 / (0.1 + mean))),
   # ("Negative binomial: k = 0.01", nbinom(n=0.01, p=0.01 / (0.01 + mean))),
]

fig, ax = plt.subplots(figsize=figsize)

for name, distribution in distributions:
    ax.plot(x, distribution.pmf(x), marker="o", label=name)

ax.set_xlabel("Number of secondary infections, Z", fontsize=fontsize)
ax.set_ylabel("Probability P(Z = z)", fontsize=fontsize)
#ax.set_title(r"Offspring distributions with $\mu=2$")
ax.set_xticks(np.arange(0, 21, 2))
ax.set_ylim(bottom=0)
ax.grid(alpha=0.3)
ax.legend(fontsize=fontsize)
plt.savefig('figures/offspringdistributions.png')
plt.show()

fig, ax = plt.subplots(figsize=figsize )

ax.set_xlabel("Proportion of infected individuals", fontsize=fontsize)
ax.set_ylabel("Expected proportion of transmissions", fontsize=fontsize)

for name, distribution in distributions:
    mu = float(distribution.mean())

    z_max = int(distribution.ppf(1 - 1e-12))
    z = np.arange(z_max + 1)
    probabilities = distribution.pmf(z)

    # Population and transmission shares contributed by individuals with Z > z.
    population_share = distribution.sf(z)
    transmission_share = 1 - np.cumsum(z * probabilities) / mu

    # Reverse thresholds so the highest transmitters enter first.
    ranked_population = np.r_[0, population_share[::-1], 1]
    cumulative_transmissions = np.r_[
        0, np.clip(transmission_share[::-1], 0, 1), 1
    ]

    ax.plot(ranked_population, cumulative_transmissions, label=name)
ax.plot(x, x, color="grey", linestyle="-", linewidth=1, label="Homogeneous transmission")
ax.axhline(0.8, color="grey", linestyle="--", linewidth=1,
            label=r"$P_{80}$ threshold")
ax.set_xlabel("Proportion of infected individuals (Ranked)", fontsize=fontsize)
ax.set_ylabel("Cumulative proportion of transmissions", fontsize=fontsize)
ax.set_xticks(np.arange(0, 1.1, 0.1))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend(fontsize=fontsize)

plt.savefig('figures/cumulativeTransmissions.png')
plt.show()

def p80(distribution):
    mu = float(distribution.mean())

    z = 0
    cumulative_transmissions = 0.0
    while cumulative_transmissions < 0.2 * mu:
        z += 1
        cumulative_transmissions += z * distribution.pmf(z)

    transmissions_above = mu - cumulative_transmissions
    fraction_at_boundary = (0.8 * mu - transmissions_above) / z

    return float(distribution.sf(z) + fraction_at_boundary)


for name, distribution in distributions:
    proportion = p80(distribution)
    print(f"{name}: p80 = {proportion:.4f} ({100 * proportion:.2f}%)")



# %%
