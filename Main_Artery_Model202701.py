
# Check required Python packages
from xml.etree.ElementTree import PI

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import datetime
import os
import sys
import pandas as pd
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp
from ODE_La_Ls import ODE_La_Ls
from scipy.optimize import brentq, minimize_scalar

import subprocess
try:
    import openpyxl
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "openpyxl"
    ])
import openpyxl


# Set the working directory to wherever this Python file is located.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.getcwd())

data_dir = os.path.join(BASE_DIR, "Data202701")
plots_dir = os.path.join(BASE_DIR, "Plots202701")

os.makedirs(data_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)


# SMC voltage ------------------------------------

voltage_mode = "step"  # "constant" or "step"

V0 = -60.0 #mV
V1 = -30.0 #mV

V_step_start = 60 #266.0 #seconds
V_step_end = 360 #2066.0  #seconds

def smc_voltage(t):
    if voltage_mode == "constant":
        return V0

    if V_step_start <= t <= V_step_end:
        return V1

    return V0


# Simulation settings and CellML coupling ------------------------------------
from Functions.model_utils_artery import ArteryCellMLRunner

wss_mode = "feedback"  # "constant", "feedback", or "step"

# Prescribed WSS steps (used only when wss_mode == "step")
WSS_GROUP = "Both"  # "male", "female", or "Both"
WSS_DATA = {
    "male": [23.2, 31.2, 33.6, 37.0, 44.3],
    "female": [17.5, 20.6, 21.0, 23.8, 28.6],
    "Both": [17.5, 20.6, 21.0, 23.2, 23.8, 28.6, 31.2, 33.6, 37.0, 44.3],
}
BASELINE_WSS = 0.0
WSS_PRE_DURATION = 3600.0  # s
WSS_STEP_DURATION = 300.0  # s per level

if wss_mode == "step":
    if WSS_GROUP not in WSS_DATA:
        raise ValueError("WSS_GROUP must be 'male', 'female', or 'Both'")
    WSS_LEVELS = WSS_DATA[WSS_GROUP]

    def prescribed_wss(t):
        if t < WSS_PRE_DURATION:
            return BASELINE_WSS
        step_index = min(
            int((t - WSS_PRE_DURATION) // WSS_STEP_DURATION),
            len(WSS_LEVELS) - 1
        )
        return float(WSS_LEVELS[step_index])

tau_ref = 0             # dyn/cm²; WSS input to CellML
coupling_dt = 1       # s; same time step as 20261116
sim_time = 3000         # s; same duration as 20261116
pre_time = 0            # s


# Optional luminal area output ------------------------------------
include_luminal_area = "yes"  # "yes" or "no"
luminal_reference_time = V_step_start - coupling_dt  # s

if include_luminal_area.lower() == "yes":
    if luminal_reference_time <= 0:
        print("Warning: No pre-stimulus equilibration period is available.")
        luminal_reference_time = 0
        
if wss_mode not in ("constant", "feedback", "step"):
    raise ValueError("wss_mode must be 'constant', 'feedback', or 'step'")
if wss_mode == "step":
    protocol_end = WSS_PRE_DURATION + len(WSS_LEVELS) * WSS_STEP_DURATION
    if sim_time < protocol_end:
        print(f"WSS step mode: extending sim_time from {sim_time:g} to {protocol_end:g} s")
        sim_time = protocol_end
    for duration in (WSS_PRE_DURATION, WSS_STEP_DURATION):
        if not np.isclose(duration / coupling_dt, round(duration / coupling_dt)):
            raise ValueError("WSS step times must be multiples of coupling_dt")
if coupling_dt <= 0 or sim_time <= 0:
    raise ValueError("coupling_dt and sim_time must be positive")
if pre_time < 0:
    raise ValueError("pre_time must be non-negative")
if tau_ref < 0:
    raise ValueError("tau_ref must be non-negative")

n_intervals = int(round(sim_time / coupling_dt))
if not np.isclose(n_intervals * coupling_dt, sim_time, rtol=0, atol=1e-9):
    raise ValueError("sim_time must be an integer multiple of coupling_dt")
Time = np.linspace(0, sim_time, n_intervals + 1)
V_SMC = np.array([smc_voltage(t) for t in Time])

cellml_path = os.path.join(BASE_DIR, "CellML_Model202701", "Main_Coupled_Model1.cellml")
run_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
excel_file = os.path.join(data_dir, f"AM_AMp_Artery_Input_{run_timestamp}.xlsx")
cellml_runner = ArteryCellMLRunner(
    model_path=cellml_path, dt=coupling_dt,
    sim_time=sim_time, pre_time=pre_time
)
helper = cellml_runner.sim_object

# SMC voltage and WSS inputs ------------------------------------
voltage_params = {
    "SMC_Par/V0": V0,
    "SMC_Par/V1": V0 if voltage_mode == "constant" else V1,
    "SMC_Par/t1_KCL": V_step_start,
    "SMC_Par/t2_KCL": V_step_end,
}
helper.set_param_vals(list(voltage_params.keys()), list(voltage_params.values()))
helper.set_param_vals(["Environment/tau_c"], [prescribed_wss(0.0) if wss_mode == "step" else tau_ref])

if pre_time > 0:
    helper.update_times(coupling_dt, 0.0, pre_time, 0.0)
    if not helper.run():
        raise RuntimeError("CellML pre-simulation failed")

# Define parameters ------------------------------------

NN = float(os.environ.get("NN", "5000")) # number of longitudinal SMC positions
kpp = float(os.environ.get("kpp", "0.01")) #uN
h = float(os.environ.get("h", "15")) # total arterial wall thickness (um)
nr = float(os.environ.get("nr", "6")) # number of SMCs in each circumferential layer
n_layers = int(os.environ.get("n_layers", "1")) # number of radial SMC layers
if n_layers < 1:
    raise ValueError("n_layers must be at least 1")
h0 = h / n_layers # radial thickness of each SMC layer (um)
L = float(os.environ.get("L", "10000")) #um

ls0 = float(os.environ.get("ls0", "30")) #um  #30
#l0 = float(os.environ.get("l0", "40")) #um
#l0 = float(os.environ.get("l0", str(2.5 * np.pi * 0.9733333))) #um
l0 = float(os.environ.get("l0", str(2.5 * np.pi))) #um

kx1 = float(os.environ.get("kx1", "12.5"))
kx2 = float(os.environ.get("kx2", "8.8"))
beta = float(os.environ.get("beta", "7.5"))
lopt = float(os.environ.get("lopt", "150")) #um
alpha_pp = float(os.environ.get("alpha_pp", "0.2")) #0.2

alpha_s = float(os.environ.get("alpha_s", "4.5"))
vx = float(os.environ.get("vx", "5000")) #um/s  # 5 um/ms
fAMp = float(os.environ.get("fAMp", "0.013")) #uN.ms/um #0.0013
fAM = float(os.environ.get("fAM", "0.0855")) #uN.ms/um
mu_s = float(os.environ.get("mu_s", "0.00001")) #0.01 uN.ms/um
ks = float(os.environ.get("ks", "0.2")) #uN

# Numerical safeguard # avoiding division by zero
epsilon1 = 1e-15

# Pressure ------------------------------------
# I Converted pressure unit from mmHg to µN/µm²
# Pressure: constant or step function (mmHg) ------------------------------------

pressure_mode = "constant"  # "constant" or "step"
P0i = 10               # Constant pressure (mmHg)

def pressure(t):
    if pressure_mode == "constant":
        return P0i

    if t < 540:
        return 10
    elif t < 720:
        return 60
    elif t < 930:
        return 10
    elif t < 1110:
        return 60
    elif t < 1320:
        return 10
    elif t < 1500:
        return 60
    else:
        return 10

# Pressure input is supplied in mmHg and converted to µN/µm²
#PPi_input = float(os.environ.get("PPi", "60")) #mmHg
#PPi = PPi_input * 133.322387415e-6 # uN/um²=10^6 pa #


# Initial conditions and SMC mechanical parameters ------------------------------------
# I converted parameter units, unit time from ms to s

la00 = 89.60 #um
ls00 = 37.05 #um 


# Geometric parameter ------------------------------------

# Total arterial wall cross-sectional area; use full wall thickness h.
A = L * h


# Initialise arrays and coupled states ------------------------------------
LC = np.zeros(len(Time))
LA = np.zeros(len(Time))
LS = np.zeros(len(Time))
PI = np.zeros(len(Time))
dLS_dt = np.zeros(len(Time))
AM = np.zeros(len(Time))
AMP = np.zeros(len(Time))
WSS = np.zeros(len(Time))

# Mechanical equilibrium: same Eq. 14 and root selection as 20261116 ------------------------------------
def solve_lc(la, ls, am, amp, pressure_mmhg, time_s):
    PPi = pressure_mmhg * 133.322387415e-6

    def Eq14(lc_val):
        return ((n_layers * NN * kpp) / A) * (
            np.exp(alpha_pp * (lc_val - l0) / l0) - 1
        ) \
        + (n_layers * NN / A) * (
            kx1 * amp + kx2 * am
        ) * (
            lc_val - la - ls
        ) * np.exp(
            -beta * ((la - lopt) / lopt) ** 2
        ) \
        - (PPi / 2) * (
            ((nr * lc_val) / (np.pi * h)) - 1
        )

    lower = 2.5 * np.pi * 0.5
    upper = 2000
    minimum = minimize_scalar(Eq14, bounds=(lower, upper), method='bounded').x

    if Eq14(minimum) <= 0 and Eq14(upper) >= 0:
        return brentq(Eq14, minimum, upper)
    elif Eq14(lower) * Eq14(minimum) < 0:
        return brentq(Eq14, lower, minimum)
    else:
        print(f"Time = {time_s:.2f} s")
        print(f"LA = {la}, LS = {ls}")
        print(f"AM = {am}, AMp = {amp}")
        print(f"LC lower = {lower}")
        print(f"LC upper = {upper}")
        print(f"LC at minimum = {minimum}")
        print(f"Eq14(lower) = {Eq14(lower)}")
        print(f"Eq14(minimum) = {Eq14(minimum)}")
        print(f"Eq14(upper) = {Eq14(upper)}")
        print(f"Eq14(7.86322) = {Eq14(7.86322)}")
        print(f"Eq14(178.24101) = {Eq14(178.24101)}")
        raise ValueError(f"No admissible LC root at t={time_s:.2f} s")


def diameter_from_lc(lc):
    return nr * lc / np.pi - h

# Initial CellML cross-bridge states ------------------------------------
initial_states = helper.data.states()
AM[0] = float(initial_states["AM/AM"])
AMP[0] = 1.0 - (
    float(initial_states["M/M"])
    + float(initial_states["AM/AM"])
    + float(initial_states["Mp/Mp"])
)

# Constant WSS: one CellML run, as in 20261112 ------------------------------------
if wss_mode == "constant":
    if not helper.run():
        raise RuntimeError("Continuous CellML run failed")
    AM[:] = np.asarray(helper.get_results(["AM/AM"])[0][0], dtype=float)
    AMP[:] = np.asarray(helper.get_results(["AMp/AMp"])[0][0], dtype=float)
    if len(AM) != len(Time) or len(AMP) != len(Time):
        raise RuntimeError("CellML output length does not match Time")

LA[0] = la00
LS[0] = ls00
PI[0] = pressure(Time[0])
LC[0] = solve_lc(LA[0], LS[0], AM[0], AMP[0], PI[0], Time[0])
D_ref = diameter_from_lc(LC[0])
if D_ref <= 0:
    raise ValueError(f"Non-positive initial diameter: {D_ref}")
WSS[0] = prescribed_wss(Time[0]) if wss_mode == "step" else tau_ref
print(f"Reference diameter: {D_ref:.6g} µm; reference WSS: {tau_ref:g} dyn/cm²")

# Coupled time integration ------------------------------------
for j in range(len(Time) - 1):
    if wss_mode in ("feedback", "step"):
        # Prescribed steps bypass diameter-dependent WSS feedback.
        tau_input = prescribed_wss(Time[j]) if wss_mode == "step" else WSS[j]
        helper.set_param_vals(["Environment/tau_c"], [float(tau_input)])
        helper.update_times(coupling_dt, float(Time[j]), coupling_dt, 0.0)
        if not helper.run():
            raise RuntimeError(f"CellML failed at t={Time[j]:.3f} s")
        AM[j + 1] = float(helper.get_results(["AM/AM"])[0][0][-1])
        AMP[j + 1] = float(helper.get_results(["AMp/AMp"])[0][0][-1])

    lc = LC[j]
    Amp = AMP[j]
    Am = AM[j]

    # Series element velocity at Time[j] ------------------------------------
    dLS_dt[j] = ODE_La_Ls(
        Time[j], [la00, ls00], lc, Amp, Am,
        ls0, kx1, kx2, beta, lopt, alpha_s,
        vx, fAMp, fAM, mu_s, ks, epsilon1
    )[1]

    # Solve the same mechanical ODEs as 20261116 ------------------------------------
    sol = solve_ivp(
        lambda t, y: ODE_La_Ls(
            t,
            y,
            lc,
            Amp,
            Am,
            ls0,
            kx1,
            kx2,
            beta,
            lopt,
            alpha_s,
            vx,
            fAMp,
            fAM,
            mu_s,
            ks,
            epsilon1
        ),
        [Time[j], Time[j + 1]],
        [la00, ls00],
        method='LSODA',
        rtol=1e-7,
        atol=1e-9
    )

    # Store states at Time[j] ------------------------------------
    LA[j] = la00
    LS[j] = ls00

    # Update mechanical state for Time[j+1] ------------------------------------
    la00 = sol.y[0, -1]
    ls00 = sol.y[1, -1]
    lc00 = lc
    PI[j + 1] = pressure(Time[j + 1])

    # Compute the next diameter for feedback, using 20261116 root selection.
    # The final point is solved after the loop with the same root-selection rule.
    if j < len(Time) - 2:
        LC[j + 1] = solve_lc(
            la00, ls00, AM[j + 1], AMP[j + 1], PI[j + 1], Time[j + 1]
        )
        di_next = diameter_from_lc(LC[j + 1])
        if di_next <= 0:
            raise ValueError(f"Non-positive diameter at t={Time[j + 1]:.3f} s")
        WSS[j + 1] = (
            tau_ref * (D_ref / di_next) ** 3 if wss_mode == "feedback"
            else prescribed_wss(Time[j + 1]) if wss_mode == "step"
            else tau_ref
        )

PPi_input = pressure(Time[-1])
PPi = PPi_input * 133.322387415e-6
PI[-1] = PPi_input

# Calculate final equilibrium state using the same admissible-root rule ------------------------------------
lc_final = solve_lc(la00, ls00, AM[-1], AMP[-1], PPi_input, Time[-1])


# Store final values
LC[-1] = lc_final
LA[-1] = la00
LS[-1] = ls00
LX = LC - LA - LS

# Final WSS corresponding to the final diameter ------------------------------------
di_final = diameter_from_lc(LC[-1])
if di_final <= 0:
    raise ValueError(f"Non-positive diameter at t={Time[-1]:.3f} s")
WSS[-1] = (
    tau_ref * (D_ref / di_final) ** 3 if wss_mode == "feedback"
    else prescribed_wss(Time[-1]) if wss_mode == "step"
    else tau_ref
)

# Series element velocity at the final time ------------------------------------
dLS_dt[-1] = ODE_La_Ls(
    Time[-1], [la00, ls00], lc_final, AMP[-1], AM[-1],
    ls0, kx1, kx2, beta, lopt, alpha_s,
    vx, fAMp, fAM, mu_s, ks, epsilon1
)[1]

# Mechanical rates and forces at corresponding time points ------------------------------------
dla = np.empty(len(Time))
dls = np.empty(len(Time))
for j in range(len(Time)):
    dla[j], dls[j] = ODE_La_Ls(
        Time[j], [LA[j], LS[j]], LC[j], AMP[j], AM[j],
        ls0, kx1, kx2, beta, lopt, alpha_s,
        vx, fAMp, fAM, mu_s, ks, epsilon1
    )
F_x = (kx1 * AMP + kx2 * AM) * LX * np.exp(-beta * ((LA - lopt) / lopt) ** 2)
F_a = (fAMp * AMP * (vx + dla) + fAM * AM * dla) * np.exp(-beta * ((LA - lopt) / lopt) ** 2)
F_s = mu_s * dls + ks * (np.exp(alpha_s * (LS - ls0) / ls0) - 1)


# Save coupled CellML trajectory ------------------------------------
run_info = pd.DataFrame({
    "Run date": [datetime.datetime.now().strftime("%Y-%m-%d")],
    "Run time": [datetime.datetime.now().strftime("%H:%M:%S")],
    "dt (s)": [coupling_dt],
    "Simulation time (s)": [sim_time],
    "CellML model": [cellml_path],
    "WSS mode": [wss_mode],
    "WSS group": [WSS_GROUP if wss_mode == "step" else "N/A"],
    "Reference WSS (dyn/cm²)": [tau_ref],
    "Reference diameter (µm)": [D_ref]
})
with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
    pd.DataFrame({"Time": Time, "AM_Run1": AM, "AMp_Run1": AMP}).to_excel(
        writer, sheet_name="AM_AMp_Data", index=False
    )
    run_info.to_excel(writer, sheet_name="Run_Information", index=False)
print("AM/AMp data:", excel_file)

# Plot AM and AMp dynamics ------------------------------------

plot_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")

plt.figure(figsize=(10, 6))

plt.plot(Time, AM, label="AM", linewidth=3)
plt.plot(Time, AMP, label="AMp", linewidth=3)

plt.xlabel("Time (s)", fontweight="bold", fontsize=14)
plt.ylabel("Cross-bridge state", fontweight="bold", fontsize=14)
plt.title("AM and AMp Dynamics", fontweight="bold", fontsize=14)
plt.legend(fontsize=12)
plt.grid(True)
plt.tight_layout()

AM_AMP_plot = os.path.join(
    plots_dir,
    f"AM_AMP_{plot_timestamp}.jpg"
)

plt.savefig(AM_AMP_plot, dpi=300, format="jpg")
plt.close()


# Calculate inner and outer radii and inner diameter ------------------------------------
Ri = 0.5 * (
    ((nr * LC) / np.pi) - h
)
Ro = Ri+h
Di = 2 * Ri

# Diameter change relative to the start of prescribed WSS steps.
# The baseline is the diameter at the end of the zero-WSS period.
if wss_mode == "step":
    wss_baseline_index = int(round(WSS_PRE_DURATION / coupling_dt))
    D_baseline = float(Di[wss_baseline_index])
    delta_Di = Di - D_baseline


# Calculate luminal area relative to the pre-stimulus reference
if include_luminal_area.lower() == "yes":
    reference_index = np.where(np.isclose(Time, luminal_reference_time))[0]

    if len(reference_index) == 0:
        raise ValueError("Luminal reference time is not in the simulation Time array")

    Luminal_area = np.pi * Di**2 / 4
    Luminal_area_ref = Luminal_area[reference_index[0]]
    Luminal_area_change = 100 * (Luminal_area / Luminal_area_ref)

# Calculate passive and active SMC forces
FP = kpp * (
    np.exp(alpha_pp * (LC - l0) / l0) - 1
)

FA = (
    (kx1 * AMP + kx2 * AM)
    * LX
    * np.exp(-beta * ((LA - lopt) / lopt) ** 2)
)

#sigma_t =PPi* Ri/h

sigma_a = (n_layers * NN/A)*FA
sigma_P = (n_layers * NN/A)*FP
sigma_t=sigma_a + sigma_P

# Series and cross-bridge stresses ------------------------------------
sigma_s = (n_layers * NN / A) * (
    mu_s * dLS_dt
    + ks * (np.exp(alpha_s * (LS - ls0) / ls0) - 1)
)

sigma_x = (n_layers * NN / A) * (
    (kx1 * AMP + kx2 * AM) * LX
    * np.exp(-beta * ((LA - lopt) / lopt) ** 2)
)

# Plot passive and active SMC forces
force_plot_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")

plt.figure(figsize=(10, 6))


plt.plot(Time, FA, label="Active force, Fa", linewidth=3)
plt.plot(Time, FP, label="Passive force, Fp", linewidth=3)

plt.xlabel("Time (s)", fontweight="bold", fontsize=14)
plt.ylabel("Force (μN)", fontweight="bold", fontsize=14)
plt.title("Passive and Active SMC Forces", fontweight="bold", fontsize=14)
plt.legend(fontsize=12)
plt.grid(True)
plt.tight_layout()

force_plot_file = os.path.join(
    plots_dir,
    f"Fp_Fa_{force_plot_timestamp}.jpg"
)

plt.savefig(force_plot_file, dpi=300, format="jpg")
plt.close()

# Plot passive and active SMC stress ------------------------------------
stress_plot_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")

plt.figure(figsize=(10, 6))

plt.plot(Time, sigma_a, label="Active stress, sigma_a", linewidth=3)
plt.plot(Time, sigma_P, label="Passive stress, sigma_P", linewidth=3)

plt.xlabel("Time (s)", fontweight="bold", fontsize=14)
plt.ylabel("Stress (μN/μm²)", fontweight="bold", fontsize=14)
plt.title("Passive and Active SMC Stresses", fontweight="bold", fontsize=14)
plt.legend(fontsize=12)
plt.grid(True)
plt.tight_layout()

stress_plot_file = os.path.join(
    plots_dir,
    f"sigma_a_sigma_P_{stress_plot_timestamp}.jpg"
)

plt.savefig(stress_plot_file, dpi=300, format="jpg")
plt.close()

# Plot passive and active SMC stress ------------------------------------
stresst_plot_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")

plt.figure(figsize=(10, 6))


plt.plot(Time, sigma_t, label="Total circumferential stress, sigma_t= sigma_a + sigma_P", linewidth=3)

plt.xlabel("Time (s)", fontweight="bold", fontsize=14)
plt.ylabel("Stress (μN/μm²)", fontweight="bold", fontsize=14)
plt.title("circumferential Stress", fontweight="bold", fontsize=14)
plt.legend(fontsize=12)
plt.grid(True)
plt.tight_layout()

stresst_plot_file = os.path.join(
    plots_dir,
    f"sigma_t_{stresst_plot_timestamp}.jpg"
)

plt.savefig(stresst_plot_file, dpi=300, format="jpg")
plt.close()

# Save artery model results ------------------------------------

artery_results = pd.DataFrame({
    "Time": Time,
    "LC": LC,
    "LA": LA,
    "LS": LS,
    "LX": LX,
    "Ri": Ri,
    "Di": Di,
    "sigma_t": sigma_t,
    "sigma_a": sigma_a,
    "sigma_P": sigma_P,
    "sigma_s": sigma_s,
    "sigma_x": sigma_x,
    "dla": dla,
    "dls": dls,
    "AM": AM,
    "AMP": AMP,
    "WSS": WSS,
    "V_SMC": V_SMC


})
# Add luminal area results only when enabled
if include_luminal_area.lower() == "yes":
    artery_results["Luminal_area (um2)"] = Luminal_area
    artery_results["Luminal_area_change (%)"] = Luminal_area_change
# Add diameter change only for prescribed WSS step runs.
if wss_mode == "step":
    artery_results["Delta_Di (um)"] = delta_Di

# Date/time for this artery-model run
run_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# Plot luminal area percentage change when enabled --------------------
if include_luminal_area.lower() == "yes":
    plt.figure(figsize=(10, 6))

    plt.plot(
        Time,
        Luminal_area_change,
        label="Luminal area change",
        linewidth=3
    )

    plt.xlabel("Time (s)", fontweight="bold", fontsize=14)
    plt.ylabel("Luminal area change (%)", fontweight="bold", fontsize=14)
    plt.title("Luminal Area Percentage Change", fontweight="bold", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True)
    plt.tight_layout()

    luminal_plot_file = os.path.join(
        plots_dir,
        f"Luminal_Area_Change_{run_timestamp}.jpg"
    )

    plt.savefig(luminal_plot_file, dpi=300, format="jpg")
    plt.close()


# Output filename
artery_output_file = os.path.join(
    data_dir,
    f"Artery_Model_Output_{run_timestamp}.xlsx"
)


# Save results
artery_results.to_excel(
    artery_output_file,
    index=False
)

# CSV exports for comparison with Huang et al. (1998), Figure 2.
if wss_mode == "step":
    step_results = []
    for i, tau_level in enumerate(WSS_LEVELS):
        step_start = WSS_PRE_DURATION + i * WSS_STEP_DURATION
        step_end = step_start + WSS_STEP_DURATION
        end_index = int(round(step_end / coupling_dt))
        step_results.append({
            "Group": WSS_GROUP,
            "WSS (dyn/cm2)": float(tau_level),
            "Step start (s)": step_start,
            "Step end (s)": step_end,
            "Diameter at step end (um)": float(Di[end_index]),
            "Baseline diameter (um)": D_baseline,
            "Delta diameter (um)": float(delta_Di[end_index]),
            "AM at step end": float(AM[end_index]),
            "AMp at step end": float(AMP[end_index]),
        })
    step_results_df = pd.DataFrame(step_results)
    step_csv_file = os.path.join(
        data_dir, f"Huang_Fig2_Step_Results_{WSS_GROUP}_{run_timestamp}.csv"
    )
    step_results_df.to_csv(step_csv_file, index=False)
    time_csv_file = os.path.join(
        data_dir, f"Huang_Fig2_Time_Course_{WSS_GROUP}_{run_timestamp}.csv"
    )
    artery_results.to_csv(time_csv_file, index=False)

    plt.figure(figsize=(10, 6))
    plt.plot(Time, delta_Di, linewidth=3)
    plt.axhline(0.0, linewidth=1)
    plt.axvline(WSS_PRE_DURATION, linestyle="--", linewidth=1)
    plt.xlabel("Time (s)", fontweight="bold", fontsize=14)
    plt.ylabel("Change in inner diameter (µm)", fontweight="bold", fontsize=14)
    plt.title(f"Diameter Change – {WSS_GROUP} WSS Steps", fontweight="bold", fontsize=14)
    plt.grid(True)
    plt.tight_layout()
    delta_plot_file = os.path.join(
        plots_dir, f"Huang_Fig2_Delta_Diameter_{WSS_GROUP}_{run_timestamp}.jpg"
    )
    plt.savefig(delta_plot_file, dpi=300, format="jpg")
    plt.close()
    print("WSS step CSV:", step_csv_file)
    print("WSS time-course CSV:", time_csv_file)
    print("Diameter-change plot:", delta_plot_file)

# WSS plot ------------------------------------
plt.figure(figsize=(10, 6))
if wss_mode == "step":
    plt.step(Time, WSS, where="post", label="WSS", linewidth=3)
else:
    plt.plot(Time, WSS, label="WSS", linewidth=3)
plt.xlabel("Time (s)", fontweight="bold", fontsize=14)
plt.ylabel("WSS (dyn/cm²)", fontweight="bold", fontsize=14)
plt.title("Wall Shear Stress Dynamics", fontweight="bold", fontsize=14)
plt.legend(fontsize=12)
plt.grid(True)
plt.tight_layout()
wss_plot_file = os.path.join(plots_dir, f"WSS_{run_timestamp}.jpg")
plt.savefig(wss_plot_file, dpi=300, format="jpg")
plt.close()
print("Artery results:", artery_output_file)
print("WSS plot:", wss_plot_file)


# Plotting ------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    Time,
    LC,
    label='LC',
    linewidth=3,
    color='blue'
)

plt.plot(
    Time,
    LA,
    label='LA',
    linewidth=3,
    color='black'
)

plt.plot(
    Time,
    LS,
    label='LS',
    linewidth=3,
    color='green'
)

plt.plot(
    Time,
    LX,
    label='LX',
    linewidth=3,
    color='yellow'
)

plt.plot(
    Time,
    Ri,
    label='Ri',
    linewidth=3,
    color='red'
)


plt.xlabel(
    'Time',
    fontweight='bold',
    fontsize=14
)

plt.ylabel(
    'LC and Ri',
    fontweight='bold',
    fontsize=14
)


plt.title(
    f'LC and Ri Over Time (PPi = {PPi_input:g} mmHg, Pre_time = {pre_time:g} s)',
    fontweight='bold',
    fontsize=14
)


plt.legend(
    loc='best',
    fontsize=12
)

plt.grid(True)
plt.tight_layout()


plot_file = os.path.join(
    plots_dir,
    f"Artery_Model_Plot_{run_timestamp}.png"
)


plt.savefig(
    plot_file,
    dpi=300
)

plt.close()
