# Quantum_Wave_Particle_Duality 



# ============================================================
# Quantum_Wave_Particle_Duality_V1.py
#
# Quantum Wave-Particle Duality
# Density Matrix + Adaptive Decoherence
# Quantum Interference + Exact Cardinality Decoding
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro - 16 GB RAM
#
# Lokalna kvantna simulacija.
# Bez izvrsavanja na fizickom kvantnom racunaru.
#
# Svaki CSV se obradjuje zasebno.
# Redosled: od najstarijeg do najnovijeg kola.
#
# Fizicka inspiracija:
# - koherentna superpozicija
# - relativna faza amplituda
# - interferencija
# - matrica gustine
# - adaptivna dekoherencija
# - diskretni ishodi merenja
#
# Prediktivna konstrukcija je moja matematicka adaptacija.
# ============================================================

import random
import csv
import math

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix


random.seed(39)
np.random.seed(39)


# ============================================================
# 1. KONFIGURACIJA
# ============================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



N_NUMBERS = 39
N_SELECTED = 7

MAX_RUN = 4

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

DETAILS = False

EPS = 1.0e-12
TOL = 1.0e-9

# Intenzitet zavrsne kvantne rotacije.

INTERFERENCE_GRID = (
    0.025,
    0.05,
    0.10,
    0.20,
    0.35,
    0.55,
)

# Intenzitet adaptivne dekoherencije.

DECOHERENCE_GRID = (
    0.0,
    0.15,
    0.40,
    0.80,
    1.40,
    2.20,
)

# Regresija vremenske povezanosti prema nuli.
# Parametar se bira hronoloskom validacijom.

MEMORY_GRID = (
    20.0,
    100.0,
    400.0,
)

# Jacina objedinjavanja uslovnih procena
# sa procenom iz kompletne istorije treninga.

CONTEXT_STRENGTH = 32.0


# ============================================================
# 2. STRUKTURE PODATAKA
# ============================================================

@dataclass(frozen=True)
class Parameters:

    interference: float
    decoherence: float
    memory: float


@dataclass
class PhysicalModel:

    theta: np.ndarray
    temporal_correlation: np.ndarray
    input_mean: np.ndarray
    input_scale: np.ndarray
    transition_count: int


@dataclass
class Result:

    filename: str
    parameters: Parameters
    validation_nll: float
    test_nll: float
    validation_hits: float
    test_hits: float
    prediction: tuple
    log_probability: float
    probabilities: np.ndarray
    phases: np.ndarray
    coherence: float


# ============================================================
# 3. UCITAVANJE CSV-a
# ============================================================

def load_csv(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        sample = handle.read(8192)
        handle.seek(0)

        try:
            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t|"
            )

            reader = csv.reader(handle, dialect)

        except csv.Error:

            reader = csv.reader(handle, delimiter=",")

        for line_number, row in enumerate(reader, start=1):

            if not row:
                continue

            if all(not item.strip() for item in row):
                continue

            if len(row) == 1:
                row = row[0].strip().split()

            if len(row) != N_SELECTED:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekivano 7 brojeva, dobijeno {len(row)}."
                )

            try:

                values = []

                for item in row:

                    value = float(item.strip())

                    if not math.isfinite(value):
                        raise ValueError

                    if not value.is_integer():
                        raise ValueError

                    values.append(int(value))

            except ValueError as exc:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravna numericka vrednost."
                ) from exc

            if len(set(values)) != N_SELECTED:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljen broj."
                )

            if min(values) < 1 or max(values) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan opsega 1-39."
                )

            rows.append(sorted(values))

    if len(rows) < 100:

        raise ValueError(
            f"{path.name}: nedovoljno kola za podelu podataka."
        )

    return np.asarray(rows, dtype=np.int16)


def encode_draws(draws):

    states = np.zeros(
        (len(draws), N_NUMBERS),
        dtype=np.float64
    )

    row_indices = np.arange(len(draws))[:, None]

    states[row_indices, draws - 1] = 1.0

    if not np.all(states.sum(axis=1) == N_SELECTED):

        raise ArithmeticError(
            "Greska pri kodiranju kombinacija."
        )

    return states


# ============================================================
# 4. HRONOLOSKA PODELA
# ============================================================

def chronological_split(n_draws):

    train_end = int(n_draws * TRAIN_RATIO)

    validation_end = int(
        n_draws * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    if not (
        2 < train_end
        < validation_end
        < n_draws
    ):

        raise ValueError(
            "Neispravna hronoloska podela."
        )

    return train_end, validation_end


# ============================================================
# 5. UCENJE POCETNIH UGL0VA I VREMENSKIH VEZA
#
# Svaka kombinacija predstavlja binarni niz duzine 39.
#
# x_j = 1 ako je broj j u kombinaciji.
# x_j = 0 ako broj j nije u kombinaciji.
#
# Za svaki broj postoje dva lokalna konteksta:
#
# s = 0 : prethodni broj nije izabran
# s = 1 : prethodni broj je izabran
#
# Ucimo pocetne uglove kvantnog stanja i veze izmedju
# prethodnog i narednog kola.
#
# Ne formira se izlazna matrica 7 x 39.
# ============================================================

def fit_physical_model(history):

    if len(history) < 3:

        raise ValueError(
            "Premalo istorijskih prelaza."
        )

    previous = history[:-1]
    following = history[1:]

    n_transitions = len(previous)

    # --------------------------------------------------------
    # Uslovna struktura kombinacije.
    # --------------------------------------------------------

    neighbor = np.zeros_like(following)

    neighbor[:, 1:] = following[:, :-1]

    base = following.mean(axis=0)

    base = np.clip(
        base,
        EPS,
        1.0 - EPS
    )

    conditional = np.empty(
        (N_NUMBERS, 2),
        dtype=np.float64
    )

    for state in (0, 1):

        mask = (neighbor == state).astype(np.float64)

        exposure = mask.sum(axis=0)

        successes = (
            mask * following
        ).sum(axis=0)

        conditional[:, state] = (
            successes + CONTEXT_STRENGTH * base
        ) / (
            exposure + CONTEXT_STRENGTH
        )

    # Za broj 1 ne postoji levi sused.

    conditional[0, 1] = conditional[0, 0]

    conditional = np.clip(
        conditional,
        EPS,
        1.0 - EPS
    )

    # Bornovo pravilo:
    #
    # |psi> = cos(theta/2)|0> + sin(theta/2)|1>
    #
    # P(1) = sin(theta/2)^2

    theta = 2.0 * np.arcsin(
        np.sqrt(conditional)
    )

    # --------------------------------------------------------
    # Vremenske korelacije iz svih dostupnih prelaza.
    #
    # Red i:
    # prisustvo broja i u prethodnom kolu.
    #
    # Kolona j:
    # prisustvo broja j u narednom kolu.
    #
    # Ova struktura odredjuje relativne kvantne faze.
    # --------------------------------------------------------

    input_mean = previous.mean(axis=0)
    output_mean = following.mean(axis=0)

    centered_input = previous - input_mean
    centered_output = following - output_mean

    input_scale = np.sqrt(
        np.mean(centered_input ** 2, axis=0)
    )

    output_scale = np.sqrt(
        np.mean(centered_output ** 2, axis=0)
    )

    input_scale = np.where(
        input_scale > EPS,
        input_scale,
        1.0
    )

    output_scale = np.where(
        output_scale > EPS,
        output_scale,
        1.0
    )

    standardized_input = (
        centered_input / input_scale
    )

    standardized_output = (
        centered_output / output_scale
    )

    temporal_correlation = (
        standardized_input.T @ standardized_output
    ) / n_transitions

    temporal_correlation = np.clip(
        temporal_correlation,
        -1.0,
        1.0
    )

    if not np.all(np.isfinite(theta)):

        raise ArithmeticError(
            "Neispravni pocetni kvantni uglovi."
        )

    if not np.all(np.isfinite(temporal_correlation)):

        raise ArithmeticError(
            "Neispravne vremenske korelacije."
        )

    return PhysicalModel(
        theta=theta,
        temporal_correlation=temporal_correlation,
        input_mean=input_mean,
        input_scale=input_scale,
        transition_count=n_transitions,
    )


# ============================================================
# 6. RELATIVNA FAZA KVANTNIH AMPLITUDA
#
# Istorijski signal prelazi u relativnu fazu.
#
# cos(phi_j) = tanh(signal_j)
#
# Pozitivna i negativna povezanost daju razlicite
# uslove za konstruktivnu i destruktivnu interferenciju.
# ============================================================

def phase_cosines(model, previous_draws, memory):

    standardized = (
        previous_draws - model.input_mean
    ) / model.input_scale

    correlation = model.temporal_correlation

    n = float(model.transition_count)

    # Adaptivno slabljenje slabih istorijskih veza.
    #
    # Pouzdanost zavisi od jacine veze i broja prelaza.

    evidence = n * correlation ** 2

    reliability = evidence / (
        evidence + memory / n
    )

    effective_correlation = (
        correlation * reliability
    )

    signal = (
        standardized @ effective_correlation
    )

    # Skaliranje faznog signala na osnovu broja
    # dostupnih istorijskih prelaza.

    signal *= math.sqrt(
        n / N_NUMBERS
    )

    cosine = np.tanh(signal)

    return np.clip(
        cosine,
        -1.0,
        1.0
    )


# ============================================================
# 7. ADAPTIVNA DEKOHERENCIJA
#
# Posmatra se promena izmedju poslednja dva poznata kola.
#
# d = 1 - |A presek B| / 7
#
# eta = exp(-gamma * (1 + d))
#
# eta = 1 : puna koherencija
# eta = 0 : potpuna dekoherencija
#
# Dijagonalni elementi matrice gustine ostaju isti.
# Vandijagonalni elementi se mnoze sa eta.
#
# Ovo je kanal faznog prigusenja bez slucajnog suma.
# ============================================================

def historical_change(states, target_indices):

    target_indices = np.asarray(
        target_indices,
        dtype=np.int64
    )

    if np.any(target_indices < 2):

        raise ValueError(
            "Za promenu su potrebna dva prethodna kola."
        )

    latest = states[target_indices - 1]
    earlier = states[target_indices - 2]

    overlap = np.sum(
        latest * earlier,
        axis=1
    )

    change = 1.0 - overlap / N_SELECTED

    return np.clip(
        change,
        0.0,
        1.0
    )


def coherence_factor(change, gamma):

    return np.exp(
        -gamma * (1.0 + change)
    )


def apply_decoherence(rho, eta):

    if not 0.0 <= eta <= 1.0:

        raise ValueError(
            "Koherencija mora biti u intervalu [0, 1]."
        )

    matrix = np.array(
        rho.data,
        dtype=np.complex128,
        copy=True
    )

    matrix[0, 1] *= eta
    matrix[1, 0] *= eta

    return DensityMatrix(matrix)


# ============================================================
# 8. QISKIT KVANTNI INTERFEROMETAR
#
# |0>
#   |
#   Ry(theta)
#   |
#   Rz(phi)
#   |
#   Adaptive Decoherence
#   |
#   Ry(beta)
#   |
#   Measurement probabilities
#
# Ry(theta) priprema amplitude.
# Rz(phi) uvodi istorijski uslovljenu relativnu fazu.
# Dekoherecija menja koherentni deo matrice gustine.
# Ry(beta) pretvara interferenciju u merljiv ishod.
#
# Izlazna verovatnoca dolazi iz Qiskit DensityMatrix.
# ============================================================

def quantum_measurement(
    theta,
    phi,
    beta,
    eta,
    verify=False
):

    preparation = QuantumCircuit(1)

    preparation.ry(
        float(theta),
        0
    )

    preparation.rz(
        float(phi),
        0
    )

    rho = DensityMatrix.from_instruction(
        preparation
    )

    rho = apply_decoherence(
        rho,
        float(eta)
    )

    if verify:

        trace = np.trace(rho.data)

        if not np.isclose(
            trace,
            1.0,
            atol=TOL,
            rtol=0.0
        ):

            raise ArithmeticError(
                "Trag matrice gustine nije jednak 1."
            )

        if not np.allclose(
            rho.data,
            rho.data.conj().T,
            atol=TOL,
            rtol=0.0
        ):

            raise ArithmeticError(
                "Matrica gustine nije hermitska."
            )

        eigenvalues = np.linalg.eigvalsh(
            rho.data
        )

        if np.min(eigenvalues) < -TOL:

            raise ArithmeticError(
                "Matrica gustine nije pozitivno semidefinitna."
            )

    recombination = QuantumCircuit(1)

    recombination.ry(
        float(beta),
        0
    )

    rho_out = rho.evolve(
        recombination
    )

    probabilities = rho_out.probabilities()

    if verify:

        if not np.isclose(
            probabilities.sum(),
            1.0,
            atol=TOL,
            rtol=0.0
        ):

            raise ArithmeticError(
                "Kvantne verovatnoce nisu normalizovane."
            )

    return float(probabilities[1])


# ============================================================
# 9. INTENZITET INTERFERENCIJE
#
# Zavrsna rotacija zavisi od pocetnog ugla.
#
# Ogranicenje beta sprecava prelazak preko
# krajnjih uglova 0 i pi.
# ============================================================

def interference_angles(theta, intensity):

    available_angle = np.minimum(
        theta,
        np.pi - theta
    )

    return intensity * available_angle


# ============================================================
# 10. QISKIT BAZA INTERFERENCIJE
#
# Za fiksirane theta i beta izlazna verovatnoca ima oblik:
#
# P(1) = A + eta * cos(phi) * B
#
# A = (P_plus + P_minus) / 2
# B = (P_plus - P_minus) / 2
#
# P_plus  : Qiskit izlaz za phi = 0
# P_minus : Qiskit izlaz za phi = pi
#
# Ovo je tacna posledica linearnosti matrice gustine.
#
# Tako se isti kvantni rezultat koristi za veliki broj
# istorijskih prelaza bez ponovnog simuliranja svakog kola.
# ============================================================

def build_quantum_basis(model, intensity):

    theta = model.theta

    beta = interference_angles(
        theta,
        intensity
    )

    constructive = np.empty_like(theta)
    destructive = np.empty_like(theta)

    for j in range(N_NUMBERS):

        for context in (0, 1):

            angle = theta[j, context]
            rotation = beta[j, context]

            constructive[j, context] = (
                quantum_measurement(
                    theta=angle,
                    phi=0.0,
                    beta=rotation,
                    eta=1.0,
                )
            )

            destructive[j, context] = (
                quantum_measurement(
                    theta=angle,
                    phi=np.pi,
                    beta=rotation,
                    eta=1.0,
                )
            )

    incoherent = 0.5 * (
        constructive + destructive
    )

    interference = 0.5 * (
        constructive - destructive
    )

    if not np.all(np.isfinite(incoherent)):

        raise ArithmeticError(
            "Neispravna kvantna baza."
        )

    if np.any(incoherent - np.abs(interference) < -TOL):

        raise ArithmeticError(
            "Negativna granicna verovatnoca."
        )

    if np.any(
        incoherent + np.abs(interference) > 1.0 + TOL
    ):

        raise ArithmeticError(
            "Granicna verovatnoca veca od 1."
        )

    return incoherent, interference


# ============================================================
# 11. VEKTORIZOVANA EVOLUCIJA RASPODELE
#
# Oblik rezultata:
#
# broj istorijskih uzoraka x 39 x 2
#
# Poslednja dimenzija oznacava stanje levog suseda.
#
# Nema sedam nezavisnih izlaznih pozicija.
# Nema projekcije amplituda u 7 x 39.
# ============================================================

def quantum_probabilities(
    basis,
    cosines,
    coherence
):

    incoherent, interference = basis

    visibility = (
        coherence[:, None] * cosines
    )

    probabilities = (
        incoherent[None, :, :]
        +
        visibility[:, :, None]
        *
        interference[None, :, :]
    )

    if not np.all(np.isfinite(probabilities)):

        raise ArithmeticError(
            "Neispravna prediktivna raspodela."
        )

    if (
        np.min(probabilities) < -TOL
        or np.max(probabilities) > 1.0 + TOL
    ):

        raise ArithmeticError(
            "Prediktivna verovatnoca izvan granica."
        )

    return np.clip(
        probabilities,
        EPS,
        1.0 - EPS
    )


# ============================================================
# 12. DIREKTNA QISKIT NEXT SIMULACIJA
#
# Za konacni NEXT izvrsavaju se stvarni Qiskit
# interferometri sa stvarnim naucenim fazama.
#
# Rezultat direktne simulacije ulazi u dekoder.
# ============================================================

def direct_quantum_next(
    model,
    parameters,
    history
):

    latest = history[-1:]

    cosines = phase_cosines(
        model,
        latest,
        parameters.memory
    )[0]

    phases = np.arccos(
        np.clip(cosines, -1.0, 1.0)
    )

    change = historical_change(
        history,
        np.asarray([len(history)])
    )[0]

    eta = float(
        coherence_factor(
            change,
            parameters.decoherence
        )
    )

    theta = model.theta

    beta = interference_angles(
        theta,
        parameters.interference
    )

    probabilities = np.empty(
        (N_NUMBERS, 2),
        dtype=np.float64
    )

    for j in range(N_NUMBERS):

        for context in (0, 1):

            probabilities[j, context] = (
                quantum_measurement(
                    theta=theta[j, context],
                    phi=phases[j],
                    beta=beta[j, context],
                    eta=eta,
                    verify=True,
                )
            )

    probabilities = np.clip(
        probabilities,
        EPS,
        1.0 - EPS
    )

    # Provera da je ubrzana evolucija matematicki
    # ekvivalentna direktnoj Qiskit simulaciji.

    basis = build_quantum_basis(
        model,
        parameters.interference
    )

    reconstructed = quantum_probabilities(
        basis,
        cosines[None, :],
        np.asarray([eta])
    )[0]

    if not np.allclose(
        probabilities,
        reconstructed,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Direktna i ubrzana Qiskit evolucija se razlikuju."
        )

    return probabilities, phases, eta


# ============================================================
# 13. ZAJEDNICKA RASPODELA KOMBINACIJE
#
# Za binarni niz x:
#
# P(x) = proizvod P(x_j | x_(j-1), istorija)
#
# Z7 = suma P(x) preko svih nizova sa tacno 7 jedinica.
#
# P7(x) = P(x) / Z7
#
# Z7 se racuna tacnim dinamickim programiranjem.
#
# Istorijske kombinacije sa dugim uzastopnim nizovima
# ostaju u treningu i ocenjivanju.
# ============================================================

def cardinality_partition(
    probabilities,
    selected=N_SELECTED
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if probabilities.ndim != 3:

        raise ValueError(
            "Ocekivana trodimenzionalna raspodela."
        )

    batch, width, contexts = probabilities.shape

    if contexts != 2:

        raise ValueError(
            "Ocekivana dva konteksta."
        )

    if not 0 <= selected <= width:

        raise ValueError(
            "Neispravan broj izabranih elemenata."
        )

    # dp[b, k, s]
    #
    # b = istorijski uzorak
    # k = broj do sada izabranih brojeva
    # s = prethodna binarna odluka

    dp = np.zeros(
        (batch, selected + 1, 2),
        dtype=np.float64
    )

    dp[:, 0, 0] = 1.0

    for j in range(width):

        p0 = probabilities[:, j, 0][:, None]
        p1 = probabilities[:, j, 1][:, None]

        next_dp = np.zeros_like(dp)

        # Broj j nije izabran.

        next_dp[:, :, 0] = (
            dp[:, :, 0] * (1.0 - p0)
            +
            dp[:, :, 1] * (1.0 - p1)
        )

        # Broj j je izabran.

        if selected > 0:

            next_dp[:, 1:, 1] = (
                dp[:, :-1, 0] * p0
                +
                dp[:, :-1, 1] * p1
            )

        dp = next_dp

    partition = (
        dp[:, selected, 0]
        +
        dp[:, selected, 1]
    )

    if not np.all(np.isfinite(partition)):

        raise ArithmeticError(
            "Neispravna particiona funkcija."
        )

    if np.any(partition <= 0.0):

        raise ArithmeticError(
            "Particiona funkcija nije pozitivna."
        )

    if np.any(partition > 1.0 + TOL):

        raise ArithmeticError(
            "Particiona funkcija je veca od 1."
        )

    return partition


# ============================================================
# 14. LOGARITAM VEROVATNOCE STVARNOG KOLA
# ============================================================

def observed_log_probability(
    probabilities,
    targets
):

    targets = np.asarray(
        targets,
        dtype=np.int64
    )

    if probabilities.shape[:2] != targets.shape:

        raise ValueError(
            "Dimenzije predikcija i ciljeva se razlikuju."
        )

    if not np.all(
        targets.sum(axis=1) == N_SELECTED
    ):

        raise ValueError(
            "Ciljna kombinacija nema sedam brojeva."
        )

    if not np.all(
        (targets == 0) | (targets == 1)
    ):

        raise ValueError(
            "Ciljna kombinacija nije binarna."
        )

    contexts = np.zeros_like(targets)

    contexts[:, 1:] = targets[:, :-1]

    chosen = np.take_along_axis(
        probabilities,
        contexts[:, :, None],
        axis=2
    )[:, :, 0]

    chosen = np.clip(
        chosen,
        EPS,
        1.0 - EPS
    )

    log_terms = np.where(
        targets == 1,
        np.log(chosen),
        np.log1p(-chosen)
    )

    log_raw = log_terms.sum(axis=1)

    partition = cardinality_partition(
        probabilities
    )

    log_probability = (
        log_raw - np.log(partition)
    )

    if not np.all(np.isfinite(log_probability)):

        raise ArithmeticError(
            "Neispravna log-verovatnoca."
        )

    if np.any(log_probability > TOL):

        raise ArithmeticError(
            "Normalizovana verovatnoca je veca od 1."
        )

    return log_probability


def negative_log_likelihood(
    probabilities,
    targets
):

    return float(
        -np.mean(
            observed_log_probability(
                probabilities,
                targets
            )
        )
    )


# ============================================================
# 15. TACAN MAP DEKODER
#
# Trazi se kombinacija sa najvecom zajednickom
# verovatnocom za tacno sedam razlicitih brojeva.
#
# Stanje dinamickog programa:
#
# k = broj izabranih brojeva
# r = trenutna duzina uzastopnog niza
#
# r = 0 : poslednji broj nije izabran
# r > 0 : poslednji broj je izabran
#
# Dozvoljeno je najvise cetiri uzastopna broja.
#
# Nema naknadnog popravljanja kombinacije.
# ============================================================

def decode_batch(
    probabilities,
    selected=N_SELECTED,
    max_run=MAX_RUN
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if probabilities.ndim != 3:

        raise ValueError(
            "Neispravan oblik ulaza u dekoder."
        )

    batch, width, contexts = probabilities.shape

    if contexts != 2:

        raise ValueError(
            "Dekoder zahteva dva konteksta."
        )

    if not 0 <= selected <= width:

        raise ValueError(
            "Neispravna kardinalnost dekodera."
        )

    if max_run < 1:

        raise ValueError(
            "Neispravna dozvoljena duzina niza."
        )

    if not np.all(np.isfinite(probabilities)):

        raise ArithmeticError(
            "Dekoder je primio neispravne vrednosti."
        )

    if np.any(
        (probabilities <= 0.0)
        |
        (probabilities >= 1.0)
    ):

        raise ArithmeticError(
            "Dekoder zahteva verovatnoce izmedju 0 i 1."
        )

    log_yes = np.log(probabilities)
    log_no = np.log1p(-probabilities)

    scores = np.full(
        (batch, selected + 1, max_run + 1),
        -np.inf,
        dtype=np.float64
    )

    scores[:, 0, 0] = 0.0

    # Kada je trenutna odluka nula,
    # cuva se prethodna optimalna duzina niza.

    predecessors = np.zeros(
        (width, batch, selected + 1),
        dtype=np.int16
    )

    context_lookup = np.zeros(
        max_run + 1,
        dtype=np.int64
    )

    context_lookup[1:] = 1

    for j in range(width):

        next_scores = np.full_like(
            scores,
            -np.inf
        )

        # ----------------------------------------------------
        # Odluka 0:
        # trenutni broj nije izabran.
        # ----------------------------------------------------

        zero_cost = log_no[:, j, :][
            :, context_lookup
        ]

        zero_candidates = (
            scores + zero_cost[:, None, :]
        )

        best_previous = np.argmax(
            zero_candidates,
            axis=2
        )

        predecessors[j] = best_previous

        next_scores[:, :, 0] = np.max(
            zero_candidates,
            axis=2
        )

        # ----------------------------------------------------
        # Odluka 1:
        # trenutni broj je izabran.
        # ----------------------------------------------------

        if selected > 0:

            # Novi uzastopni niz.

            next_scores[:, 1:, 1] = (
                scores[:, :-1, 0]
                +
                log_yes[:, j, 0][:, None]
            )

            # Nastavak postojeceg niza.

            if max_run > 1:

                next_scores[:, 1:, 2:] = (
                    scores[:, :-1, 1:max_run]
                    +
                    log_yes[:, j, 1][:, None, None]
                )

        scores = next_scores

    final_scores = scores[:, selected, :]

    best_run = np.argmax(
        final_scores,
        axis=1
    )

    best_log_raw = np.max(
        final_scores,
        axis=1
    )

    if not np.all(np.isfinite(best_log_raw)):

        raise ArithmeticError(
            "Nije pronadjena dozvoljena kombinacija."
        )

    # --------------------------------------------------------
    # Rekonstrukcija optimalne kombinacije.
    # --------------------------------------------------------

    output = np.zeros(
        (batch, width),
        dtype=np.int8
    )

    remaining = np.full(
        batch,
        selected,
        dtype=np.int64
    )

    run = best_run.astype(
        np.int64,
        copy=True
    )

    rows = np.arange(batch)

    for j in range(width - 1, -1, -1):

        included = run > 0

        output[:, j] = included.astype(np.int8)

        previous_if_zero = predecessors[
            j,
            rows,
            remaining
        ].astype(np.int64)

        run = np.where(
            included,
            run - 1,
            previous_if_zero
        )

        remaining -= included.astype(np.int64)

    if np.any(remaining != 0):

        raise ArithmeticError(
            "Neispravna rekonstrukcija broja elemenata."
        )

    if np.any(run != 0):

        raise ArithmeticError(
            "Neispravno pocetno stanje rekonstrukcije."
        )

    if not np.all(
        output.sum(axis=1) == selected
    ):

        raise ArithmeticError(
            "Dekoder nije izabrao trazeni broj elemenata."
        )

    return output, best_log_raw


# ============================================================
# 16. PROVERA DOZVOLJENE KOMBINACIJE
# ============================================================

def longest_run(numbers):

    numbers = tuple(
        sorted(int(v) for v in numbers)
    )

    if not numbers:
        return 0

    current = 1
    longest = 1

    for previous, current_number in zip(
        numbers,
        numbers[1:]
    ):

        if current_number == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current
        )

    return longest


def validate_prediction(numbers):

    if len(numbers) != N_SELECTED:

        raise ArithmeticError(
            "NEXT nema sedam brojeva."
        )

    if len(set(numbers)) != N_SELECTED:

        raise ArithmeticError(
            "NEXT sadrzi duplikate."
        )

    if min(numbers) < 1 or max(numbers) > N_NUMBERS:

        raise ArithmeticError(
            "NEXT je izvan opsega 1-39."
        )

    if longest_run(numbers) > MAX_RUN:

        raise ArithmeticError(
            "NEXT sadrzi vise od cetiri uzastopna broja."
        )


# ============================================================
# 17. VALIDACIONA I TEST PREDIKCIJA
#
# Parametri modela su nauceni iskljucivo na delu
# istorije koji prethodi ocenjivanom intervalu.
#
# Svaki uzorak koristi samo prethodno poznata kola.
# ============================================================

def predict_interval(
    model,
    states,
    start,
    end,
    parameters
):

    if not 2 <= start < end <= len(states):

        raise ValueError(
            "Neispravan interval predikcije."
        )

    targets = np.arange(
        start,
        end,
        dtype=np.int64
    )

    previous = states[targets - 1]

    change = historical_change(
        states,
        targets
    )

    cosines = phase_cosines(
        model,
        previous,
        parameters.memory
    )

    coherence = coherence_factor(
        change,
        parameters.decoherence
    )

    basis = build_quantum_basis(
        model,
        parameters.interference
    )

    return quantum_probabilities(
        basis,
        cosines,
        coherence
    )


def mean_hits(probabilities, actual):

    decoded, _ = decode_batch(
        probabilities
    )

    intersections = np.sum(
        decoded * actual,
        axis=1
    )

    return float(
        np.mean(intersections)
    )


# ============================================================
# 18. HRONOLOSKO UCENJE KVANTNIH PARAMETARA
#
# Minimizira se negativna log-verovatnoca
# cele stvarne kombinacije.
#
# Izbor obuhvata:
#
# - intenzitet interferencije
# - intenzitet dekoherencije
# - jacinu istorijske memorije faznog signala
#
# Test ne ucestvuje u izboru.
# ============================================================

def select_parameters(
    states,
    train_end,
    validation_end
):

    training_history = states[:train_end]

    model = fit_physical_model(
        training_history
    )

    indices = np.arange(
        train_end,
        validation_end,
        dtype=np.int64
    )

    actual = states[indices]

    previous = states[indices - 1]

    change = historical_change(
        states,
        indices
    )

    phase_cache = {}

    for memory in MEMORY_GRID:

        phase_cache[memory] = phase_cosines(
            model,
            previous,
            memory
        )

    coherence_cache = {}

    for gamma in DECOHERENCE_GRID:

        coherence_cache[gamma] = coherence_factor(
            change,
            gamma
        )

    best_parameters = None
    best_loss = np.inf
    best_probabilities = None

    for intensity in INTERFERENCE_GRID:

        basis = build_quantum_basis(
            model,
            intensity
        )

        for memory in MEMORY_GRID:

            cosines = phase_cache[memory]

            for gamma in DECOHERENCE_GRID:

                coherence = coherence_cache[gamma]

                probabilities = quantum_probabilities(
                    basis,
                    cosines,
                    coherence
                )

                loss = negative_log_likelihood(
                    probabilities,
                    actual
                )

                if loss < best_loss:

                    best_loss = loss

                    best_parameters = Parameters(
                        interference=float(intensity),
                        decoherence=float(gamma),
                        memory=float(memory),
                    )

                    best_probabilities = (
                        probabilities.copy()
                    )

    if best_parameters is None:

        raise ArithmeticError(
            "Validacija nije pronasla parametre."
        )

    validation_hits = mean_hits(
        best_probabilities,
        actual
    )

    return (
        best_parameters,
        best_loss,
        validation_hits,
    )


# ============================================================
# 19. NEZAVISNI HRONOLOSKI TEST
#
# Nakon izbora parametara model se ponovo uci
# na treningu i validaciji.
#
# Test deo ostaje izvan ucenja.
# ============================================================

def evaluate_test(
    states,
    validation_end,
    parameters
):

    training_history = states[:validation_end]

    model = fit_physical_model(
        training_history
    )

    probabilities = predict_interval(
        model=model,
        states=states,
        start=validation_end,
        end=len(states),
        parameters=parameters,
    )

    actual = states[validation_end:]

    test_loss = negative_log_likelihood(
        probabilities,
        actual
    )

    test_hits = mean_hits(
        probabilities,
        actual
    )

    return test_loss, test_hits


# ============================================================
# 20. PROVERA KOMPLETNE NORMALIZACIJE
#
# Zbir verovatnoca svih mogucih kardinalnosti
# mora biti jednak 1.
# ============================================================

def verify_full_normalization(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    width = probabilities.shape[0]

    distribution = np.zeros(
        (width + 1, 2),
        dtype=np.float64
    )

    distribution[0, 0] = 1.0

    for j in range(width):

        p0 = probabilities[j, 0]
        p1 = probabilities[j, 1]

        updated = np.zeros_like(distribution)

        updated[:, 0] = (
            distribution[:, 0] * (1.0 - p0)
            +
            distribution[:, 1] * (1.0 - p1)
        )

        updated[1:, 1] = (
            distribution[:-1, 0] * p0
            +
            distribution[:-1, 1] * p1
        )

        distribution = updated

    total = float(distribution.sum())

    if not math.isclose(
        total,
        1.0,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Puna raspodela nije normalizovana."
        )

    if width >= N_SELECTED:

        expected = float(
            distribution[N_SELECTED].sum()
        )

        calculated = float(
            cardinality_partition(
                probabilities[None, :, :]
            )[0]
        )

        if not math.isclose(
            expected,
            calculated,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "Neispravna normalizacija sedmorki."
            )


# ============================================================
# 21. EGZAKTNA PROVERA DEKODERA
#
# Na malom deterministickom prostoru prolazimo kroz
# sve kombinacije i poredimo ih sa dinamickim programom.
#
# Nema slucajnog generisanja.
# ============================================================

def raw_log_probability_single(
    probabilities,
    binary
):

    previous = 0
    value = 0.0

    for j, bit in enumerate(binary):

        p = float(
            probabilities[j, previous]
        )

        if bit == 1:

            value += math.log(p)

        else:

            value += math.log1p(-p)

        previous = int(bit)

    return value


def verify_decoder_exactly():

    width = 11
    selected = 5

    positions = np.arange(
        width,
        dtype=np.float64
    )

    probabilities = np.empty(
        (width, 2),
        dtype=np.float64
    )

    probabilities[:, 0] = (
        0.31 + 0.19 * np.sin(positions + 0.3)
    )

    probabilities[:, 1] = (
        0.52 + 0.24 * np.cos(positions + 0.8)
    )

    verify_full_normalization(
        probabilities
    )

    for allowed_run in (1, 2, 4, 5):

        decoded, scores = decode_batch(
            probabilities[None, :, :],
            selected=selected,
            max_run=allowed_run
        )

        best_exhaustive = -np.inf
        exhaustive_partition = 0.0

        for indices in combinations(
            range(width),
            selected
        ):

            binary = np.zeros(
                width,
                dtype=np.int8
            )

            binary[list(indices)] = 1

            log_value = raw_log_probability_single(
                probabilities,
                binary
            )

            exhaustive_partition += math.exp(
                log_value
            )

            if longest_run(indices) > allowed_run:
                continue

            best_exhaustive = max(
                best_exhaustive,
                log_value
            )

        dynamic_partition = cardinality_partition(
            probabilities[None, :, :],
            selected=selected
        )[0]

        if not math.isclose(
            exhaustive_partition,
            float(dynamic_partition),
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "Egzaktna provera particione funkcije nije prosla."
            )

        if not math.isclose(
            best_exhaustive,
            float(scores[0]),
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "MAP maksimum nije jednak iscrpnoj pretrazi."
            )

        decoded_score = raw_log_probability_single(
            probabilities,
            decoded[0]
        )

        if not math.isclose(
            decoded_score,
            best_exhaustive,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "Rekonstrukcija MAP kombinacije nije ispravna."
            )

        selected_indices = np.flatnonzero(
            decoded[0]
        )

        if longest_run(selected_indices) > allowed_run:

            raise ArithmeticError(
                "Dekoder je prekrsio ogranicenje niza."
            )


# ============================================================
# 22. PROVERA KVANTNE EVOLUCIJE
#
# Analiticka formula:
#
# P(1) =
# 0.5 * (
#     1
#     - cos(theta) * cos(beta)
#     + eta * sin(theta) * sin(beta) * cos(phi)
# )
#
# Poredjenje sa direktnim Qiskit rezultatom.
# ============================================================

def verify_quantum_physics():

    test_cases = (
        (0.0, 0.0, 0.0, 1.0),
        (np.pi, 0.0, 0.0, 1.0),
        (np.pi / 2, 0.0, np.pi / 2, 1.0),
        (np.pi / 2, np.pi, np.pi / 2, 1.0),
        (np.pi / 2, 0.0, np.pi / 2, 0.0),
        (0.73, 1.22, 0.31, 0.64),
        (1.51, 2.47, 0.43, 0.23),
        (2.31, 0.91, 0.52, 0.82),
    )

    for theta, phi, beta, eta in test_cases:

        measured = quantum_measurement(
            theta=theta,
            phi=phi,
            beta=beta,
            eta=eta,
            verify=True
        )

        expected = 0.5 * (
            1.0
            -
            math.cos(theta) * math.cos(beta)
            +
            eta
            *
            math.sin(theta)
            *
            math.sin(beta)
            *
            math.cos(phi)
        )

        if not math.isclose(
            measured,
            expected,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "Qiskit interferencija ne odgovara analitickoj formuli."
            )

    # Pri potpunoj dekoherenciji relativna faza
    # ne sme uticati na verovatnocu merenja.

    decoherent_a = quantum_measurement(
        theta=1.17,
        phi=0.0,
        beta=0.46,
        eta=0.0,
        verify=True
    )

    decoherent_b = quantum_measurement(
        theta=1.17,
        phi=np.pi,
        beta=0.46,
        eta=0.0,
        verify=True
    )

    if not math.isclose(
        decoherent_a,
        decoherent_b,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Potpuna dekoherencija nije uklonila fazni uticaj."
        )

    # Pri punoj koherenciji suprotne faze moraju
    # dati razlicite ishode za ove uglove.

    coherent_a = quantum_measurement(
        theta=1.17,
        phi=0.0,
        beta=0.46,
        eta=1.0,
        verify=True
    )

    coherent_b = quantum_measurement(
        theta=1.17,
        phi=np.pi,
        beta=0.46,
        eta=1.0,
        verify=True
    )

    if abs(coherent_a - coherent_b) <= TOL:

        raise ArithmeticError(
            "Kvantna interferencija nije aktivna."
        )


# ============================================================
# 23. ZAVRSNO UCENJE NA CELOJ ISTORIJI
#
# Svi istorijski prelazi ulaze u zavrsni model.
#
# Poslednja dva poznata kola odredjuju trenutno
# stanje adaptivne dekoherencije.
#
# Poslednje poznato kolo odredjuje relativne faze
# preko naucenih vremenskih korelacija.
# ============================================================

def final_next(
    states,
    parameters
):

    model = fit_physical_model(
        states
    )

    probabilities, phases, coherence = (
        direct_quantum_next(
            model,
            parameters,
            states
        )
    )

    verify_full_normalization(
        probabilities
    )

    decoded, log_raw = decode_batch(
        probabilities[None, :, :],
        selected=N_SELECTED,
        max_run=MAX_RUN
    )

    binary = decoded[0]

    prediction = tuple(
        int(value)
        for value in (
            np.flatnonzero(binary) + 1
        )
    )

    validate_prediction(
        prediction
    )

    independent_score = raw_log_probability_single(
        probabilities,
        binary
    )

    if not math.isclose(
        independent_score,
        float(log_raw[0]),
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Neispravna verovatnoca dekodirane kombinacije."
        )

    partition = cardinality_partition(
        probabilities[None, :, :]
    )[0]

    log_probability = float(
        log_raw[0] - math.log(float(partition))
    )

    if not math.isfinite(log_probability):

        raise ArithmeticError(
            "Neispravna konacna NEXT verovatnoca."
        )

    if log_probability > TOL:

        raise ArithmeticError(
            "NEXT verovatnoca prelazi 1."
        )

    return (
        prediction,
        log_probability,
        probabilities,
        phases,
        coherence,
    )


# ============================================================
# 24. OBRADA JEDNOG CSV-a
# ============================================================

def process_file(path):

    draws = load_csv(
        path
    )

    states = encode_draws(
        draws
    )

    train_end, validation_end = (
        chronological_split(
            len(states)
        )
    )

    parameters, validation_loss, validation_hits = (
        select_parameters(
            states,
            train_end,
            validation_end
        )
    )

    test_loss, test_hits = evaluate_test(
        states,
        validation_end,
        parameters
    )

    (
        prediction,
        log_probability,
        probabilities,
        phases,
        coherence,
    ) = final_next(
        states,
        parameters
    )

    if DETAILS:

        print()
        print("Detaljna dijagnostika")
        print(f"CSV: {path.name}")
        print(f"Ukupno kola: {len(states)}")
        print(f"Trening kola: {train_end}")

        print(
            f"Validaciona kola: "
            f"{validation_end - train_end}"
        )

        print(
            f"Test kola: "
            f"{len(states) - validation_end}"
        )

        print(
            f"Zavrsni istorijski prelazi: "
            f"{len(states) - 1}"
        )

        print(
            f"Interferencija: "
            f"{parameters.interference:.6f}"
        )

        print(
            f"Dekoherencija: "
            f"{parameters.decoherence:.6f}"
        )

        print(
            f"Memorija: "
            f"{parameters.memory:.6f}"
        )

        print(
            f"NEXT koherencija: "
            f"{coherence:.8f}"
        )

        print(
            f"NEXT log P: "
            f"{log_probability:.10f}"
        )

        print(
            f"NEXT P u raspodeli sedmorki: "
            f"{math.exp(log_probability):.12e}"
        )

        print(
            f"Raspon faza: "
            f"{phases.min():.6f} - "
            f"{phases.max():.6f}"
        )

        print(
            f"Najduzi uzastopni niz: "
            f"{longest_run(prediction)}"
        )

    return Result(
        filename=path.name,
        parameters=parameters,
        validation_nll=validation_loss,
        test_nll=test_loss,
        validation_hits=validation_hits,
        test_hits=test_hits,
        prediction=prediction,
        log_probability=log_probability,
        probabilities=probabilities,
        phases=phases,
        coherence=coherence,
    )


# ============================================================
# 25. PROVERA ISTIH NEXT KOMBINACIJA
#
# Jednaki rezultati se ne menjaju vestacki.
# Proverava se da li se razlikuju naucene raspodele
# i relativne kvantne faze.
# ============================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.prediction != second.prediction:
            continue

        distribution_difference = float(
            np.max(
                np.abs(
                    first.probabilities
                    -
                    second.probabilities
                )
            )
        )

        phase_difference = float(
            np.max(
                np.abs(
                    first.phases
                    -
                    second.phases
                )
            )
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if (
            distribution_difference <= TOL
            and phase_difference <= TOL
        ):

            print(
                "Upozorenje: gotovo identicne raspodele i faze."
            )

        elif distribution_difference <= TOL:

            print(
                "Upozorenje: razlicite faze daju gotovo istu raspodelu."
            )

        else:

            print(
                "Razlicite raspodele imaju isti MAP maksimum."
            )

        if DETAILS:

            print(
                f"Razlika raspodela: "
                f"{distribution_difference:.12e}"
            )

            print(
                f"Razlika faza: "
                f"{phase_difference:.12e}"
            )


# ============================================================
# 26. KRATAK ISPIS
# ============================================================

def print_result(result):

    formatted_prediction = " ".join(
        f"{number:02d}"
        for number in result.prediction
    )

    print()
    print(result.filename)

    print(
        f"VALIDACIJA | "
        f"NLL {result.validation_nll:.6f} | "
        f"Pogodaka {result.validation_hits:.4f}"
    )

    print(
        f"TEST       | "
        f"NLL {result.test_nll:.6f} | "
        f"Pogodaka {result.test_hits:.4f}"
    )

    print(
        f"NEXT       | {formatted_prediction}"
    )


# ============================================================
# 27. MAIN
# ============================================================

def main():

    print("=" * 64)
    print("Quantum Wave-Particle Duality V1")
    print("Qiskit Density Matrix | Adaptive Decoherence")
    print("Quantum Interference | Exact MAP 7/39")
    print("=" * 64)

    # Ugradjene matematicke i kvantne provere.

    verify_quantum_physics()

    verify_decoder_exactly()

    if DETAILS:

        print("Provera kvantne evolucije: OK")
        print("Provera normalizacije: OK")
        print("Provera MAP maksimuma: OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_duplicate_predictions(
        results
    )

    print()
    print("=" * 64)


if __name__ == "__main__":

    main()



"""
================================================================
Quantum Wave-Particle Duality V1
Qiskit Density Matrix | Adaptive Decoherence
Quantum Interference | Exact MAP 7/39
================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.561769 | Pogodaka 1.3268
TEST       | NLL 16.547593 | Pogodaka 1.2630
NEXT       | 08 11 18 23 26 28 37

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.584343 | Pogodaka 1.2188
TEST       | NLL 16.548821 | Pogodaka 1.2361
NEXT       | 08 11 23 25 28 34 37

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.598892 | Pogodaka 1.1985
TEST       | NLL 16.554562 | Pogodaka 1.2595
NEXT       | 02 07 18 23 29 31 34

================================================================
"""



"""
Do gravitational waves show evidence of wave-particle duality?
All matter particles can act as waves, and massless light waves show particle-like behavior. Can gravitational waves also be particle-like?
But at a fundamental level, gravity may indeed be a quantum force: with a quantum gravity theory that remains undiscovered. Getting gravitational waves to interact in a particle-life fashion could bring about a new scientific revolution.
The world forever changed back in February of 2016, when the LIGO collaboration made arguably the biggest scientific announcement of the 21st century, altering our view of the Universe forever. From more than a billion light-years away, two massive black holes, of 36 and 29 solar masses, had inspiraled and merged. 

1 - All substance is divided into fermions (active, individual particles of energy) and bosons (passive, collective particles of matter).
2 - Only fermions have nature of "wave-particle duality".
3 - Bosons don't obey nature of "wave-particle duality".
4 - Massless quantum particles can be in potential, negative state.
5 - Quantum gravity theory = quantum energy + quantum matter.
6 - Gravitational waves. 

The Schwarzschild radius is a parameter to which any masses create waves. For example. "Accordingly, the Sun has a Schwarzschild radius of approximately 3.0 km (1.9 mi), whereas Earth's is approximately 9 mm (0.35 in) and the Moon's is approximately 0.1 mm (0.004 in)." 







Korisna ideja za NEXT je talasno-čestični dualizam kroz kvantnu koherenciju i dekoherenciju.
- Talasni deo predstavlja interferenciju amplituda istorijskih obrazaca.
- Čestični deo predstavlja diskretne ishode izvlačenja.
- Model iz istorije uči stepen koherencije koji najbolje predviđa naredno kolo.
- Qiskit simulacija direktno određuje prediktivnu raspodelu.
Posebnost metode je korišćenje matrice gustine i adaptivne dekoherencije.

Čestična priroda gravitacionih talasa još nije eksperimentalno potvrđena. 

V1 koristi kvantnu interferenciju, matricu gustine i adaptivnu dekoherenciju.
- Quantum deo — Qiskit amplitudama određuje verovatnoće uključivanja brojeva.
- Učenje — istorijski prelazi određuju faze, a hronološka validacija bira intenzitet interferencije i dekoherencije.
- Dekodiranje — dinamičko programiranje pronalazi najverovatniju dozvoljenu sedmorku.
- Izvršavanje — lokalna simulacija prilagođena M1 Pro sa 16 GB RAM-a.
Nema projekcije u matricu 7 x 39, Ridge regresije, klasifikatora ni slučajnog generisanja kombinacija.

Qiskit direktno formira izlazne verovatnoće za NEXT. 
Klasični deo uči istorijske veze, bira parametre i dekodira zajedničku raspodelu. 
"""
