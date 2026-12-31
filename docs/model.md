# Model

This page summarizes the model of the paper and shows where each part is found in the code. The notation and the terms are those of the paper. The [notebooks](../notebooks) explain the same steps with examples.

## Symbols

| Symbol | Meaning | In the code |
|---|---|---|
| $z$, $\lambda$ | Link length and wavelength | `Parameters.length_m`, `wavelength_m` |
| $\sigma_R^2$, $C_n^2$ | Plane-wave Rytov variance and refractive-index structure parameter | `rytov`, `Parameters.structure_parameter` |
| $L_0$, $l_0$, $v$ | Outer and inner scale of the turbulence, transverse wind speed | `outer_scale_m`, `inner_scale_m`, `wind_m_s` |
| $\sigma_{\mathrm p}$ | Pointing error per axis (standard deviation) | `pointing_rad` |
| $N$, $m$, $n$ | Spatial modes at each station, Bell pairs and photons per channel use | 4, length of the last axis of `Comparison.delivered_pairs`, `photons` |
| $𝑯$, $\widehat{𝑯} _{\mathrm{Tx}}$, $\widehat{𝑯} _{\mathrm{Rx}}$ | Channel matrix and its estimates at Alice and Bob | `matrices[:, PHOTONS]`, and the matrices at the times `CSI_TX` and `CSI_RX` with the errors from `Devices` |
| $𝑼$, $𝑽$ | Unitary matrices of the singular value decomposition of $𝑯$, whose columns are the matched receive modes ($𝑼$) and transmit modes ($𝑽$) | [strategies.py](../src/qumimo_asm/strategies.py) |
| $\tau_k$, $\tau_{\min}$, $𝒜_{\mathrm{Tx}}$ | Transmissivity of a matched mode, threshold and set of transmit modes that carry a photon | `threshold`, `select_photons` |
| $ℰ$, $𝒩_{𝑯}$, $𝒟$ | Encoder, QuMIMO channel and decoder | [photons.py](../src/qumimo_asm/photons.py), [codes.py](../src/qumimo_asm/codes.py) |
| $𝒮_{\mathrm{er}}$ | Erasure check, i.e., check for exactly one photon in a mode | sets of kept modes in [photons.py](../src/qumimo_asm/photons.py) |
| $\Lambda_\tau$ | Qubit erasure channel | `choi.erasure_choi` |
| $\rho_{RA'}$, $J$ | State that Alice and Bob share after one channel use, and Choi operator | [choi.py](../src/qumimo_asm/choi.py) |
| $F_{\mathrm e}$ | Entanglement fidelity of all Bell pairs of a channel use | `measures.entanglement_fidelity` |
| $F_k$, $F_{\min}$, $P_{\mathrm{no}}$ | Bell-state fidelity, minimum fidelity of a service and non-outage probability | `measures.bell_state_fidelity`, `non_outage` |
| $ℛ$, $f$, $m_f$, $h_f$ | Aggregate rate, combination of erasure flags, number of Bell pairs that remain and entropy of their Bell states | `measures.two_way_rate` |
| $ℛ_{\mathrm{ph}}$ | Rate per photon | [section5.py](../scripts/section5.py) |
| $𝔼_{𝑯}[n]$ | Mean number of photons per channel use, limited by the photon budget | `strategies.rate_for_budget` |
| $G$ | Gain of ASM over the best other strategy | `strategies.gain` |
| $K$, $\phi_q$, $r_{0,q}$ | Propagation operator of a single photon, phase screen and Fried parameter of a slab | [link.py](../src/qumimo_asm/link.py), [optics.py](../src/qumimo_asm/optics.py) |
| $𝑾$ | Isometry of the link and its environment | `choi.isometry` |

ASM stands for adaptive spatial multiplexing, QuMIMO for quantum multiple-input multiple-output, CSI for channel state information, CPTP for completely positive and trace-preserving, LG for Laguerre–Gaussian, SISO for single-input single-output, Tx for transmitter (Alice) and Rx for receiver (Bob).

## Error recovery objective

In each channel use, Alice prepares $m$ Bell pairs in the state $|\Phi_m\rangle=|\Phi^+\rangle^{\otimes m}$ with $|\Phi^+\rangle=(|00\rangle+|11\rangle)/\sqrt2$, where $|0\rangle$ and $|1\rangle$ denote horizontal and vertical polarization. She keeps one photon of each pair and sends the qubits of the other photons to Bob. After one channel use, they share the state

```math
\rho_{RA'}=\bigl[\mathrm{id}_R\otimes(𝒟\circ 𝒩_{𝑯}\circ ℰ)\bigr]\bigl(|\Phi_m\rangle\langle\Phi_m|\bigr),
```

where $\mathrm{id}_R$ is the identity channel on the photons $R=R_1\cdots R_m$ that Alice keeps, and $A'=A'_1\cdots A'_m$ is the output of the decoder. The error recovery objective is

```math
\max_{ℰ,\,𝒟}\ 𝔼_{𝑯}\Bigl[F_{\mathrm e}\bigl(𝒟(\widehat{𝑯}_{\mathrm{Rx}})\circ 𝒩_{𝑯}\circ ℰ(\widehat{𝑯}_{\mathrm{Tx}})\bigr)\Bigr],
```

where $F_{\mathrm e}=\langle\Phi_m|\rho_{RA'}|\Phi_m\rangle$ is the entanglement fidelity [5], and the average is over the channel realizations. A hat denotes an estimate or a quantity that is calculated from it. Every strategy that distributes several Bell pairs is one choice of $m$, $ℰ$ and $𝒟$.

**Encoder.** Alice maps the $m$ qubits to the polarization of $n\ge m$ photons and sends the photons in $n$ orthogonal transmit modes, i.e., in columns of a unitary matrix that depends on the strategy. At most one photon is in each mode.

**QuMIMO channel.** The element $H_{ji}$ is the amplitude with which a photon sent in Alice's mode $i$ arrives in Bob's mode $j$. The same matrix applies to both polarizations. Light that Bob does not collect is lost, so that $𝑯^\dagger 𝑯\le 𝑰_N$, where $𝑰_N$ is the identity matrix. The channel $𝒩_{𝑯}$ is the pure-loss channel with this matrix and includes the interference between the photons.

**Decoder.** Bob applies a unitary matrix, which also depends on the strategy, to his receive modes. In each output mode in use, he keeps a single photon with its polarization and flags every other outcome as an erasure [11]. If Alice sends only one photon, he accepts it in any of his modes. Finally, he returns the flags to Alice.

## Performance measures

- **Entanglement fidelity** $F_{\mathrm e}$ of all $m$ Bell pairs together, which includes the loss. For this measure, Bob replaces each flagged qubit by one with random polarization. Figure 3c shows the mean for two Bell pairs.
- **Bell-state fidelity** $F_k=\langle\Phi^+|\rho_{R_kA'_k}|\Phi^+\rangle$ of the $k$-th Bell pair if Bob does not flag it. The mean fidelity in Figure 3a is the average over all Bell pairs that Bob keeps.
- **Non-outage probability** $P_{\mathrm{no}}=\frac1m\sum_k\Pr_{𝑯}[F_k\ge F_{\min}]$ with $F_{\min}=0.9$.
- **Aggregate rate** $ℛ=\sum_f\Pr(f)[m_f-h_f]_+$ in ebits per channel use with two-way classical communication, i.e., the rate of hashing [6] after Bob has reported his flags. One ebit is the entanglement of one Bell pair, and a negative $m_f-h_f$ counts as zero. The rate is evaluated for each channel realization and then averaged. This assumes that the error probabilities are known in each realization, which favors the strategies without CSI. The time for the pilot light, which the strategies with CSI need to estimate the channel, is not included.
- **Rate per photon** $ℛ_{\mathrm{ph}}=𝔼_{𝑯}[ℛ]/𝔼_{𝑯}[n]$ in ebits per photon, i.e., the mean aggregate rate divided by the mean number of transmitted photons. Figure 4b compares the aggregate rates for the same photon budget, i.e., for the same upper limit on the mean number of photons.
- **Gain** $G$, i.e., the relative increase of the mean aggregate rate of ASM compared with the other strategy that has the highest mean rate.

With one-way communication, Bob returns the CSI but not the flags. Each flagged pair then counts as a random Bell state with an entropy of two bits. For pairs without a code, the rate is evaluated for all pairs together and for each pair separately, and the sum over the single pairs is used if it is larger (`measures.one_way_rate`). The $[[4,2,2]]$ code and the symmetric subspace strategy, which are described [below](#transmission-strategies), have their own functions (`codes.code_one_way_rate` and `codes.symmetric_one_way_rate`).

## Matched modes

With perfect CSI, the stations know the singular value decomposition $𝑯=𝑼𝚺𝑽^\dagger$ with $𝚺=\mathrm{diag}(\sqrt{\tau_1},\ldots,\sqrt{\tau_N})$ and $1\ge\tau_1\ge\cdots\ge\tau_N\ge0$. The columns of $𝑽$ and $𝑼$ form pairs of transmit and receive modes, the matched modes. Different pairs do not couple to each other, as is known from classical optical communication [10]. If Alice applies $𝑽$ and Bob applies $𝑼^\dagger$ with ideal devices, the end-to-end channel matrix is $𝚺$, and the end-to-end channel is a product of independent erasure channels,

```math
𝒟\circ 𝒩_{𝑯}\circ ℰ=\bigotimes_{k\in 𝒜_{\mathrm{Tx}}}\Lambda_{\tau_k},\qquad
\Lambda_\tau(\rho)=\tau\rho+(1-\tau)\mathrm{Tr}(\rho)\,|e\rangle\langle e|,
```

where the erasure flag $|e\rangle$ is orthogonal to both polarization states of a photon. It follows that $F_k=1$ and $ℛ=\sum_{k\in 𝒜_{\mathrm{Tx}}}\tau_k$, which is the capacity of these erasure channels with two-way classical communication [7]. The entanglement fidelity is

```math
F_{\mathrm e}=\prod_{k\in 𝒜_{\mathrm{Tx}}}\left(\tau_k+\frac{1-\tau_k}{4}\right),
```

which is the highest value for one photon per Bell pair, each in its own matched mode. The tests confirm the factorization numerically for the complete Choi operator. They also confirm the values of $F_k$, $ℛ$ and $F_{\mathrm e}$.

ASM estimates these modes in each coherence block, during which the channel is approximately constant, and selects the modes $𝒜_{\mathrm{Tx}}=\lbrace k:\widehat\tau_k\ge\tau_{\min}\rbrace$, or only the strongest mode if no mode satisfies this condition.

## Transmission strategies

The strategies are grouped by the stations that use CSI to adapt their modes.

| Strategy | Name in the code | Encoder at Alice | Decoder at Bob | CSI | $n$ |
|---|---|---|---|---|---|
| SISO | `siso` | Single beam | All collected light | None | 1 |
| Fixed modes | `fixed` | LG modes | LG modes | None | 1–4 |
| $[[4,2,2]]$ code | `code` | Code, LG modes | LG modes, correction | None | 4 |
| Symmetric subspace | `symmetric` | Dicke states, LG modes | Total photon count | None | 1–4 |
| Tx precoding | `tx` | Transformation $\widehat{𝑽}\widehat{𝑼}^\dagger$ | LG modes | Alice | 1–4 |
| Rx combining | `rx` | LG modes | Transformation $\widehat{𝑽}\widehat{𝑼}^\dagger$ | Bob | 1–4 |
| ASM | `asm` | Transformation $\widehat{𝑽}$ | Transformation $\widehat{𝑼}^\dagger$ | Both | 1–4 |
| General CPTP maps | `general` | Any CPTP map | Any CPTP map | Both | 2 |

- Tx precoding, Rx combining and ASM use the modes and the number of photons $n$ that maximize the predicted aggregate rate minus $n\tau_{\min}$ ebits. The threshold $\tau_{\min}$ with the highest mean rate is used. With one photon, Tx precoding uses the strongest matched mode, since Bob accepts this photon in any of his modes. With several photons, the transformation $\widehat{𝑽}\widehat{𝑼}^\dagger$ of Tx precoding and Rx combining, i.e., the inverse of the unitary matrix that is closest to the estimate, is calculated only from the modes in use. With Rx combining, Bob selects the modes from his first estimate, because he has to report the choice to Alice before the transmission. This estimate is as old as the CSI that Alice uses for Tx precoding and ASM.
- The strategies without CSI use the same modes in all blocks, namely those with the highest mean rate. For the entanglement fidelity in Figure 3c, the two fixed modes with the highest mean $F_{\mathrm e}$ are used.
- In the symmetric subspace strategy, a maximally entangled state of dimension $n+1$ replaces the Bell pairs. The polarization state of its $n$ photons lies in the symmetric subspace, which is spanned by the Dicke states, i.e., the equal superpositions of all polarization states with a given number of photons in $|1\rangle$. These states do not change if photons exchange their modes. Bob therefore counts the photons in all modes together. If $s$ of the $n$ photons are lost, Alice and Bob can distill $\log_2[(n+1)/(s+1)]$ ebits by hashing with messages from Bob [9].
- The $[[4,2,2]]$ code corrects one flagged erasure [8]. Bob flags both Bell pairs if he finds errors that the code cannot correct. For the aggregate rate, Bob also returns the syndrome, and the sum over $f$ includes the syndromes. The rate assumes the same random Pauli operations at both stations on each of the four photons (`code_two_way_rate`), whereas the fidelities in Figure 3 are calculated without them (`logical_probabilities`).
- For a given photon budget (Figure 4b), a strategy can alternate between two settings, each with a given threshold or a fixed number of photons, including zero. The function `rate_for_budget` finds the combination with the highest mean aggregate rate. The alternation does not depend on the channel realization, but within each setting, the strategies with CSI still adapt to the estimated channel.
- The general CPTP maps are a benchmark for the entanglement fidelity in Figure 3c. They are not part of the gain $G$.

## General CPTP maps

ASM encodes each qubit in the polarization of one photon. In Figure 3c, we compare it with more general operations. Alice maps two qubits to two photons in four spatial modes by any CPTP map, and Bob applies any CPTP map to the modes that he receives. The photons may occupy the same mode, and their spatial modes and polarizations may be entangled. With perfect CSI, both stations use the matched modes, so that the highest entanglement fidelity depends only on the transmissivities.

**Alternating optimization.** The module [general_maps.py](../src/qumimo_asm/general_maps.py) updates the encoder for a fixed decoder and the decoder for a fixed encoder until the entanglement fidelity converges [12]. No update decreases the fidelity, but the result can depend on the initialization. The optimization therefore starts from 16 random encoders for each number of Kraus operators (one, two and four). The highest fidelity of these runs is a lower bound on the optimum.

**Upper bound.** The package [upper_bound](../src/qumimo_asm/upper_bound) solves a semidefinite relaxation of the joint optimization [13, 14]. The result is an upper bound for any encoder that sends two photons and any decoder. The relaxation replaces products of the Choi operators of the encoder and the decoder, in which one of them occurs twice, by operators that satisfy necessary linear and positivity conditions. It uses two properties of the problem:

- Encoders with at most four Kraus operators are sufficient, since the entanglement fidelity is linear in the encoder and every extreme CPTP map with two input qubits satisfies this condition. This limit makes one of the positivity conditions stronger and can thus lower the bound.
- The optimum cannot decrease if the two smallest transmissivities are increased to the second largest one, $\tau_2$, because Bob can add loss. The channel then has more symmetries, which reduce the number of variables.

At each Rytov variance in Figure 3c, the two bounds on the mean entanglement fidelity differ by less than 0.01.

## Imperfect CSI and mode devices

The age of the CSI is part of the simulated channel matrices. The class [`Devices`](../src/qumimo_asm/strategies.py) adds the phase errors of the pilots and the imperfections of the devices that transform the modes (mode devices).

- **Age.** The channel matrix is simulated at three times, when Alice's CSI is measured (`CSI_TX`), when Bob's CSI is measured (`CSI_RX`) and when the photons arrive (`PHOTONS`). Between these times, the phase screens move with the wind (frozen flow), and the pointing error drifts by $\sigma_{\mathrm p}/15$ per 0.05 ms in a random direction, which is independent for the two intervals. Both intervals have the length `Parameters.csi_age_s`, so that Alice's CSI is twice as old as Bob's.
- **Phase error.** Alice sends known pilot light in one mode at a time, and Bob measures one column of the channel matrix with each pilot. Each pilot has a random phase error.
- **Crosstalk of the devices.** The crosstalk of each mode device is a random unitary matrix close to the identity. This matrix changes with every new setting of the device. For ASM, Bob estimates the product $𝑯\widehat{𝑽}$ with new pilots, and $\widehat{𝑼}$ is the unitary matrix that is closest to this estimate, calculated only from the modes in use. The new pilots pass Alice's device in the same setting as the photons, so that the estimate includes its crosstalk. In Sections 5.3 and 5.4 of the paper, Bob also uses 66 receive modes, which contain approximately all light in his telescope. The crosstalk then acts only among his four output modes.
- **Loss of the devices.** ASM uses two devices, Tx precoding and Rx combining use one, and the other strategies use none.

Rates are averaged over four random crosstalk matrices of Bob's device during the estimation. The Bell-state fidelities, the non-outage probabilities and the comparisons in Section 8.3 use one of them. The entanglement fidelities in Figure 3c are calculated with perfect CSI and ideal devices.

## Channel matrix of the link

The propagation operator $K$ of a single photon follows from the split-step beam propagation method [1, 2]. The code assumes a horizontal link, i.e., a constant $C_n^2$ along the path, and telescopes with the same diameter. The strength of the turbulence is given by the plane-wave Rytov variance $\sigma_R^2=1.23 C_n^2(2\pi/\lambda)^{7/6}z^{11/6}$. The path is divided into slabs of equal length, each with one phase screen $\phi_q$ in its center. The screens are Gaussian random fields with the modified von Kármán spectrum and the Fried parameter $r_{0,q}$ of the slab. Three levels of subharmonics add the lowest spatial frequencies [3, 4]. The telescopes track a beacon from the other station with a Gaussian pointing error. They correct the direction at the time of Alice's CSI (`CSI_TX`) and keep it until the photons arrive. Absorption and scattering in the air are not included. They only multiply $K$ by a constant factor if they are uniform across the beam and Bob collects no scattered light. Background light is neglected.

The transmit modes $u_i^{\mathrm{Tx}}$ are LG modes that are focused on the receiver and orthonormalized in Alice's telescope. The receive modes $u_j^{\mathrm{Rx}}$ are the transmit modes after propagation without turbulence, orthonormalized in Bob's telescope. The matrix elements are $H_{ji}=\langle u_j^{\mathrm{Rx}}|K|u_i^{\mathrm{Tx}}\rangle$. The SISO beam is the superposition of the six lowest LG modes that has the highest transmissivity without turbulence.

## Choi operator

The matrix $𝑯$ is extended to the isometry $𝑾$ by the block $𝑳=(𝑰_N-𝑯^\dagger 𝑯)^{1/2}$ for the lost light. The second quantization of $𝑾\otimes 𝑰_2$, where $𝑰_2$ acts on the polarization, describes several photons. Its elements are normalized matrix permanents. Tracing out the lost light gives $𝒩_{𝑯}$. The Choi operator of the end-to-end channel satisfies

```math
J=2^m\rho_{RA'},\qquad J\ge0,\qquad \mathrm{Tr}_{A'}J=𝑰_{2^m}.
```

With one qubit per photon, the rates and fidelities need only the joint probabilities of the erasure flags and of the Bell states of the remaining pairs. The function `photons.pair_probabilities` calculates them directly from permanents. The tests compare them with the complete Choi operator and with an independent calculation in Fock space ([fock.py](../src/qumimo_asm/fock.py)).

## Conventions in the code

- A channel matrix has the receive mode in the row and the transmit mode in the column. Stored arrays have the axes realization, time, receive mode and transmit mode.
- The four LG modes have the order $(p,\ell)=(0,0),(0,-1),(0,+1),(1,0)$, where $p$ is the radial and $\ell$ the azimuthal index. In the code, the modes are numbered from 0.
- The Bell states have the order $\Phi^+,\Phi^-,\Psi^+,\Psi^-$.
- The Choi operator acts on the reference qubits $R_1,\ldots,R_m$ followed by the outputs $A'_1,\ldots,A'_m$. Each output has the levels 0, 1 and $e$.
- The parameters are in SI units, except for losses and crosstalk in dB. Their names show the unit, for example `length_m`, `pointing_rad` and `device_loss_db`.

## References

1. S. Tariq, J. ur Rehman and S. Chatzinotas, [QuMIMO Diversity over Discrete-Variable Free-Space Optical Channels](https://doi.org/10.48550/arXiv.2508.07344), arXiv:2508.07344 (2025).
2. N. Zaunders and T. C. Ralph, [Entanglement distribution via satellite: An evaluation of competing protocols assuming realistic free-space optical channels](https://doi.org/10.1103/p6lj-1d8q), Phys. Rev. A 113, 012625 (2026).
3. R. G. Lane, A. Glindemann and J. C. Dainty, [Simulation of a Kolmogorov phase screen](https://doi.org/10.1088/0959-7174/2/3/003), Waves Random Media 2, 209 (1992).
4. E. M. Johansson and D. T. Gavel, [Simulation of stellar speckle imaging](https://doi.org/10.1117/12.177254), Proc. SPIE 2200, 372 (1994).
5. B. Schumacher, [Sending entanglement through noisy quantum channels](https://doi.org/10.1103/PhysRevA.54.2614), Phys. Rev. A 54, 2614 (1996).
6. C. H. Bennett, D. P. DiVincenzo, J. A. Smolin and W. K. Wootters, [Mixed-state entanglement and quantum error correction](https://doi.org/10.1103/PhysRevA.54.3824), Phys. Rev. A 54, 3824 (1996).
7. C. H. Bennett, D. P. DiVincenzo and J. A. Smolin, [Capacities of quantum erasure channels](https://doi.org/10.1103/PhysRevLett.78.3217), Phys. Rev. Lett. 78, 3217 (1997).
8. M. Grassl, Th. Beth and T. Pellizzari, [Codes for the quantum erasure channel](https://doi.org/10.1103/PhysRevA.56.33), Phys. Rev. A 56, 33 (1997).
9. I. Devetak and A. Winter, [Distillation of secret key and entanglement from quantum states](https://doi.org/10.1098/rspa.2004.1372), Proc. R. Soc. A 461, 207 (2005).
10. K. Pang et al., [Experimental mitigation of the effects of the limited size aperture or misalignment by singular-value-decomposition-based beam orthogonalization in a free-space optical link using Laguerre–Gaussian modes](https://doi.org/10.1364/OL.405399), Opt. Lett. 45, 6310 (2020).
11. H. Peng, S. Koudia, S. Oktay, M. Bayraktar and S. Chatzinotas, [Quantum MIMO Channel Modeling in Turbulent Free-Space Optical Links](https://doi.org/10.48550/arXiv.2604.06931), arXiv:2604.06931 (2026).
12. M. Reimpell and R. F. Werner, [Iterative Optimization of Quantum Error Correcting Codes](https://doi.org/10.1103/PhysRevLett.94.080501), Phys. Rev. Lett. 94, 080501 (2005).
13. D. Leung and W. Matthews, [On the Power of PPT-Preserving and Non-Signalling Codes](https://doi.org/10.1109/TIT.2015.2439953), IEEE Trans. Inf. Theory 61, 4486 (2015).
14. M. Berta, F. Borderi, O. Fawzi and V. B. Scholz, [Semidefinite programming hierarchies for constrained bilinear optimization](https://doi.org/10.1007/s10107-021-01650-1), Math. Program. 194, 781 (2022).
