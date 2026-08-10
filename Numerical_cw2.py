import numpy as np

# Given parameters
L = 0.5                  # Length in meters
stiffness = 8000.0       # Stiffness N
mass_per_length = 2.0    # Mass per length kg/m
rpm = 3000.0             # Operating speed in RPM
f_op = rpm / 60.0        # Operating frequency in Hz

# List of interior node counts to evaluate
node_counts = [9, 49, 199]

print(f"Target Operating Frequency: {f_op:.2f} Hz\n")
print(f"{'Nodes (n)':<10} | {'Eigenvalue (lambda_1)':<22} | {'Nat. Freq (Hz)':<15} | {'Analyt. Err (%)':<15}")
print("-" * 70)

for n in node_counts:
    h = L / (n + 1)
    
    # Part (a): Assemble tridiagonal coefficient matrix A for y'' approx
    # Ay = lambda * y  -->  (y_i-1 - 2y_i + y_i+1) / h^2 = -lambda * y_i
    # Hence, matrix for -y'' is positive definite tridiagonal with 2/h^2 on diagonal and -1/h^2 on off-diagonals
    diag = 2.0 / (h ** 2)
    off_diag = -1.0 / (h ** 2)
    
    A = np.zeros((n, n))
    np.fill_diagonal(A, diag)
    np.indices((n, n))
    for i in range(n - 1):
        A[i, i + 1] = off_diag
        A[i + 1, i] = off_diag
        
    # Part (b): Compute eigenvalues of matrix A
    eigenvalues_A = np.linalg.eigvalsh(A)
    # Sort eigenvalues to get the smallest ones
    smallest_lambdas = np.sort(eigenvalues_A)[:3]
    
    # Convert smallest eigenvalue to natural frequency f = omega / (2 * pi)
    # Since lambda = (omega^2 * mass-per-length) / stiffness,
    # omega = sqrt(lambda * stiffness / mass_per_length)
    # f = omega / (2 * pi)
    omega = np.sqrt(smallest_lambdas[0] * stiffness / mass_per_length)
    f_natural = omega / (2.0 * np.pi)
    
    # Analytical lowest eigenvalue: lambda_1 = (1 * pi / L)^2
    lambda_analytical = (np.pi / L) ** 2
    percent_error = abs(smallest_lambdas[0] - lambda_analytical) / lambda_analytical * 100.0
    
    print(f"{n:<10} | {smallest_lambdas[0]:<22.4f} | {f_natural:<15.2f} | {percent_error:<15.4f}%")

# Part (c): Resonance Verdict Evaluation based on finest mesh model (n = 199)
h_finest = L / (199 + 1)
diag_f = 2.0 / (h_finest ** 2)
off_diag_f = -1.0 / (h_finest ** 2)
A_finest = np.zeros((199, 199))
np.fill_diagonal(A_finest, diag_f)
for i in range(198):
    A_finest[i, i + 1] = off_diag_f
    A_finest[i + 1, i] = off_diag_f
lambda_finest = np.sort(np.linalg.eigvalsh(A_finest))[0]
f_nat_finest = np.sqrt(lambda_finest * stiffness / mass_per_length) / (2.0 * np.pi)

lower_bound = f_op * 0.75
upper_bound = f_op * 1.25

print("\n" + "="*70)
print(f"Finest Model Natural Frequency: {f_nat_finest:.2f} Hz")
print(f"Resonance Threshold Range (±25% of {f_op:.2f} Hz): [{lower_bound:.2f} Hz, {upper_bound:.2f} Hz]")

if lower_bound <= f_nat_finest <= upper_bound:
    verdict = "FAIL"
else:
    verdict = "PASS"

print(f"RESONANCE VERDICT: {verdict}")
print("Implication: The naturaSl frequency lies outside the critical resonance window, ensuring that vibrational sensor data collected will remain free from resonance distortion and structurally reliable for model training.")
