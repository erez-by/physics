import numpy as np
import random
import matplotlib.pyplot as plt

def get_random_lattice(L):
    """
    Generate a random lattice of size L x L with values -1 or 1.
    
    Parameters:
    L (int): Size of the lattice (L x L).
    
    Returns:
    np.ndarray: A 2D array representing the random lattice.
    """
    return np.random.choice([-1, 1], size=(L, L))


def find_neighbors(i, j, L):
    
    return [(i, (j+1)%L), (i, (j-1)%L), ((i+1)%L, j), ((i-1)%L, j)]

def metropolin_MC(L,J,T,n_therm , n_measure):
    """
    Perform the Metropolis Monte Carlo simulation for the Ising model.
    
    Parameters:
    L (int): Size of the lattice (L x L).
    J (float): Interaction strength.
    T (float): Temperature.
    n_therm (int): Number of thermalization steps.
    n_measure (int): Number of measurement steps.

    Returns:
    np.ndarray: The final state of the lattice after simulation.
    np.ndarray: The sampled magnetizations.
    """
    lattice = get_random_lattice(L)
    N = L**2

    def sweep():
        for _ in range(N):
            #pick a random site
            i = random.randint(0,L-1)
            j = random.randint(0,L-1)

            neighbors = find_neighbors(i, j, L)

            dE = 2 * J * lattice[i,j] * sum(lattice[x,y] for x,y in neighbors)

            if dE < 0 or random.random() < np.exp(-dE/T):
                lattice[i,j] *= -1  # Flip the spin
        return lattice

    #1. Thermalization
    for _ in range(n_therm):
        sweep()

    #2. Measurement
    M_sampled = []
    for _ in range(n_measure):
        sweep()
        M_sampled.append(np.sum(lattice)/N)

    return lattice, np.array(M_sampled)



def Wolff_MC(L,J,T,n_therm , n_measure):
    """
    Perform the Wolff Monte Carlo simulation for the Ising model.
    
    Parameters:
    L (int): Size of the lattice (L x L).
    J (float): Interaction strength.
    T (float): Temperature.
    n_therm (int): Number of thermalization steps.
    n_measure (int): Number of measurement steps.

    Returns:
    np.ndarray: The final state of the lattice after simulation.
    """
    lattice = get_random_lattice(L)
    N = L**2
    P_add = 1 - np.exp(-2*J/T)  # constant, compute once

    def sweep():
        # One Wolff step = build and flip ONE cluster
        #pick a random seed site
        i = random.randint(0,L-1)
        j = random.randint(0,L-1)

        cluster = {(i,j)}
        visited = [(i,j)]
        while visited:
            x,y = visited.pop()
            for nx ,ny in find_neighbors(x,y,L):
                if (nx,ny) not in cluster and lattice[nx,ny] == lattice[x,y]:
                    if random.random() < P_add:
                        cluster.add((nx,ny))
                        visited.append((nx,ny))

        for x,y in cluster:
            lattice[x,y] *= -1  # Flip the spins in the cluster

        return  len(cluster)

    def full_sweep():
        # One full sweep = N spins flipped on average
        n_flipped = 0
        while n_flipped < N:
            n_flipped += sweep()
        return lattice

    #1. Thermalization
    for _ in range(n_therm):
        full_sweep()

    #2. Measurement
    M_sampled = []
    for _ in range(n_measure):
        full_sweep()
        M_sampled.append(np.sum(lattice)/N)

    return lattice, np.array(M_sampled)


def plot_magnetization(M_sampled, T, method):
    """
    Plot the magnetization as a function of Monte Carlo steps.
    
    Parameters:
    M_sampled (np.ndarray): Array of sampled magnetizations.
    T (float): Temperature.
    method (str): The Monte Carlo method used ('Metropolis' or 'Wolff').
    """
    plt.figure(figsize=(10, 6))
    plt.plot(M_sampled, label=f'Magnetization at T={T}', color='blue')
    plt.title(f'Magnetization vs. Monte Carlo Steps ({method} Method)')
    plt.xlabel('Monte Carlo Steps')
    plt.ylabel('Magnetization')
    plt.axhline(0, color='red', linestyle='--', label='Zero Magnetization')
    plt.legend()
    plt.grid()
    plt.show()

def plot_lattice(lattice, T, method):
    """
    Plot the final state of the lattice.
    
    Parameters:
    lattice (np.ndarray): The final state of the lattice.
    T (float): Temperature.
    method (str): The Monte Carlo method used ('Metropolis' or 'Wolff').
    """
    plt.figure(figsize=(6, 6))
    plt.imshow(lattice, cmap = 'binary', interpolation='nearest')
    plt.title(f'Final Lattice State at T={T} ({method} Method)')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.axis('off')
    plt.show()

def main():
    L = 100  # Size of the lattice
    J = 1.0  # Interaction strength
    T = 2.0  # Temperature (T_c ~ 2.269; T > T_c gives a disordered lattice)
    lattice, M_sampled = metropolin_MC(L, J, T, n_therm=1000, n_measure=5000)
    plot_magnetization(M_sampled, T, method='Metropolis')
    plot_lattice(lattice, T, method='Metropolis')


if __name__ == "__main__":
    main()