# Micro-EDM Optimization via Machine Learning & Metaheuristics
**Mechatronics Engineering | Precision Manufacturing & AI**

This project focuses on modeling and optimizing the Micro-Electrical Discharge Machining (Micro-EDM) process. It involves training an **Artificial Neural Network (ANN)** to predict machining outcomes and implementing three different optimization algorithms (**GA, PSO, TLBO**) to identify the most efficient parameters.

### Full Technical Presentation
[**View on Canva**](https://canva.link/tu0y9d6nkaxhzk4)

### 1. Neural Network Modeling (ANN)
To model the complex, non-linear relationship between inputs (Capacitance, Voltage, etc.) and outputs (Machining Time, Overcut, Taper Angle), I developed a custom training pipeline in MATLAB.

**Key Technical Features:**
* **Data Preprocessing:** Implemented **Log-Transformation** on Capacitance and Machining Time to normalize skewed data, followed by `mapminmax` scaling.
* **Architecture:** Utilized a `fitnet` (Function Fitting Neural Network) with **Bayesian Regularization (`trainbr`)** to ensure robust generalization on a small experimental dataset.
* **Automated Model Selection:** Designed a training loop (50 iterations) that automatically saves the "Best Overall" model based on the lowest **Average Prediction Error (APE)**.

### 2. Validation & Performance Tracking
The system doesn't just predict; it validates. The code includes:
* **Scatter Analysis:** Automated 1-to-1 Actual vs. Predicted plots.
* **Performance Filtering:** A logic gate to verify if the model meets the industrial requirement of **<20% APE**.
* **Data Export:** Automated Excel export for all training/testing results and scatter data for further statistical analysis.

### 3. Multi-Algorithm Optimization & Benchmarking
After training the ANN to act as a "Digital Twin" of the Micro-EDM process, I implemented three distinct metaheuristic frameworks to find the global optimal machining parameters. 

Each algorithm was customized to handle **Discrete Machine Constraints** (Capacitance/Voltage steps) and **Continuous Variables** (Feed Rate/RPM) simultaneously.

#### **A. Genetic Algorithm (GA)**
* **Approach:** Evolution-based search using `intCon` (Integer Constraints).
* **Feature:** Utilized a **Stochastic Uniform** selection process to maintain population diversity, ensuring the model doesn't get stuck in local optima during Titanium/Stainless Steel cases.

#### **B. Particle Swarm Optimization (PSO)**
* **Approach:** Social-behavioral modeling.
* **Feature:** Implemented **Continuous-to-Discrete Mapping** by using a "Clamped Rounding" technique ($0.5$ to $3.5$ bounds). This allowed the continuous swarm to effectively search a discrete hardware space.

#### **C. Teaching-Learning-Based Optimization (TLBO)**
* **Approach:** Teacher-Student influence (No algorithm-specific parameters needed).
* **Feature:** * **Teacher Phase:** Uses the current best solution to shift the mean of the entire "class" (population).
    * **Learner Phase:** Peer-to-peer interaction to expand the search space.
    * **Early Exit Logic:** Integrated a **Stall Detection** counter ($20$ generations) to terminate the search once convergence ($1e-6$ tolerance) is reached, saving computational time.

### The Balanced Fitness Function (The "Industry" Logic)
To ensure the optimization was practically useful, I designed a **Weighted Multi-Objective Fitness Function**:

$$f = (w_{MT} \cdot \frac{MT}{MT_{ref}}) + (w_{OC} \cdot \frac{OC}{OC_{ref}}) + (w_{TA} \cdot \frac{TA}{TA_{ref}})$$

* **Prioritization:** Set $w_{MT} = 0.50$ (50% weight) to focus on **Machining Time reduction**, while assigning 25% each to Overcut (OC) and Taper Angle (TA).
* **Normalization:** All outputs are divided by their **Median Reference Values** ($MT_{ref}=928.33, etc.$) to prevent one unit (e.g., seconds) from dominating another (e.g., degrees).
* **Safety Logic:** Incorporated a **Penalty Value ($999$)** to instantly discard any non-physical results (negative angles or impossible times).
