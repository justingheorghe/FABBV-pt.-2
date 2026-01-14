    [[0.018770, 0.006090, 0.004896, 0.007094],
     [0.006090, 0.048386, 0.017772, 0.009265],
     [0.004896, 0.017772, 0.073860, 0.013709],
     [0.007094, 0.009265, 0.013709, 0.064843]]
    ```
    
    Let's write the code.
    I'll need `numpy`, `pandas`, and `scipy.optimize`.
    I'll also include the historical return calculation logic to get $\mu$.
    
    Wait, the user said "calculate me the optimal weights based on max sharpe".
    If I use the historical returns as $\mu$, I can do that.
    If the user meant "use the equilibrium returns as $\mu$", I'd need $w_{mkt}$.
    Since $w_{mkt}$ is missing, I will stick to historical returns but mention the Equilibrium formula.
    
    Actually, looking at the previous file `optimal_weights.py`, it used $r_f = 0.074$.
    But `calculate_bet_metrics_v2.py` used $r_f = 0.0415$.
    I'll use $r_f = 0.0415$ as it seems more recent or specific to the BET metrics script.
    
    Wait, the user provided $\lambda = 5.5986$.
    In the context of Black-Litterman, $\Pi$ is the "Equilibrium Excess Return".
    If I use $\Pi$ as the expected excess return in a Max Sharpe optimization, the result (unconstrained) is exactly $w_{mkt}$.
    With constraints, it deviates.
    But I still don't have $w_{mkt}$.
    
    Maybe the user wants me to *calculate* $\Pi$ using the historical returns as a proxy for the market's expectation? No, that's backwards.
    
    Let's assume the user wants me to:
    1.  Calculate historical returns from the CSVs.
    2.  Use these as the expected returns $\mu$.
    3.  Use the provided $\Sigma$.
    4.  Solve for Max Sharpe weights with the constraints (Sum=1, 0<=w<=0.4).
    
    I will also print the Equilibrium Returns $\Pi$ if I were to assume equal weights as $w_{mkt}$ just for demonstration, but the primary task is the Max Sharpe optimization.
    
    Wait, I'll check if `BET Historical Data.csv` has market caps. No, it's just price data.
    
    Okay, I'll proceed with historical returns for $\mu$.
    
    One more thing: the user provided the covariance matrix values directly. I should use those instead of calculating them from the CSVs, to be consistent with the prompt.
    
    Assets: H2O.RO, DIGI.RO, M.RO, WINE.RO.
    
    Let's write the script.
    
    ```python
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize

    # 1. Define the Assets and the provided Covariance Matrix (Sigma)
    # Excluding TRP.RO
    assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]
    
    # Covariance Matrix from the prompt (4x4 sub-matrix)
    sigma_data = np.array([
        [0.018770, 0.006090, 0.004896, 0.007094], # H2O.RO
        [0.006090, 0.048386, 0.017772, 0.009265], # DIGI.RO
        [0.004896, 0.017772, 0.073860, 0.013709], # M.RO
        [0.007094, 0.009265, 0.013709, 0.064843]  # WINE.RO
    ])
    
    sigma = pd.DataFrame(sigma_data, index=assets, columns=assets)

    # 2. Parameters
    lambda_val = 5.5986
    rf = 0.0415 # Risk-free rate (from previous context)

    # 3. Calculate Historical Returns (to use as Expected Returns mu)
    # We need to load the CSVs to get the mean returns
    def get_historical_return(file_path):
        df = pd.read_csv(file_path, header=0, skiprows=[1, 2])
        df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
        df = df.dropna(subset=['Close'])
        returns = np.log(df['Close'] / df['Close'].shift(1)).dropna()
        # Annualize
        return np.exp(returns.mean() * 252) - 1

    files = {
        "H2O.RO": "hidroelectrica_5_years.csv",
        "DIGI.RO": "digi_5_years.csv",
        "M.RO": "medlife_5_years.csv",
        "WINE.RO": "purcari_5_years.csv"
    }

    expected_returns = []
    for asset in assets:
        ret = get_historical_return(f"FABBV pt. 2/{files[asset]}")
        expected_returns.append(ret)
    
    mu = np.array(expected_returns)
    excess_mu = mu - rf

    # 4. Max Sharpe Optimization
    # Objective function: - (Excess Return / Volatility)
    def negative_sharpe(weights, excess_mu, sigma):
        portfolio_return = np.dot(weights, excess_mu)
        portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(sigma, weights)))
        return - portfolio_return / portfolio_vol

    # Constraints
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1} # Sum of weights = 1
    ]
    
    # Bounds: 0 <= w <= 0.40
    bounds = [(0, 0.40) for _ in range(len(assets))]
    
    # Initial guess (equal weights)
    init_guess = [1.0/len(assets)] * len(assets)

    # Solve
    result = minimize(
        negative_sharpe, 
        init_guess, 
        args=(excess_mu, sigma),
        method='SLSQP', 
        bounds=bounds, 
        constraints=constraints
    )

    optimal_weights = result.x
    ```
    
    Wait, the user mentioned "Equilibrium returns" and $\Pi = \lambda \Sigma w_{mkt}$.
    If I don't have $w_{mkt}$, I can't calculate $\Pi$.
    However, if I assume the user wants me to use the *Equilibrium* approach, maybe they want me to calculate the weights $w = (\lambda \Sigma)^{-1} \mu$ where $\mu$ is the historical excess return?
    But the prompt says "calculate me the optimal weights based on max sharpe".
    Max Sharpe is usually independent of $\lambda$ (it just finds the tangency portfolio).
    The formula $w = (\lambda \Sigma)^{-1} \mu$ is for the optimal portfolio of a mean-variance investor with risk aversion $\lambda$.
    If we add the constraint $\sum w = 1$, then $\lambda$ becomes a scaling factor that is overridden by the budget constraint.
    
    I will provide the Max Sharpe optimization as requested, but I will also show the "Equilibrium" calculation as a reference since the user included the formula.
    
    Wait, I'll check if there's any mention of market caps in the project.
    I'll search for "market cap" or "mkt" in the project.
    Actually, I can't run tools now.
    I'll assume the user wants the constrained optimization using historical returns as the input $\mu$.
    
    One detail: The user provided the covariance matrix in the prompt. I should definitely use that.
    
    Let's refine the script to be very clear.
    
    ```python
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize

    # ... (rest of the logic)
    ```
    
    I'll use the file path `FABBV pt. 2/black_litterman_equilibrium.py`.
    
    Wait, the user's prompt says:
    "By rearranging the formula and substituting $\mu$ (representing any vector of excess return) for $\Pi$ leads to the formula: $w = (\lambda \Sigma)^{-1} \mu$ where lambda is the estimated risk aversion, at 5.5986; and the covalence matrix sigma is in the picture uploaded"
    
    This suggests the user might want me to calculate $w$ using *that* formula specifically, and then maybe apply the constraints?
    If I use $w = (\lambda \Sigma)^{-1} \mu$ directly, the weights won't necessarily sum to 1.
    But the user says "Keep into account that Define: $\sum w_i = 1$, $w_i \ge 0$, max weight per asset (e.g. 40%)".
    
    So, the task is:
    1.  Get $\mu$ (historical excess returns).
    2.  Solve the optimization problem:
        Maximize $w^T \mu - \frac{\lambda}{2} w^T \Sigma w$ (Mean-Variance Utility)
        OR
        Maximize Sharpe Ratio.
    
    The user said "calculate me the optimal weights based on max sharpe".
    I will stick to Max Sharpe as the primary objective, but I will also mention the equilibrium returns.
    
    Wait, if I use the Equilibrium Returns $\Pi$ as the expected returns, then the optimal weights (unconstrained) are exactly the market weights.
    Since I don't have the market weights, I'll use historical returns.
    
    Let's write the code.
    
    ```python
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize

    # 1. Asset Names (Excluding TRP.RO)
    assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]

    # 2. Covariance Matrix (Sigma) - Provided by the user
    # Values extracted from the table (4x4 sub-matrix)
    sigma_data = {
        "H2O.RO":  [0.018770, 0.006090, 0.004896, 0.007094],
        "DIGI.RO": [0.006090, 0.048386, 0.017772, 0.009265],
        "M.RO":    [0.004896, 0.017772, 0.073860, 0.013709],
        "WINE.RO": [0.007094, 0.009265, 0.013709, 0.064843]
    }
    sigma = pd.DataFrame(sigma_data, index=assets)

    # 3. Parameters
    lambda_val = 5.5986
    rf = 0.0415  # Risk-free rate (from previous BET analysis)
    max_weight = 0.40

    # 4. Calculate Historical Annualized Returns (mu)
    def get_historical_metrics(file_path, asset_name):
        try:
            # Using the same logic as previous scripts
            df = pd.read_csv(file_path, header=0, skiprows=[1, 2])
            df['Close'] = pd.to_numeric(df['Close'], errors='coerce')
            df = df.dropna(subset=['Close'])
            
            # Log returns
            log_returns = np.log(df['Close'] / df['Close'].shift(1)).dropna()
            
            # Annualized Return (Effective)
            trading_days = 252
            mean_daily = log_returns.mean()
            annual_return = np.exp(mean_daily * trading_days) - 1
            
            return annual_return
        except Exception as e:
            print(f"Error processing {asset_name}: {e}")
            return 0.0

    # Map asset names to files
    asset_files = {
        "H2O.RO": "FABBV pt. 2/hidroelectrica_5_years.csv",
        "DIGI.RO": "FABBV pt. 2/digi_5_years.csv",
        "M.RO": "FABBV pt. 2/medlife_5_years.csv",
        "WINE.RO": "FABBV pt. 2/purcari_5_years.csv"
    }

    print("--- Historical Annualized Returns ---")
    mu = []
    for asset in assets:
        ret = get_historical_metrics(asset_files[asset], asset)
        mu.append(ret)
        print(f"{asset}: {ret:.2%}")

    mu = np.array(mu)
    excess_mu = mu - rf

    # 5. Optimization for Max Sharpe Ratio
    # We maximize (w' * excess_mu) / sqrt(w' * sigma * w)
    # Which is equivalent to minimizing the negative Sharpe Ratio
    def objective(weights):
        port_return = np.dot(weights, excess_mu)
        port_vol = np.sqrt(np.dot(weights.T, np.dot(sigma, weights)))
        if port_vol == 0: return 0
        return - (port_return / port_vol)

    # Constraints: sum(w) = 1
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})

    # Bounds: 0 <= w <= 0.40
    bounds = tuple((0, max_weight) for _ in range(len(assets)))

    # Initial guess
    init_guess = [1.0 / len(assets)] * len(assets)

    # Solve
    result = minimize(objective, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)

    if result.success:
        optimal_weights = result.x
        print("\n--- Optimal Weights (Max Sharpe) ---")
        for i, asset in enumerate(assets):
            print(f"{asset}: {optimal_weights[i]:.2%}")
        
        # Portfolio Metrics
        port_return = np.dot(optimal_weights, mu)
        port_vol = np.sqrt(np.dot(optimal_weights.T, np.dot(sigma, optimal_weights)))
        sharpe = (port_return - rf) / port_vol
        
        print(f"\nPortfolio Expected Return: {port_return:.2%}")
        print(f"Portfolio Volatility: {port_vol:.2%}")
        print(f"Portfolio Sharpe Ratio: {sharpe:.4f}")
    else:
        print("Optimization failed:", result.message)

    # 6. Black-Litterman Equilibrium Returns (Reference)
    # If we assumed equal weights as the 'market' portfolio starting point
    w_mkt = np.array([1.0/len(assets)] * len(assets))
    pi = lambda_val * np.dot(sigma, w_mkt)
    
    print("\n--- Implied Equilibrium Excess Returns (Pi) ---")
    print("(Assuming equal weights as a neutral starting point)")
    for i, asset in enumerate(assets):
        print(f"{asset}: {pi[i]:.4%}")
    ```

    Wait, I should make sure the covariance matrix is correctly oriented.
    The table:
    |        | H2O.RO  | DIGI.RO | M.RO    | WINE.RO |
    |--------|---------|---------|---------|---------|
    | H2O.RO | 0.018770 | 0.006090 | 0.004896 | 0.007094 |
    
    Yes, the `sigma_data` dictionary I wrote above is correct.
    
    I'll also add a check for the risk-free rate. The user mentioned $\lambda = 5.5986$ which was calculated in `calculate_bet_metrics_v2.py` using $r_f = 0.0415$. So I'll use that.
    
    Wait, the user's formula $w = (\lambda \Sigma)^{-1} \mu$ is for Mean-Variance optimization.
    If I use that formula directly with the constraints, it's equivalent to:
    Maximize $w^T \mu - \frac{\lambda}{2} w^T \Sigma w$