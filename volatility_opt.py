import yfinance as yf
import numpy as np
import pandas as pd
import os
import requests
from bs4 import BeautifulSoup
import time
import json
from datetime import datetime
import tensorflow as tf

# Constants
TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_FREE_RATE = 0.02
CACHE_DIR = "cached"


def calculate_sharpe_ratio(
    annual_return, annual_volatility, risk_free_rate=DEFAULT_RISK_FREE_RATE
):
    """
    Calculate Sharpe ratio given return, volatility, and risk-free rate

    Args:
        annual_return (float): Annualized return
        annual_volatility (float): Annualized volatility (standard deviation)
        risk_free_rate (float): Risk-free rate (default: 2%)

    Returns:
        float: Sharpe ratio
    """
    if annual_volatility == 0:
        return 0.0
    return (annual_return - risk_free_rate) / annual_volatility




def fetch_stock_data(symbol, period="1y"):
    """
    Fetch historical stock data for a given symbol with caching

    Args:
        symbol (str): Stock symbol (e.g., 'AAPL', 'MSFT', 'GOOGL')
        period (str): Time period ('1y' for 1 year)

    Returns:
        pandas.DataFrame: Historical stock data or None if error
    """
    try:
        # Try to load from cache first
        if not os.path.exists(CACHE_DIR):
            os.makedirs(CACHE_DIR)

        cache_file = os.path.join(CACHE_DIR, f"{symbol}.csv")
        if os.path.exists(cache_file):
            try:
                data = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                if not data.empty:
                    return data
            except Exception:
                pass  # Continue to fetch if cache read fails

        # Fetch fresh data from Yahoo Finance
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)

        if data.empty:
            print(f"No data found for {symbol}")
            return None

        # Save to cache
        data.to_csv(cache_file)
        return data

    except Exception as e:
        print(f"Error fetching data for {symbol}: {e}")
        return None


def calculate_single_stock_metrics(stock_data, risk_free_rate=DEFAULT_RISK_FREE_RATE):
    """
    Calculate Sharpe ratio and annual return for a single stock

    Args:
        stock_data (pandas.DataFrame): Stock data with 'Close' column
        risk_free_rate (float): Risk-free rate (default: 2%)

    Returns:
        tuple: (annual_return, sharpe_ratio) or (None, None) if error
    """
    try:
        # Calculate daily returns
        daily_returns = stock_data["Close"].pct_change().dropna()

        # Calculate annualized metrics
        annual_return = daily_returns.mean() * TRADING_DAYS_PER_YEAR
        annual_volatility = daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

        # Calculate Sharpe ratio
        sharpe_ratio = calculate_sharpe_ratio(
            annual_return, annual_volatility, risk_free_rate
        )
        return annual_return, sharpe_ratio

    except Exception as e:
        print(f"Error calculating stock metrics: {e}")
        return None, None


def calculate_portfolio_metrics(
    stock_data_dict, weights, risk_free_rate=DEFAULT_RISK_FREE_RATE
):
    """
    Calculate portfolio return and Sharpe ratio

    Args:
        stock_data_dict (dict): Dictionary with stock symbols as keys and data as values
        weights (list): List of weights for each stock (must sum to 1.0)
        risk_free_rate (float): Risk-free rate (default: 2%)

    Returns:
        tuple: (portfolio_return, portfolio_sharpe) or (None, None) if error
    """
    try:
        # Validate inputs
        if len(stock_data_dict) != len(weights):
            print("Error: Number of stocks must match number of weights")
            return None, None

        if abs(sum(weights) - 1.0) > 0.001:
            print("Error: Weights must sum to 1.0")
            return None, None

        # Calculate daily returns for each stock
        symbols = list(stock_data_dict.keys())
        returns_dict = {}

        for symbol in symbols:
            returns_dict[symbol] = (
                stock_data_dict[symbol]["Close"].pct_change().dropna()
            )

        # Find common trading dates
        common_dates = set(returns_dict[symbols[0]].index)
        for symbol in symbols[1:]:
            common_dates = common_dates.intersection(set(returns_dict[symbol].index))

        if len(common_dates) < 30:
            print("Error: Insufficient overlapping data for portfolio calculation")
            return None, None

        # Create aligned returns dataframe
        aligned_returns_list = []
        for symbol in symbols:
            aligned_returns_list.append(returns_dict[symbol].loc[list(common_dates)])

        aligned_returns = pd.concat(aligned_returns_list, axis=1, keys=symbols)

        # Calculate portfolio returns
        portfolio_returns = pd.Series(0.0, index=aligned_returns.index)
        for i, symbol in enumerate(symbols):
            portfolio_returns += weights[i] * aligned_returns[symbol]

        # Calculate annualized metrics
        annual_return = portfolio_returns.mean() * TRADING_DAYS_PER_YEAR
        annual_volatility = portfolio_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

        # Calculate Sharpe ratio
        portfolio_sharpe = calculate_sharpe_ratio(
            annual_return, annual_volatility, risk_free_rate
        )

        return annual_return, portfolio_sharpe

    except Exception as e:
        print(f"Error calculating portfolio metrics: {e}")
        return None, None




def fetch_sp500_constituents():
    """
    Fetch current S&P 500 constituents from Wikipedia

    Returns:
        list: List of stock symbols in the S&P 500
    """
    try:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

        headers = {
            "User-Agent": "StockAnalysisBot/1.0 (Educational Purpose)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        }

        # Rate limiting
        time.sleep(1)
        response = requests.get(url, headers=headers, timeout=10)

        if response.status_code == 200:
            soup = BeautifulSoup(response.content, "html.parser")
            table = soup.find("table", {"id": "constituents"})

            if table:
                symbols = []
                rows = table.find_all("tr")[1:]  # Skip header

                for row in rows:
                    cells = row.find_all("td")
                    if len(cells) > 0:
                        symbol = cells[0].text.strip()
                        if symbol:
                            symbols.append(symbol)

                if symbols:
                    return sorted(symbols)

    except Exception as e:
        print(f"Error fetching S&P 500 stocks: {e}")

    # Fallback to minimal list
    fallback_symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    print(f"Using fallback list of {len(fallback_symbols)} stocks")
    return fallback_symbols


def save_optimization_results(
    filtered_stocks,
    optimized_weights,
    portfolio_ret,
    portfolio_sharpe,
    risk_free_rate=DEFAULT_RISK_FREE_RATE,
    sharpe_threshold=0,
    return_threshold=0,
):
    """
    Save optimization results to files

    Args:
        filtered_stocks (list): List of tuples (symbol, annual_return, sharpe)
        optimized_weights (list): Optimized portfolio weights
        portfolio_ret (float): Portfolio return
        portfolio_sharpe (float): Portfolio Sharpe ratio
        risk_free_rate (float): Risk-free rate used
        sharpe_threshold (float): Sharpe ratio threshold used
        return_threshold (float): Return threshold used
    """
    try:
        # Create results directory if it doesn't exist
        results_dir = "optimization_results"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)

        # Generate timestamp for unique filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 1. Save portfolio composition to CSV
        portfolio_df = pd.DataFrame(
            {
                "Symbol": [stock[0] for stock in filtered_stocks],
                "Weight": optimized_weights,
                "Annual_Return": [stock[1] for stock in filtered_stocks],
                "Sharpe_Ratio": [stock[2] for stock in filtered_stocks],
            }
        )

        portfolio_csv = os.path.join(
            results_dir, f"portfolio_composition_{timestamp}.csv"
        )
        portfolio_df.to_csv(portfolio_csv, index=False)

        # 2. Save optimization summary to JSON
        summary = {
            "timestamp": timestamp,
            "optimization_date": datetime.now().isoformat(),
            "parameters": {
                "risk_free_rate": risk_free_rate,
                "sharpe_threshold": sharpe_threshold,
                "return_threshold": return_threshold,
            },
            "portfolio_metrics": {
                "portfolio_return": float(portfolio_ret),
                "portfolio_sharpe": float(portfolio_sharpe),
                "number_of_stocks": len(filtered_stocks),
            },
            "stocks": [
                {
                    "symbol": stock[0],
                    "weight": float(weight),
                    "annual_return": float(stock[1]),
                    "sharpe_ratio": float(stock[2]),
                }
                for stock, weight in zip(filtered_stocks, optimized_weights)
            ],
        }

        summary_json = os.path.join(
            results_dir, f"optimization_summary_{timestamp}.json"
        )
        with open(summary_json, "w") as f:
            json.dump(summary, f, indent=2)

        # 3. Save a simple text report
        report_txt = os.path.join(results_dir, f"optimization_report_{timestamp}.txt")
        with open(report_txt, "w") as f:
            f.write("PORTFOLIO OPTIMIZATION RESULTS\n")
            f.write("=" * 50 + "\n\n")
            f.write(
                f"Optimization Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            f.write(f"Risk-Free Rate: {risk_free_rate:.2%}\n")
            f.write(f"Sharpe Threshold: {sharpe_threshold}\n")
            f.write(f"Return Threshold: {return_threshold:.1%}\n\n")

            f.write("PORTFOLIO METRICS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Portfolio Return: {portfolio_ret:.2%}\n")
            f.write(f"Portfolio Sharpe: {portfolio_sharpe:.4f}\n")
            f.write(f"Number of Stocks: {len(filtered_stocks)}\n\n")

            f.write("PORTFOLIO COMPOSITION\n")
            f.write("-" * 20 + "\n")
            f.write(f"{'Symbol':<8} {'Weight':<10} {'Return':<10} {'Sharpe':<10}\n")
            f.write("-" * 50 + "\n")

            for stock, weight in zip(filtered_stocks, optimized_weights):
                f.write(
                    f"{stock[0]:<8} {weight:<10.4f} {stock[1]:<10.2%} {stock[2]:<10.4f}\n"
                )

        print(f"\nOptimization results saved:")
        print(f"  Portfolio composition: {portfolio_csv}")
        print(f"  Summary (JSON): {summary_json}")
        print(f"  Report (TXT): {report_txt}")

    except Exception as e:
        print(f"Error saving optimization results: {e}")


def read_optimization_results(results_dir="optimization_results", latest_only=True):
    """
    Read and display saved optimization results

    Args:
        results_dir (str): Directory containing optimization results
        latest_only (bool): If True, only show the most recent results. If False, show all results

    Returns:
        dict: Dictionary containing the results data, or None if no results found
    """
    try:
        if not os.path.exists(results_dir):
            print(f"No optimization results directory found at '{results_dir}'")
            return None

        # Find all JSON files (summary files)
        json_files = [
            f
            for f in os.listdir(results_dir)
            if f.startswith("optimization_summary_") and f.endswith(".json")
        ]

        if not json_files:
            print(f"No optimization results found in '{results_dir}'")
            return None

        # Sort by timestamp (newest first)
        json_files.sort(reverse=True)

        if latest_only:
            files_to_process = [json_files[0]]
            print(f"Displaying latest optimization results:")
        else:
            files_to_process = json_files
            print(f"Displaying all optimization results ({len(json_files)} found):")

        print("=" * 80)

        results_data = {}

        for i, json_file in enumerate(files_to_process):
            json_path = os.path.join(results_dir, json_file)

            try:
                with open(json_path, "r") as f:
                    data = json.load(f)

                # Extract timestamp from filename for display
                timestamp = json_file.replace("optimization_summary_", "").replace(
                    ".json", ""
                )
                formatted_date = datetime.strptime(timestamp, "%Y%m%d_%H%M%S").strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                if not latest_only:
                    print(f"\n{i+1}. Optimization Run - {formatted_date}")
                    print("-" * 60)

                # Display parameters
                print(f"Parameters:")
                print(f"  Risk-Free Rate: {data['parameters']['risk_free_rate']:.2%}")
                print(f"  Sharpe Threshold: {data['parameters']['sharpe_threshold']}")
                print(
                    f"  Return Threshold: {data['parameters']['return_threshold']:.1%}"
                )

                # Display portfolio metrics
                print(f"\nPortfolio Performance:")
                print(
                    f"  Portfolio Return: {data['portfolio_metrics']['portfolio_return']:.2%}"
                )
                print(
                    f"  Portfolio Sharpe: {data['portfolio_metrics']['portfolio_sharpe']:.4f}"
                )
                print(
                    f"  Number of Stocks: {data['portfolio_metrics']['number_of_stocks']}"
                )

                # Display portfolio composition (only stocks with > 1% weight)
                print(f"\nPortfolio Composition (stocks with > 1% weight):")
                print(f"{'Symbol':<8} {'Weight':<10} {'Return':<10} {'Sharpe':<10}")
                print("-" * 50)

                significant_stocks = [stock for stock in data["stocks"] if stock['weight'] > 0.01]
                for stock in significant_stocks:
                    print(
                        f"{stock['symbol']:<8} {stock['weight']:<10.4f} {stock['annual_return']:<10.2%} {stock['sharpe_ratio']:<10.4f}"
                    )
                
                # Show summary of filtered out stocks
                filtered_out = [stock for stock in data["stocks"] if stock['weight'] <= 0.01]
                if filtered_out:
                    total_filtered_weight = sum(stock['weight'] for stock in filtered_out)
                    print(f"\nFiltered out {len(filtered_out)} stocks with ≤ 1% weight (total: {total_filtered_weight:.2%})")

                # Store data for return
                results_data[timestamp] = data

                if not latest_only and i < len(files_to_process) - 1:
                    print("\n" + "=" * 80)

            except Exception as e:
                print(f"Error reading {json_file}: {e}")
                continue

        print("\n" + "=" * 80)

        # Show available files
        print(f"\nAvailable result files in '{results_dir}':")
        csv_files = [
            f
            for f in os.listdir(results_dir)
            if f.startswith("portfolio_composition_") and f.endswith(".csv")
        ]
        txt_files = [
            f
            for f in os.listdir(results_dir)
            if f.startswith("optimization_report_") and f.endswith(".txt")
        ]

        print(f"  JSON summaries: {len(json_files)} files")
        print(f"  CSV compositions: {len(csv_files)} files")
        print(f"  TXT reports: {len(txt_files)} files")

        return results_data

    except Exception as e:
        print(f"Error reading optimization results: {e}")
        return None




def run_portfolio_optimization_high_vol():
    """
    Main portfolio optimization workflow with DIVERSIFIED HIGH VOLATILITY preference:
    0. Get list of stocks
    1. Get individual stock data
    2. Calculate individual stock volatilities
    3. No filtering - use all stocks
    4. Optimize portfolio weights to maximize individual volatility while minimizing portfolio volatility
    5. Display results
    """
    print("=" * 60)
    print("DIVERSIFIED HIGH VOLATILITY PORTFOLIO OPTIMIZATION WORKFLOW")
    print("=" * 60)

    # Configuration - Easy to adjust thresholds
    print(f"\nConfiguration:")
    print(f"  Objective: Maximize individual stock volatility - portfolio volatility")
    print(f"  Strategy: High individual volatility stocks with low portfolio volatility")
    print(f"  Risk-Free Rate: {DEFAULT_RISK_FREE_RATE:.1%}")
    print(f"  Learning Rate: 0.05, Steps: 500")

    # Step 0: Get the list of stocks
    print("\nStep 0: Getting S&P 500 stock list...")
    symbols = fetch_sp500_constituents()
    print(f"Retrieved {len(symbols)} stocks")

    # Step 1: Get individual stock data
    print("\nStep 1: Fetching stock data...")
    stock_data_dict = {}
    for i, symbol in enumerate(symbols, 1):
        if i % 50 == 0:  # Progress indicator every 50 stocks
            print(f"  Progress: {i}/{len(symbols)} stocks processed")

        data = fetch_stock_data(symbol)
        if data is not None:
            stock_data_dict[symbol] = data

    print(f"Successfully retrieved data for {len(stock_data_dict)} stocks")

    # Step 2: Calculate individual stock volatilities
    print("\nStep 2: Calculating individual stock volatilities...")
    stock_metrics = []
    for symbol, data in stock_data_dict.items():
        annual_return, sharpe = calculate_single_stock_metrics(data)
        if annual_return is not None and sharpe is not None:
            # Calculate individual stock volatility
            annual_volatility = data["Close"].pct_change().dropna().std() * np.sqrt(TRADING_DAYS_PER_YEAR)
            stock_metrics.append((symbol, annual_return, sharpe, annual_volatility))

    # Sort by individual volatility (highest first)
    stock_metrics.sort(key=lambda x: x[3], reverse=True)

    print(f"Calculated metrics for {len(stock_metrics)} stocks")
    print(f"Highest individual volatility: {stock_metrics[0][3]:.2%} ({stock_metrics[0][0]}) - Return: {stock_metrics[0][1]:.2%}")
    print(f"Lowest individual volatility: {stock_metrics[-1][3]:.2%} ({stock_metrics[-1][0]}) - Return: {stock_metrics[-1][1]:.2%}")

    # Step 3: No filtering - use all stocks
    print("\nStep 3: No filtering - using all stocks with data...")
    filtered_stocks = stock_metrics

    # Get filtered stock data
    filtered_symbols = [symbol for symbol, _, _, _ in filtered_stocks]
    filtered_stock_data = {
        symbol: stock_data_dict[symbol] for symbol in filtered_symbols
    }

    # Step 4: Optimize portfolio weights for diversified high volatility
    print(f"\nStep 4: Optimizing portfolio weights for DIVERSIFIED HIGH VOLATILITY...")
    initial_weights = [1.0 / len(filtered_stocks)] * len(
        filtered_stocks
    )  # Equal weights

    optimized_weights, best_objective = optimize_portfolio_weights_high_vol(
        filtered_stock_data, initial_weights
    )

    # Step 5: Show stocks and their weights
    print(f"\nStep 5: Portfolio Composition")
    print("-" * 60)
    print(f"{'Stock':<8} {'Weight':<10} {'Return':<10} {'Sharpe':<10} {'IndivVol':<10}")
    print("-" * 60)

    for i, (symbol, annual_return, sharpe, individual_vol) in enumerate(filtered_stocks):
        weight = optimized_weights[i]
        print(f"{symbol:<8} {weight:<10.4f} {annual_return:<10.2%} {sharpe:<10.4f} {individual_vol:<10.2%}")

    # Step 6: Show overall portfolio metrics
    print(f"\nStep 6: Portfolio Performance")
    print("-" * 50)

    # Calculate portfolio metrics
    portfolio_ret, portfolio_sharpe = calculate_portfolio_metrics(
        filtered_stock_data, optimized_weights
    )
    
    # Calculate weighted average of individual volatilities
    weighted_individual_vol = sum(weight * stock[3] for weight, stock in zip(optimized_weights, filtered_stocks))
    
    # Calculate portfolio volatility
    symbols = list(filtered_stock_data.keys())
    returns_series = [filtered_stock_data[s]["Close"].pct_change().dropna() for s in symbols]
    common_index = set(returns_series[0].index)
    for s in returns_series[1:]:
        common_index = common_index.intersection(set(s.index))
    common_index = sorted(list(common_index))
    aligned_returns_list = [s.loc[common_index] for s in returns_series]
    aligned_returns = pd.concat(aligned_returns_list, axis=1, keys=symbols)
    
    portfolio_returns = pd.Series(0.0, index=aligned_returns.index)
    for i, symbol in enumerate(symbols):
        portfolio_returns += optimized_weights[i] * aligned_returns[symbol]
    
    portfolio_vol = portfolio_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    print(f"Portfolio Return:              {portfolio_ret:.2%}")
    print(f"Portfolio Volatility:          {portfolio_vol:.2%}")
    print(f"Weighted Individual Vol:       {weighted_individual_vol:.2%}")
    print(f"Diversification Benefit:       {weighted_individual_vol - portfolio_vol:.2%}")
    print(f"Portfolio Sharpe:              {portfolio_sharpe:.4f}")
    print(f"Optimization Objective:        {best_objective:.6f}")
    print(f"Number of Stocks:              {len(filtered_stocks)}")
    print(f"Risk-Free Rate:                {DEFAULT_RISK_FREE_RATE:.2%}")

    # Step 7: Save optimization results
    print(f"\nStep 7: Saving optimization results...")
    save_optimization_results(
        [(s[0], s[1], s[2]) for s in filtered_stocks],  # Convert back to 3-tuple format
        optimized_weights,
        portfolio_ret,
        best_objective,  # Use objective value as the "sharpe" metric
        DEFAULT_RISK_FREE_RATE,
        0,  # No Sharpe threshold for diversified high vol
        0,  # No return threshold for diversified high vol
    )

    print("\n" + "=" * 60)
    print("DIVERSIFIED HIGH VOLATILITY OPTIMIZATION COMPLETE")
    print("=" * 60)




def optimize_portfolio_weights_high_vol(
    stock_data_dict,
    initial_weights,
    risk_free_rate=DEFAULT_RISK_FREE_RATE,
    learning_rate=0.05,
    steps=500,
):
    """
    Optimize portfolio weights to prioritize high-volatility stocks while keeping portfolio volatility low.
    
    Objective: maximize weighted sum of individual stock volatilities - portfolio volatility
    This rewards high individual stock volatility but penalizes high portfolio volatility (diversification benefit)

    Args:
        stock_data_dict (dict): Dictionary with stock symbols as keys and data as values
        initial_weights (list): Initial list of weights (used only for dimension)
        risk_free_rate (float): Risk-free rate (default: 2%)
        learning_rate (float): Adam optimizer learning rate
        steps (int): Number of optimization steps

    Returns:
        tuple: (optimized_weights, best_objective_value)
    """

    symbols = list(stock_data_dict.keys())
    returns_series = [stock_data_dict[s]["Close"].pct_change().dropna() for s in symbols]
    common_index = set(returns_series[0].index)
    for s in returns_series[1:]:
        common_index = common_index.intersection(set(s.index))
    if len(common_index) < 30:
        print("Error: Insufficient overlapping data for portfolio calculation")
        return initial_weights, 0.0
    common_index = sorted(list(common_index))
    returns_matrix = np.stack([s.loc[common_index].values for s in returns_series], axis=1)

    T = returns_matrix.shape[0]
    N = returns_matrix.shape[1]
    R = tf.constant(returns_matrix, dtype=tf.float32)

    # Calculate individual stock volatilities (annualized)
    individual_volatilities = []
    for s in returns_series:
        vol = s.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        individual_volatilities.append(vol)
    individual_vols = tf.constant(individual_volatilities, dtype=tf.float32)

    logits = tf.Variable(tf.zeros([N], dtype=tf.float32))
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    best_obj = -1e9
    best_weights = None
    eps = 1e-8

    for step in range(steps):
        with tf.GradientTape() as tape:
            w = tf.nn.softmax(logits)
            
            # Portfolio daily returns
            portfolio_daily = tf.squeeze(tf.linalg.matvec(R, w))
            
            # Portfolio volatility (annualized)
            portfolio_vol = tf.math.reduce_std(portfolio_daily) * tf.sqrt(tf.cast(TRADING_DAYS_PER_YEAR, tf.float32))
            
            # Weighted sum of individual volatilities
            weighted_individual_vols = tf.reduce_sum(w * individual_vols)
            
            # Objective: maximize (weighted individual vols - portfolio vol)
            # This rewards high individual stock volatility but penalizes high portfolio volatility
            objective = weighted_individual_vols - portfolio_vol
            loss = -objective
            
        grads = tape.gradient(loss, [logits])
        optimizer.apply_gradients(zip(grads, [logits]))

        current_obj = -float(loss.numpy())
        if current_obj > best_obj:
            best_obj = current_obj
            best_weights = tf.nn.softmax(logits).numpy()

        if (step + 1) % 100 == 0:
            print(f"Adam step {step + 1}/{steps} - Objective: {current_obj:.6f}")

    print(f"Final objective value: {best_obj:.6f}")
    return best_weights.tolist(), best_obj


if __name__ == "__main__":
    import sys

    # Check if user wants to read results instead of running optimization
    if len(sys.argv) > 1 and sys.argv[1].lower() in ["read", "results", "show"]:
        # Show all results if 'all' is specified
        show_all = len(sys.argv) > 2 and sys.argv[2].lower() == "all"
        read_optimization_results(latest_only=not show_all)
    else:
        # Run diversified high volatility optimization by default
        run_portfolio_optimization_high_vol()
