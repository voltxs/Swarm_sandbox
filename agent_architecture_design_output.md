```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Ce script fournit une base pour explorer une stratégie de trading algorithmique
# visant à maximiser le profit sur la paire BTC/USDC.
# Il implémente une stratégie simple de croisement de moyennes mobiles (SMA)
# et un moteur de backtesting pour évaluer sa performance sur des données historiques.

# --- 1. Génération de Données Fictives (À remplacer par des données réelles pour une utilisation concrète) ---
# Pour simuler des données BTC/USDC, nous allons créer un DataFrame avec des prix et des volumes.
def generate_dummy_data(start_date, periods, initial_price):
    """
    Génère des données de prix BTC/USDC fictives pour le backtesting.
    """
    dates = pd.date_range(start=start_date, periods=periods, freq='D')
    # Simuler le mouvement des prix avec une certaine volatilité
    prices = np.cumprod(1 + np.random.normal(0, 0.01, periods)) * initial_price
    volume = np.random.randint(1000, 10000, periods)

    df = pd.DataFrame({
        'Date': dates,
        'Open': prices * (1 - np.random.uniform(-0.005, 0.005, periods)), # Légère variation par rapport au prix de clôture
        'High': prices * (1 + np.random.uniform(0.005, 0.01, periods)),
        'Low': prices * (1 - np.random.uniform(0.005, 0.01, periods)),
        'Close': prices,
        'Volume': volume
    })
    df.set_index('Date', inplace=True)
    return df

# Pour une utilisation réelle, chargez vos données historiques comme ceci (par exemple, depuis un fichier CSV) :
# df = pd.read_csv('BTC_USDC_historical_data.csv', index_col='Date', parse_dates=True)
# Assurez-vous que votre CSV contient au minimum une colonne 'Close'.

# Génération d'un an de données fictives quotidiennes, commençant à 40 000 $
df = generate_dummy_data('2022-01-01', 365, 40000)

print("--- Échantillon de Données Fictives Générées ---")
print(df.head())
print("\n")

# --- 2. Définition de la Stratégie de Trading: Croisement de Moyennes Mobiles Simples (SMA Crossover) ---
def apply_sma_crossover_strategy(df, short_window=20, long_window=50):
    """
    Applique une stratégie de croisement de Moyennes Mobiles Simples (SMA).
    Achète lorsque la SMA courte croise au-dessus de la SMA longue.
    Vend lorsque la SMA courte croise en dessous de la SMA longue.
    """
    # Calcul des moyennes mobiles
    df['SMA_Short'] = df['Close'].rolling(window=short_window).mean()
    df['SMA_Long'] = df['Close'].rolling(window=long_window).mean()

    # Générer les signaux de trading
    df['Signal'] = 0.0
    # Acheter (1.0) si SMA courte > SMA longue, sinon tenir (0.0)
    # Nous commençons après la période de la SMA longue pour avoir des données valides
    df['Signal'][long_window:] = np.where(df['SMA_Short'][long_window:] > df['SMA_Long'][long_window:], 1.0, 0.0)
    # La colonne 'Position' capture les changements de signal: 1 pour achat, -1 pour vente, 0 pour maintien
    df['Position'] = df['Signal'].diff()

    return df

df_strategy = apply_sma_crossover_strategy(df.copy())

print("--- Données avec Signaux de Stratégie (Échantillon) ---")
print(df_strategy[['Close', 'SMA_Short', 'SMA_Long', 'Signal', 'Position']].tail())
print("\n")

# --- 3. Moteur de Backtesting ---
def run_backtest(df_strategy, initial_capital=100000, transaction_cost_rate=0.001):
    """
    Exécute un backtest simple de la stratégie SMA Crossover.
    Suppositions:
    - Achète/vend la totalité du capital disponible/des avoirs sur chaque signal.
    - Application d'un coût de transaction.
    """
    capital = initial_capital
    btc_holdings = 0
    portfolio_value = []
    trade_log = []

    for i in range(len(df_strategy)):
        current_date = df_strategy.index[i]
        current_close_price = df_strategy['Close'].iloc[i]
        signal = df_strategy['Position'].iloc[i] # -1 pour vendre, 1 pour acheter, 0 pour tenir

        # Calculer la valeur actuelle du portefeuille
        current_portfolio_value = capital + btc_holdings * current_close_price
        portfolio_value.append(current_portfolio_value)

        # Exécuter les transactions en fonction des signaux
        if signal == 1: # Signal d'achat (SMA courte croise au-dessus de SMA longue)
            if capital > 0:
                # Acheter autant de BTC que possible avec le capital disponible
                btc_to_buy = capital / current_close_price
                cost = btc_to_buy * current_close_price
                transaction_cost = cost * transaction_cost_rate
                
                capital -= (cost + transaction_cost)
                btc_holdings += btc_to_buy
                
                trade_log.append({
                    'Date': current_date,
                    'Type': 'ACHAT',
                    'Price': current_close_price,
                    'Amount_BTC': btc_to_buy,
                    'Cost_USDC': cost,
                    'Transaction_Cost': transaction_cost,
                    'Capital_After': capital,
                    'BTC_Holdings_After': btc_holdings,
                    'Portfolio_Value': current_portfolio_value
                })
                # print(f"{current_date.strftime('%Y-%m-%d')} ACHAT: {btc_to_buy:.4f} BTC à {current_close_price:.2f} USDC (Coût: {cost+transaction_cost:.2f} USDC)")

        elif signal == -1: # Signal de vente (SMA courte croise en dessous de SMA longue)
            if btc_holdings > 0:
                # Vendre toutes les détentions de BTC
                revenue = btc_holdings * current_close_price
                transaction_cost = revenue * transaction_cost_rate
                
                capital += (revenue - transaction_cost)
                btc_holdings = 0 # Toutes les détentions de BTC sont vendues
                
                trade_log.append({
                    'Date': current_date,
                    'Type': 'VENTE',
                    'Price': current_close_price,
                    'Amount_BTC': 0, # 0 après la vente
                    'Revenue_USDC': revenue,
                    'Transaction_Cost': transaction_cost,
                    'Capital_After': capital,
                    'BTC_Holdings_After': btc_holdings,
                    'Portfolio_Value': current_portfolio_value
                })
                # print(f"{current_date.strftime('%Y-%m-%d')} VENTE: {btc_holdings:.4f} BTC à {current_close_price:.2f} USDC (Revenu: {revenue-transaction_cost:.2f} USDC)")

    # Calcul de la valeur finale du portefeuille
    final_portfolio_value = capital + btc_holdings * df_strategy['Close'].iloc[-1]
    
    return pd.Series(portfolio_value, index=df_strategy.index), final_portfolio_value, pd.DataFrame(trade_log)

portfolio_values, final_value, trades_df = run_backtest(df_strategy.copy())

print("\n--- Résultats du Backtest ---")
print(f"Capital Initial: {100000:.2f} USDC")
print(f"Valeur Finale du Portefeuille: {final_value:.2f} USDC")
profit = final_value - 100000
print(f"Profit/Perte Total: {profit:.2f} USDC ({profit/100000*100:.2f}%)")

if not trades_df.empty:
    print("\n--- Journal des Transactions (Échantillon) ---")
    print(trades_df.head())
    print(trades_df.tail())
else:
    print("\nAucune transaction n'a été exécutée pendant le backtest.")

# --- 4. Visualisation des Résultats ---
plt.figure(figsize=(14, 8))

# Tracé du prix et des Moyennes Mobiles Simples (SMAs)
plt.subplot(2, 1, 1)
plt.plot(df_strategy['Close'], label='Prix de Clôture BTC/USDC', alpha=0.7)
plt.plot(df_strategy['SMA_Short'], label=f'SMA Courte ({20} jours)', color='orange')
plt.plot(df_strategy['SMA_Long'], label=f'SMA Longue ({50} jours)', color='green')
plt.title('Prix BTC/USDC et Stratégie de Croisement de SMA')
plt.xlabel('Date')
plt.ylabel('Prix (USDC)')
plt.legend()
plt.grid(True)

# Tracé des signaux d'achat/vente
buy_signals = df_strategy[df_strategy['Position'] == 1]
sell_signals = df_strategy[df_strategy['Position'] == -1]

plt.scatter(buy_signals.index, buy_signals['Close'], marker='^', color='green', s=100, label='Signal d\'Achat', zorder=5)
plt.scatter(sell_signals.index, sell_signals['Close'], marker='v', color='red', s=100, label='Signal de Vente', zorder=5)

# Tracé de la valeur du portefeuille au fil du temps
plt.subplot(2, 1, 2)
plt.plot(portfolio_values, label='Valeur du Portefeuille (USDC)', color='purple')
plt.title('Évolution de la Valeur du Portefeuille')
plt.xlabel('Date')
plt.ylabel('Valeur (USDC)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n--- Prochaines Étapes pour Maximiser le Profit ---")
print("Pour aller plus loin et maximiser réellement le profit sur la paire BTC/USDC, voici les étapes recommandées :")
print("1.  **Intégration de Données Réelles**: Remplacez les données fictives par des données historiques réelles de BTC/USDC provenant d'un échange (ex: Binance, Coinbase, Kraken).")
print("2.  **Optimisation des Paramètres**: Expérimentez avec différentes valeurs pour les périodes `short_window` et `long_window` des SMAs, en utilisant des techniques d'optimisation (par exemple, backtesting sur une plage de paramètres).")
print("3.  **Stratégies Avancées**: Explorez d'autres indicateurs techniques (RSI, MACD, Bandes de Bollinger, Stochastique) ou des modèles d'apprentissage automatique pour générer des signaux de trading.")
print("4.  **Gestion des Risques**: Implémentez des mécanismes robustes de stop-loss (pour limiter les pertes), take-profit (pour sécuriser les gains) et de dimensionnement des positions (pour contrôler l'exposition au risque).")
print("5.  **Exécution (Trading en Direct)**: Intégrez le script à une API d'échange (par exemple, `ccxt`) pour exécuter des transactions en temps réel sur la base des signaux générés.")
print("6.  **Mesures de Performance**: Ajoutez des métriques de performance plus sophistiquées comme le Ratio de Sharpe, le Drawdown Maximal, le CAGR (Taux de Croissance Annuel Composé) pour évaluer la qualité de la stratégie.")
print("7.  **Gestion des Frais**: Prenez en compte les frais de trading (taker/maker fees) et les spreads pour des calculs de profit plus précis.")
```